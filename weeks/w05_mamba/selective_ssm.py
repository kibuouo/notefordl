"""W05: 教学版选择性状态空间模型（Selective SSM / S6）与 MambaBlock 实现。

学习目标：
    1. 理解连续线性状态空间方程及零阶保持（ZOH）离散化：
           连续：h'(t) = A h(t) + B x(t),   y(t) = C h(t)
           离散：h_t   = A_bar_t * h_{t-1} + B_bar_t * x_t,   y_t = C_t * h_t
    2. 理解 Mamba（S6）相对传统 S4 的核心突破：
       将步长 delta、输入矩阵 B、输出矩阵 C 变为当前输入 x_t 的函数（Selection Mechanism），
       让模型能够“看内容决定记住还是遗忘”，从而在保持 O(L) 线性复杂度的同时逼近 Transformer 表达力。
    3. 了解 MambaBlock 的双分支门控架构（因果 1D 卷积 + S6 + SiLU 门控），
       为后续阅读 PointMamba / Mamba3D 等点云前沿论文打下底层基础。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleSelectiveSSM(nn.Module):
    """纯 PyTorch 递推版 S6 核心模块。

    说明：
        官方 `mamba_ssm` 库在 CUDA 底层用硬件感知并行扫描（Parallel Scan）加速递推；
        此处用显式 for 循环实现完全等价的数学递推，便于看清每一个中间张量的物理含义与维度。
    """

    def __init__(self, d_inner: int, d_state: int = 16):
        super().__init__()
        self.d_inner = d_inner  # 通道数 D（每个通道独立维护一个 N 维隐状态向量）
        self.d_state = d_state  # 状态空间维度 N（经典默认取 16）

        # 1. 状态转移矩阵 A（对角化存储，形状 [D, N]）：
        #    用 log 参数化并在前向取负指数 A = -exp(A_log)，
        #    保证 A 的所有特征值严格小于 0 -> 离散化后 A_bar = exp(delta * A) 落在 (0, 1) 内，
        #    从而保证长序列递推绝对稳定、不会指数爆炸。
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)  # [D, N]
        self.A_log = nn.Parameter(torch.log(A))

        # 2. 跳跃直连参数 D_skip（对应经典控制理论 y = C h + D x 中的 D），起类残差作用
        self.D = nn.Parameter(torch.ones(d_inner))

        # 3. 选择性机制（Selection）核心：从输入 x_t 动态预测每步的 (delta_t, B_t, C_t)
        #    - delta_t: [D]  步长/门控（越大表示越遗忘旧记忆、越关注当前输入）
        #    - B_t:     [N]  当前输入写入隐状态的投影权重
        #    - C_t:     [N]  从隐状态读取当前输出的投影权重
        self.x_proj = nn.Linear(d_inner, d_inner + 2 * d_state, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(d_inner))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行选择性状态空间前向递推。

        Args:
            x: 经过因果卷积后的序列特征，shape = [B, L, D]
        Returns:
            y: 状态空间输出序列，shape = [B, L, D]
        """
        B_sz, L, D = x.shape
        N = self.d_state

        # 步骤 1：根据每个时间步的输入内容，动态生成时变参数 delta, B, C
        proj = self.x_proj(x)  # [B, L, D + 2N]
        delta, B_param, C_param = torch.split(proj, [D, N, N], dim=-1)
        # softplus 确保离散化时间步长 delta > 0
        delta = F.softplus(delta + self.dt_bias)  # [B, L, D]

        # 步骤 2：ZOH 离散化（零阶保持近似）
        # A_bar = exp(delta * A) ∈ (0, 1)，决定历史隐状态保留比例
        # B_bar ≈ delta * B，决定当前输入写入隐状态的强度
        A = -torch.exp(self.A_log)  # [D, N] < 0
        A_bar = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # [B, L, D, N]
        B_bar_x = (delta * x).unsqueeze(-1) * B_param.unsqueeze(2)            # [B, L, D, N]

        # 步骤 3：沿序列长度 L 执行隐状态递推（O(L) 线性复杂度）
        h = torch.zeros(B_sz, D, N, device=x.device, dtype=x.dtype)  # 初始状态 h_0 = 0
        ys = []
        for t in range(L):
            # 状态更新：h_t = A_bar_t ⊙ h_{t-1} + (B_bar_t * x_t)
            h = A_bar[:, t] * h + B_bar_x[:, t]                               # [B, D, N]
            # 状态读出：y_t = sum_n (h_{t, d, n} * C_{t, n})
            y_t = torch.sum(h * C_param[:, t].unsqueeze(1), dim=-1)           # [B, D]
            ys.append(y_t.unsqueeze(1))

        y = torch.cat(ys, dim=1)  # [B, L, D]
        # 加上直连项 D * x，类似于局部残差连接
        return y + x * self.D.unsqueeze(0).unsqueeze(0)


class SimpleMambaBlock(nn.Module):
    """完整 Mamba 基础块：融合 H3（SSM）与 Gated MLP 架构。

    数据流：
        x -> in_proj 拆为两路 (x_branch, z_gate)
        主路：x_branch -> Causal Depthwise Conv1d -> SiLU -> SelectiveSSM
        门路：z_gate -> SiLU
        输出：out_proj(主路 * 门路)
    """

    def __init__(self, d_model: int, expand: int = 2, d_conv: int = 4, d_state: int = 16):
        super().__init__()
        d_inner = d_model * expand  # 内部扩展通道数（论文默认 expand=2）

        # 一次性投影出主分支与门控分支（总维度 2 * d_inner）
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)

        # 深度可分离 1D 因果卷积（groups=d_inner）：在进入 SSM 之前先聚合局部相邻 token
        # padding=d_conv-1 配合前向截断 [:, :, :L] 可保证严格因果性（只看过去不看未来）
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=d_conv, groups=d_inner, padding=d_conv - 1
        )
        self.ssm = SimpleSelectiveSSM(d_inner, d_state)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d_model]
        L = x.size(1)
        x_branch, z_gate = self.in_proj(x).chunk(2, dim=-1)  # 各 [B, L, d_inner]

        # Conv1d 要求形状 [B, C, L]，卷积后截取前 L 个位置实现因果对齐，再转回 [B, L, C]
        x_conv = self.conv1d(x_branch.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x_conv = F.silu(x_conv)

        # 主分支通过 S6 做长程选择性记忆，并与 SiLU 门控分支逐元素相乘
        y = self.ssm(x_conv) * F.silu(z_gate)
        return self.out_proj(y)  # [B, L, d_model]


def run_unit_test() -> None:
    """单元测试：校验 MambaBlock 的输出形状与反向梯度稳定性（无 NaN）。"""
    torch.manual_seed(42)
    B, L, D = 2, 32, 64
    x = torch.randn(B, L, D, requires_grad=True)
    block = SimpleMambaBlock(d_model=D)
    y = block(x)
    assert y.shape == (B, L, D)
    y.sum().backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()
    print(f"[W05 PASS] SimpleMambaBlock forward & backward ok (shape={tuple(y.shape)})")


if __name__ == "__main__":
    run_unit_test()
