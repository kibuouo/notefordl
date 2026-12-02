"""W04: 手写 Multi-Head Self-Attention 与 Pre-LN TransformerBlock。

学习目标：
    1. 彻底掌握 Scaled Dot-Product Attention 的公式与张量维度变换：
           Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k)) @ V
    2. 理解 Multi-Head（多头子空间）以及 Self-Attention / Cross-Attention 的统一接口。
    3. 亲手验证一个通往 3D 点云的关键数学性质：
       **不加位置编码时，Self-Attention 天然满足置换等变性（Permutation Equivariance）**。
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    """通用多头注意力模块：同时支持 Self-Attention（q=k=v）和 Cross-Attention（q != k=v）。"""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        # 总通道数必须能被头数整除，保证每个头分到相同维度 d_k
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 四个核心线性投影层：分别生成 Q, K, V 以及拼接后的输出融合投影
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        mask: torch.Tensor | None = None,
    ):
        """多头注意力前向计算。

        Args:
            q_in: Query 输入序列，shape = [B, N, D]（如补全解码器的查询点代理）
            k_in: Key 输入序列，  shape = [B, M, D]（如编码器输出的已知点代理）
            v_in: Value 输入序列，shape = [B, M, D]
            mask: 可选注意力掩码，shape 可广播到 [B, H, N, M]，值为 0 的位置将被屏蔽
        Returns:
            out:  注意力聚合结果，shape = [B, N, D]
            attn: 注意力权重矩阵，shape = [B, H, N, M]（可用于可视化分析）
        """
        B, N, D = q_in.shape
        M = k_in.size(1)

        # 步骤 1：线性映射后拆分为多头，再交换 seq_len 和 num_heads 维度方便批量矩阵乘法
        # [B, N, D] -> view [B, N, H, d_k] -> transpose [B, H, N, d_k]
        Q = self.q_proj(q_in).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        K = self.k_proj(k_in).view(B, M, self.num_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(v_in).view(B, M, self.num_heads, self.d_k).transpose(1, 2)

        # 步骤 2：计算缩放点积相似度
        # 为什么要除以 sqrt(d_k)：若 q, k 分量方差为 1，点积方差为 d_k；
        # 除以 sqrt(d_k) 将方差拉回 1，避免点积过大把 softmax 推入梯度接近 0 的饱和区
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)  # [B, H, N, M]

        # 步骤 3：若传入 mask（如因果掩码或 padding 掩码），把屏蔽位设为 -inf，
        # 经过 softmax 后这些位置的权重会严格变为 0
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        # 步骤 4：沿 Key 序列维度（dim=-1）做 softmax，得到每个 Query 对所有 Key 的概率分布
        attn = self.attn_drop(torch.softmax(scores, dim=-1))      # [B, H, N, M]

        # 步骤 5：用注意力权重对 V 加权求和，然后把多头重新拼回 [B, N, D]
        # 注意：transpose 后内存不连续，必须先 contiguous() 再 view()
        out = (attn @ V).transpose(1, 2).contiguous().view(B, N, D)

        # 步骤 6：通过输出线性层融合不同头捕获的子空间信息
        return self.out_proj(out), attn


class TransformerBlock(nn.Module):
    """标准 Pre-LN Transformer 编码块（现代视觉 ViT 与 3D 点云 Transformer 标配结构）。

    结构流向（Pre-LN 比原始 Post-LN 梯度更稳定、不易发散）：
        x = x + MHA(LayerNorm(x))
        x = x + FFN(LayerNorm(x))
    """

    def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # Position-wise FFN（逐 token 独立 MLP）：先升维到 mlp_ratio*D 增强非线性表达，再降回 D
        hidden_dim = int(d_model * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # 残差分支 1：多头自注意力（所有 token 两两全局交互）
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, mask=mask)
        x = x + attn_out

        # 残差分支 2：逐位置前馈网络
        x = x + self.ffn(self.norm2(x))
        return x


def run_unit_test() -> None:
    """单元测试：验证置换等变性以及 Cross-Attention 维度正确性。"""
    torch.manual_seed(42)
    B, N, D = 2, 16, 64
    x = torch.randn(B, N, D)
    block = TransformerBlock(d_model=D, num_heads=4, dropout=0.0).eval()

    # 关键验证：随机打乱输入 token 顺序 perm，输出仅发生完全相同的重排：
    # block(x[:, perm]) == block(x)[:, perm]
    # 这说明 Transformer 天然适配无序集合（点云），只需在 3D 中注入相对坐标位置编码即可
    perm = torch.randperm(N)
    y_orig = block(x)
    y_perm = block(x[:, perm, :])
    equiv_err = (y_orig[:, perm, :] - y_perm).abs().max().item()
    assert equiv_err < 1e-5, f"Permutation equivariance failed: {equiv_err}"

    # 验证 Cross-Attention（Query 长度 8 != Key/Value 长度 16，类似 PoinTr 解码器）
    mha = MultiHeadAttention(D, 4)
    q_cross = torch.randn(B, 8, D)
    out_cross, attn_w = mha(q_cross, x, x)
    assert out_cross.shape == (B, 8, D) and attn_w.shape == (B, 4, 8, N)
    print(f"[W04 PASS] TransformerBlock permutation equivariance verified (err={equiv_err:.2e})")


if __name__ == "__main__":
    run_unit_test()
