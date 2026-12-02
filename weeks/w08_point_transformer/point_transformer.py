"""W08: Point Transformer 核心层（ICCV 2021）——局部向量自注意力 + 3D 相对位置编码。

学习目标：
    1. 理解为什么 3D 点云优先采用“局部向量注意力（Vector Attention）”而非 NLP 全局标量注意力：
       - 局部 KNN 邻域计算：复杂度从 O(N^2) 降至 O(N * K)，可处理万级点数；
       - 向量注意力权重：每个通道独立拥有一个注意力权重（维度 D），而非所有通道共享 1 个标量，
         能够同时精细调制法向、曲率、边缘方向等多维几何特征。
    2. 掌握 Point Transformer (PTv1) 核心数学公式：
           y_i = sum_{j in KNN(i)} softmax_j( gamma(phi(x_i) - psi(x_j) + delta_ij) ) ⊙ (alpha(x_j) + delta_ij)
       其中 delta_ij = theta(p_i - p_j) 为可学习的 3D 相对位置编码。
    3. 验证相对坐标设计赋予该模块严格的 3D 平移不变性。
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weeks.w07_pointnet2_dgcnn.ops_and_edgeconv import index_points, knn_point


class PointTransformerLayer(nn.Module):
    """Point Transformer v1 核心自注意力层。"""

    def __init__(self, d_model: int, k: int = 16):
        super().__init__()
        self.k = k  # 局部邻域大小（论文默认 K=16）

        # 分别对应公式中的 phi(x_i)、psi(x_j)、alpha(x_j)
        self.fc_q = nn.Linear(d_model, d_model)
        self.fc_k = nn.Linear(d_model, d_model)
        self.fc_v = nn.Linear(d_model, d_model)

        # 可学习 3D 相对位置编码 theta(p_i - p_j): 将相对坐标差 [3] 映射到特征维度 [D]
        # 关键设计：delta_ij 会同时加到“注意力计算分支”和“Value 聚合分支”，
        # 因为在点云中，点与点的空间相对坐标本身就是最核心的几何信息
        self.pos_enc = nn.Sequential(
            nn.Linear(3, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )

        # 映射函数 gamma: 将关系向量 (q_i - k_j + delta_ij) 映射为逐通道的注意力 logits
        self.attn_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )

    def forward(self, xyz: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz:  点云 3D 坐标，shape = [B, N, 3]
            feat: 对应点特征，  shape = [B, N, D]
        Returns:
            out:  融合局部几何上下文并加残差后的新点特征，shape = [B, N, D]
        """
        # 步骤 1：在 3D 欧氏坐标空间为每个点搜索 K 个最近邻（保证局部几何连续性）
        idx = knn_point(self.k, xyz, xyz)          # [B, N, K]

        # 步骤 2：计算 Q, K, V 并用 idx 收集每个点对应的 K 个邻居的 Key 和 Value
        q = self.fc_q(feat)                        # [B, N, D]
        k = index_points(self.fc_k(feat), idx)     # [B, N, K, D]
        v = index_points(self.fc_v(feat), idx)     # [B, N, K, D]

        # 步骤 3：构造局部相对坐标 p_i - p_j 并编码为位置嵌入 delta_ij
        knn_xyz = index_points(xyz, idx)           # [B, N, K, 3]
        rel_pos = xyz.unsqueeze(2) - knn_xyz       # [B, N, K, 3]（天然消除全局平移影响）
        pos_emb = self.pos_enc(rel_pos)            # [B, N, K, D]

        # 步骤 4：向量注意力权重计算
        # 用减法 (q_i - k_j) 捕捉特征差分（类比 EdgeConv），加上相对位置编码后经 MLP 映射
        attn_logits = self.attn_mlp(q.unsqueeze(2) - k + pos_emb)  # [B, N, K, D]
        # 沿邻域维度 dim=2（即 K 个邻居之间）做 softmax，每个通道独立满足权重和为 1
        attn = torch.softmax(attn_logits, dim=2)                   # [B, N, K, D]

        # 步骤 5：逐元素加权求和（哈达玛积 ⊙）并在 Value 中也注入相对位置信息
        out = torch.sum(attn * (v + pos_emb), dim=2)               # [B, N, D]
        # 加上残差连接保持梯度畅通
        return out + feat


def run_unit_test() -> None:
    """单元测试：验证输出维度，并验证刚体整体平移时 PointTransformerLayer 输出严格不变。"""
    torch.manual_seed(42)
    B, N, D = 2, 128, 64
    xyz = torch.randn(B, N, 3)
    feat = torch.randn(B, N, D)

    layer = PointTransformerLayer(d_model=D, k=16).eval()
    out1 = layer(xyz, feat)

    # 给点云整体加上任意 3D 平移向量，因为内部只依赖 p_i - p_j，输出应严格一致
    shift = torch.tensor([[[10.0, -5.0, 3.2]]])
    out2 = layer(xyz + shift, feat)
    trans_err = (out1 - out2).abs().max().item()
    assert out1.shape == (B, N, D)
    assert trans_err < 1e-5, f"Translation invariance failed: {trans_err}"
    print(f"[W08 PASS] PointTransformerLayer translation invariance verified (err={trans_err:.2e})")


if __name__ == "__main__":
    run_unit_test()
