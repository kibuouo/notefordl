"""W09: 点云补全经典架构——PCN（Coarse-to-Fine 范式）与 PoinTr 核心 GeometryAwareBlock。

学习目标：
    1. 理解点云补全（Point Cloud Completion）从残缺点云 [B, M, 3] 到完整稠密点云 [B, N, 3] 的生成逻辑。
    2. 掌握 PCN（3DV 2018）的三段式设计：
       - Stacked PointNet Encoder：两阶段 PointNet，融合全局上下文再提取最终 1024 维形状码 v；
       - Coarse Decoder：全连接网络直接预测低分辨率骨架点云 Y_coarse；
       - FoldingNet Fine Decoder：将规则 2D 网格 [-0.05, 0.05]^2 粘贴到每个粗点周围并折叠变形，
         以极少参数量将粗点云上采样为高分辨率稠密表面 Y_fine。
    3. 掌握 PoinTr（ICCV 2021）的 Geometry-Aware Transformer Block：
       将通道一分为二，并行结合“全局语义 Self-Attention”与“3D 欧氏 KNN 局部几何聚合”。
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weeks.w04_transformer.self_attention import MultiHeadAttention
from weeks.w07_pointnet2_dgcnn.ops_and_edgeconv import index_points, knn_point


class PCN(nn.Module):
    """Point Completion Network (3DV 2018) 完整实现。

    点数关系：
        num_fine = num_coarse * (grid_size ** 2)
        例如论文标准设置：num_coarse=1024, grid_size=4 -> num_fine=16384。
    """

    def __init__(self, latent_dim: int = 1024, num_coarse: int = 1024, grid_size: int = 4):
        super().__init__()
        self.num_coarse = num_coarse
        self.grid_size = grid_size
        self.num_fine = num_coarse * (grid_size ** 2)

        # ---------- 1. Stacked PointNet Encoder ----------
        # 第一阶段：提取初级逐点特征 [3 -> 128 -> 256]
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1), nn.BatchNorm1d(128), nn.ReLU(True),
            nn.Conv1d(128, 256, 1),
        )
        # 第二阶段：把第一阶段的全局特征 [256] 拼接回每个点 [256] -> [512]，
        # 让每个点在感知全局形状后再提取高层特征 [512 -> 512 -> latent_dim]
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1), nn.BatchNorm1d(512), nn.ReLU(True),
            nn.Conv1d(512, latent_dim, 1),
        )

        # ---------- 2. Coarse Decoder（骨架生成） ----------
        # 用全局特征 v 直接回归出 num_coarse 个 3D 坐标点（负责恢复物体整体轮廓与对称缺失部分）
        self.coarse_mlp = nn.Sequential(
            nn.Linear(latent_dim, 1024), nn.ReLU(True),
            nn.Linear(1024, 1024), nn.ReLU(True),
            nn.Linear(1024, num_coarse * 3),
        )

        # ---------- 3. FoldingNet Fine Decoder（局部曲面精修） ----------
        # 对每个粗点复制 grid_size^2 份，每个子点拼接：
        # [全局特征 latent_dim] + [父粗点坐标 3] + [2D 网格坐标 2] -> 预测相对父粗点的局部 3D 偏移 offset
        self.folding = nn.Sequential(
            nn.Conv1d(latent_dim + 3 + 2, 512, 1), nn.BatchNorm1d(512), nn.ReLU(True),
            nn.Conv1d(512, 512, 1), nn.BatchNorm1d(512), nn.ReLU(True),
            nn.Conv1d(512, 3, 1),
        )

        # 预先构造固定的 2D 规则网格种子 [-0.05, 0.05]^2，shape = [2, grid_size^2]
        # 使用 register_buffer 注册为非可学习缓冲张量：会自动跟随 model.to(device) 移动且保存进 checkpoint
        a = torch.linspace(-0.05, 0.05, grid_size)
        grid_x, grid_y = torch.meshgrid(a, a, indexing="ij")
        grid = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=0)  # [2, G^2]
        self.register_buffer("folding_seed", grid)

    def forward(self, xyz: torch.Tensor):
        """
        Args:
            xyz: 输入残缺点云，shape = [B, M, 3]
        Returns:
            coarse: 粗粒度骨架点云，shape = [B, num_coarse, 3]
            fine:   细粒度稠密点云，shape = [B, num_fine, 3]
        """
        B, M, _ = xyz.shape

        # 1. 编码阶段：提取全局形状隐向量 v
        feat = self.first_conv(xyz.transpose(1, 2))                       # [B, 256, M]
        feat_global = feat.max(dim=2, keepdim=True)[0]                    # [B, 256, 1]
        feat = torch.cat([feat_global.expand(-1, -1, M), feat], dim=1)    # [B, 512, M]
        v = self.second_conv(feat).max(dim=2)[0]                          # [B, latent_dim]

        # 2. 粗解码阶段：生成粗点云骨架
        coarse = self.coarse_mlp(v).view(B, self.num_coarse, 3)           # [B, Nc, 3]

        # 3. 精解码阶段（局部 Folding）：为每个粗点展开 S = grid_size^2 个局部网格子点
        S = self.grid_size ** 2
        # 将每个粗点连续重复 S 次 -> [B, Nc, S, 3] -> [B, Nf, 3] -> 转置为 [B, 3, Nf]
        point_feat = (
            coarse.unsqueeze(2)
            .expand(-1, -1, S, -1)
            .reshape(B, self.num_fine, 3)
            .transpose(1, 2)
        )
        # 为每个粗点都配上一套相同的 2D 网格坐标 -> [B, 2, Nf]
        seed = (
            self.folding_seed.unsqueeze(0)
            .unsqueeze(2)
            .expand(B, -1, self.num_coarse, -1)
            .reshape(B, 2, self.num_fine)
        )
        # 广播全局特征到所有细粒度点 -> [B, latent_dim, Nf]
        global_exp = v.unsqueeze(2).expand(-1, -1, self.num_fine)

        # 拼接三路信息送入共享 Folding MLP 预测局部偏移，再加回父粗点坐标（残差式精修）
        fold_in = torch.cat([global_exp, point_feat, seed], dim=1)        # [B, D+5, Nf]
        offset = self.folding(fold_in)                                    # [B, 3, Nf]
        fine = (point_feat + offset).transpose(1, 2)                      # [B, Nf, 3]
        return coarse, fine


class GeometryAwareBlock(nn.Module):
    """PoinTr 核心模块简化版：并行融合“全局语义注意力”与“局部几何图聚合”。

    设计动机：
        标准 Self-Attention 擅长捕捉长距离对称/语义关联（例如用左机翼推断缺失的右机翼），
        但对局部精细几何（平面、拐角）不敏感；PoinTr 将特征拆为两半分别处理后再融合，
        兼顾全局结构推理与局部几何保真。
    """

    def __init__(self, d_model: int = 256, num_heads: int = 4, k: int = 8):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even to split into semantic & geometric branches"
        self.k = k
        half = d_model // 2

        self.norm1 = nn.LayerNorm(d_model)
        # 将输入特征投影到两个并行子分支（各占一半通道，不增加额外大开销）
        self.sem_in = nn.Linear(d_model, half)
        self.geo_in = nn.Linear(d_model, half)

        # 分支 1：全局语义自注意力（复用 W04 手写的 MultiHeadAttention）
        self.attn = MultiHeadAttention(half, num_heads)

        # 分支 2：局部几何 EdgeConv 风格聚合（在 3D 代理中心坐标上建 KNN 图）
        self.geo_mlp = nn.Sequential(
            nn.Linear(half * 2, half),
            nn.GELU(),
            nn.Linear(half, half),
        )

        # 融合两路输出并接标准 FFN
        self.merge = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, proxy_xyz: torch.Tensor, proxy_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            proxy_xyz:  局部点代理（Point Proxy）的 3D 中心坐标，shape = [B, Np, 3]
            proxy_feat: 局部点代理的特征向量，                  shape = [B, Np, D]
        Returns:
            x: 增强后的点代理特征，shape = [B, Np, D]
        """
        h = self.norm1(proxy_feat)

        # 分支 1：全局语义自注意力（所有代理两两交互）
        h_sem = self.sem_in(h)                                      # [B, Np, D/2]
        sem_out, _ = self.attn(h_sem, h_sem, h_sem)                 # [B, Np, D/2]

        # 分支 2：3D 坐标空间 KNN 局部几何聚合
        h_geo = self.geo_in(h)                                      # [B, Np, D/2]
        knn_idx = knn_point(self.k, proxy_xyz, proxy_xyz)           # [B, Np, K]
        nbr_feat = index_points(h_geo, knn_idx)                     # [B, Np, K, D/2]
        center_exp = h_geo.unsqueeze(2).expand(-1, -1, self.k, -1)
        # 聚合 [center || neighbor - center] 后沿邻域维度 MaxPool
        geo_out = self.geo_mlp(torch.cat([center_exp, nbr_feat - center_exp], dim=-1)).max(dim=2)[0]

        # 拼接语义分支与几何分支，接残差连接与 FFN
        x = proxy_feat + self.merge(torch.cat([sem_out, geo_out], dim=-1))
        x = x + self.ffn(self.norm2(x))
        return x


def run_unit_test() -> None:
    """单元测试：校验 PCN 粗/细输出维度以及 GeometryAwareBlock 维度流转。"""
    torch.manual_seed(42)
    pcn = PCN(latent_dim=256, num_coarse=128, grid_size=4)
    partial = torch.randn(2, 512, 3)
    coarse, fine = pcn(partial)
    assert coarse.shape == (2, 128, 3) and fine.shape == (2, 2048, 3)

    gab = GeometryAwareBlock(d_model=128, num_heads=4, k=8)
    proxy_xyz = torch.randn(2, 64, 3)
    proxy_feat = torch.randn(2, 64, 128)
    out = gab(proxy_xyz, proxy_feat)
    assert out.shape == (2, 64, 128)
    print(f"[W09 PASS] PCN ({tuple(coarse.shape)} -> {tuple(fine.shape)}) & GeometryAwareBlock ok")


if __name__ == "__main__":
    run_unit_test()
