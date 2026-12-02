"""W07: PointNet++ 与 DGCNN 核心几何算子（FPS / KNN / index_points / EdgeConv）。

学习目标：
    1. 弥补 W06 PointNet 缺乏局部几何交互的缺陷，掌握点云局部邻域构建的三大基石算子：
       - square_distance: 向量化两两欧氏距离矩阵计算
       - farthest_point_sample (FPS): 均匀覆盖物体表面的最远点采样（PointNet++ Set Abstraction 核心）
       - knn_point & index_points: 批量局部邻域分组与高维索引提取（[B, N, C] -> [B, S, K, C]）
    2. 掌握 DGCNN 的 EdgeConv 公式与“特征空间动态建图”思想：
           x'_i = max_{j in N(i)} MLP( [x_i || x_j - x_i] )
"""

from __future__ import annotations

import torch
import torch.nn as nn


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """向量化计算两组点云之间的两两欧氏距离平方矩阵。

    数学展开：
        ||a - b||^2 = ||a||^2 + ||b||^2 - 2 * <a, b>
    相比直接广播 (src[:, :, None] - dst[:, None, :]).pow(2).sum(-1)，
    矩阵乘法展开可显著降低中间 4D 张量显存占用。

    Args:
        src: 源点云，shape = [B, N, C]
        dst: 目标点云，shape = [B, M, C]
    Returns:
        dist: 两两距离平方矩阵，shape = [B, N, M]（dist[b, i, j] = ||src[b,i] - dst[b,j]||^2）
    """
    dist = -2.0 * torch.matmul(src, dst.transpose(1, 2))  # -2 * <a, b>: [B, N, M]
    dist += torch.sum(src ** 2, dim=-1, keepdim=True)     # + ||a||^2:   [B, N, 1] 广播到 [B, N, M]
    dist += torch.sum(dst ** 2, dim=-1).unsqueeze(1)      # + ||b||^2:   [B, 1, M] 广播到 [B, N, M]
    # float32 浮点误差可能导致同一点相减出现 -1e-7，用 clamp(min=0.0) 兜底防止后续开方出错
    return torch.clamp(dist, min=0.0)


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """按批量索引 idx 从点云特征张量 points 中高效gather对应点。

    为什么不能直接写 points[:, idx, :]？
        因为每个 batch 样本 b 选出的点索引 idx[b] 各不相同，直接切片会产生错误的笛卡尔积维度；
        必须构造同形状的 batch_indices 进行配对高级索引 points[batch_indices, idx, :]。

    Args:
        points: 点云坐标或特征，shape = [B, N, C]
        idx:    索引张量，支持任意维度如 [B, S]（FPS 采样子集）或 [B, S, K]（KNN 邻域分组）
    Returns:
        new_points: 提取结果，shape = [B, S, C] 或 [B, S, K, C]
    """
    B = points.shape[0]
    # 构造可广播的 batch 索引形状：例如 idx 为 [B, S, K] 时，view_shape = [B, 1, 1]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    # 沿除 batch 外的维度复制成与 idx 完全一致的形状 [B, S, K]
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, device=points.device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """最远点采样（FPS）：从 N 个点中迭代选出空间分布最均匀的 npoint 个质心索引。

    算法步骤（贪心迭代，时间复杂度 O(N * npoint)）：
        1. 随机选第 0 个点作为初始质心；
        2. 维护每个点到“已选质心集合”的最小距离数组 distance[B, N]；
        3. 每一步把上一步新选质心到所有点的距离与 distance 逐元素取更小值；
        4. 从更新后的 distance 中选出最大值对应的点作为下一个质心（离已选点集最远）。

    Args:
        xyz: 输入点云坐标，shape = [B, N, 3]
        npoint: 目标采样点数 S（需满足 S <= N）
    Returns:
        centroids: 选出的质心索引，shape = [B, npoint]
    """
    device = xyz.device
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    # 初始化每个点到已选点集的最短距离为极大值
    distance = torch.full((B, N), 1e10, device=device, dtype=xyz.dtype)
    # 每个 batch 独立随机挑选起始点，避免固定取索引 0 引入偏置
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        # 取出当前新加入的质心坐标: [B, 1, 3]
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        # 计算所有 N 个点到当前质心的欧氏距离平方: [B, N]
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        # 若某点到新质心更近，则刷新它到“已选点集”的最短距离
        mask = dist < distance
        distance[mask] = dist[mask]
        # 挑选当前距离已选点集“最远”的点作为下一轮质心
        farthest = torch.max(distance, dim=-1)[1]
    return centroids


def knn_point(k: int, xyz: torch.Tensor, query_xyz: torch.Tensor) -> torch.Tensor:
    """K 近邻搜索：为 query_xyz 中的每个查询点，在 xyz 中找出距离最近的 k 个点索引。

    说明：
        该函数既可用于 3D 坐标空间（C=3，如 PointNet++ / Point Transformer / PoinTr），
        也可直接用于高维特征空间（C=64/128，如 DGCNN 的动态图构建）。

    Args:
        k: 邻居数量 K
        xyz: 候选点集（被搜索池），shape = [B, N, C]
        query_xyz: 查询中心点集，shape = [B, S, C]
    Returns:
        group_idx: 每个查询点对应的 K 个最近邻索引，shape = [B, S, k]
    """
    sqrdists = square_distance(query_xyz, xyz)  # [B, S, N]
    # largest=False 表示取最小的 k 个距离；sorted=False 可减少无谓排序开销
    _, group_idx = torch.topk(sqrdists, k, dim=-1, largest=False, sorted=False)
    return group_idx


class EdgeConv(nn.Module):
    """DGCNN 核心模块：在特征空间动态构建 KNN 图并聚合非对称边特征。

    数学公式：
        x'_i = max_{j in KNN(i)} Conv2d_1x1( concat(x_i, x_j - x_i) )

    为什么拼接 [x_i, x_j - x_i] 而不是只用 x_j 或只用 x_j - x_i？
        - 只用 x_j：退化为简单邻域池化，丢失中心点与邻居的相对结构关系；
        - 只用 x_j - x_i：仅剩局部相对差分，丢失中心点自身的全局坐标/语义位置；
        - 两者拼接：兼顾全局位置信息（x_i）与局部表面几何差异（x_j - x_i）。
    """

    def __init__(self, in_c: int, out_c: int, k: int = 20):
        super().__init__()
        self.k = k
        # 输入通道为 2 * in_c（因为拼接了 center 与 neighbors - center）
        # 用 1x1 Conv2d 作用于 [B, 2C, N, K]，等价于对每条有向边 (i -> j) 共享权重的 MLP
        self.conv = nn.Sequential(
            nn.Conv2d(in_c * 2, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 当前层点云特征（第 1 层可直接传入 3D 坐标），shape = [B, N, C]
        Returns:
            out: 聚合局部图结构后的新点特征，shape = [B, N, out_c]
        """
        # 步骤 1：在当前特征空间动态计算每个点的 K 近邻（深层可把语义相似但空间分离的部件连边）
        idx = knn_point(self.k, x, x)                        # [B, N, K]
        neighbors = index_points(x, idx)                     # [B, N, K, C]

        # 步骤 2：将中心点特征复制 K 份，构造非对称边特征 [x_i || x_j - x_i]
        center = x.unsqueeze(2).expand(-1, -1, self.k, -1)   # [B, N, K, C]
        edge_feat = torch.cat([center, neighbors - center], dim=-1)  # [B, N, K, 2C]

        # 步骤 3：转成 NCHW 格式 [B, 2C, N, K] 送入共享 1x1 卷积，再沿邻域维度 K 做 MaxPool
        out = self.conv(edge_feat.permute(0, 3, 1, 2))       # [B, out_c, N, K]
        return out.max(dim=-1)[0].transpose(1, 2)            # [B, out_c, N] -> [B, N, out_c]


def run_unit_test() -> None:
    """单元测试：验证 FPS 无重复采样、KNN 维度及 EdgeConv 前向输出维度。"""
    torch.manual_seed(42)
    B, N, S, K = 2, 128, 32, 16
    xyz = torch.randn(B, N, 3)

    fps_idx = farthest_point_sample(xyz, S)
    sub_xyz = index_points(xyz, fps_idx)
    assert fps_idx.shape == (B, S) and sub_xyz.shape == (B, S, 3)
    # 验证同一 batch 样本内 FPS 采出的 S 个点索引互不重复
    for b in range(B):
        assert len(torch.unique(fps_idx[b])) == S

    knn_idx = knn_point(K, xyz, sub_xyz)
    assert knn_idx.shape == (B, S, K)

    ec = EdgeConv(in_c=3, out_c=64, k=K)
    feat = ec(xyz)
    assert feat.shape == (B, N, 64)
    print(f"[W07 PASS] FPS ({tuple(sub_xyz.shape)}), KNN ({tuple(knn_idx.shape)}), EdgeConv ({tuple(feat.shape)}) ok")


if __name__ == "__main__":
    run_unit_test()
