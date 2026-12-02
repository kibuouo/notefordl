"""W10: 点云补全核心损失函数与评价指标（CD-L1 / CD-L2 / F-Score@tau）。

学习目标：
    1. 理解为何无序点云不能使用 MSE，必须采用置换不变的双向最近邻集合距离（Chamfer Distance）。
    2. 严区分论文中最容易混淆的两种 CD 口径：
       - CD-L1（PCN 数据集标准）：0.5 * (mean_p min_g ||p-g||_2 + mean_g min_p ||g-p||_2)
       - CD-L2（ShapeNet-55 / PoinTr 标准）：mean_p min_g ||p-g||_2^2 + mean_g min_p ||g-p||_2^2
    3. 掌握工业/科研实现中的三个关键避坑点：
       - 分块计算（chunk_size）：避免 16384 x 16384 距离矩阵一次性爆显存（OOM）；
       - `compute_mode="donot_use_mm_for_euclid_dist"`：避免 float32 矩阵乘法展开导致自距离出现 1e-4 级误差；
       - `torch.sqrt(d_sq + 1e-12)`：避免两重合点距离为 0 时，sqrt 求导出现 1/(2*sqrt(0)) = inf 引发梯度 NaN。
    4. 掌握更贴近人类视觉质量的 F-Score@tau（Precision 与 Recall 的调和平均）。
"""

from __future__ import annotations

import torch


def chamfer_distance(
    pred: torch.Tensor,
    gt: torch.Tensor,
    norm: str = "l1",
    chunk_size: int = 2048,
):
    """分块计算双向 Chamfer Distance。

    Args:
        pred:       预测点云，shape = [B, N, 3]
        gt:         真值点云，shape = [B, M, 3]
        norm:       'l1'（欧氏距离开方均值，PCN 口径）或 'l2'（欧氏距离平方和，PoinTr 口径）
        chunk_size: 每次参与 cdist 计算的源点分块数（点数 16384 时可大幅降低峰值显存）
    Returns:
        loss: 标量张量，batch 平均后的 CD 损失（可微，可直接 backward）
        (d_p2g_sq, d_g2p_sq): 双向逐点最近距离平方张量，shape 分别为 [B, N] 与 [B, M]，
            便于外部复用直接计算 F-Score 而无需重复求距离矩阵。
    """

    def one_way_min_sq(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        """计算单向最近邻距离平方：src 中每个点到 dst 中最近点的 ||p - q||_2^2。"""
        N = src.size(1)
        chunks = []
        for i in range(0, N, chunk_size):
            # 注意：显式关闭 mm 快速近似模式，消除 float32 下的 ||a||^2 + ||b||^2 - 2ab 灾难相消误差
            d_sq = torch.cdist(
                src[:, i:i + chunk_size, :],
                dst,
                p=2.0,
                compute_mode="donot_use_mm_for_euclid_dist",
            ) ** 2  # [B, chunk, M]
            # 沿目标点维度 dim=-1 取最小值，即该点到目标点云的最近距离平方
            chunks.append(d_sq.min(dim=-1)[0])
        return torch.cat(chunks, dim=1)  # [B, N]

    # 方向 1（Accuracy / Precision 方向）：预测点 -> 真值点（惩罚预测离群噪点）
    d_p2g_sq = one_way_min_sq(pred, gt)  # [B, N]
    # 方向 2（Completeness / Recall 方向）：真值点 -> 预测点（惩罚缺失空洞未覆盖区域）
    d_g2p_sq = one_way_min_sq(gt, pred)  # [B, M]

    if norm == "l1":
        # 必须加极小值 eps=1e-12 再开方，防止距离严格为 0 时反向传播产生 NaN 梯度
        d_p2g = torch.sqrt(d_p2g_sq + 1e-12).mean(dim=1)  # [B]
        d_g2p = torch.sqrt(d_g2p_sq + 1e-12).mean(dim=1)  # [B]
        loss = (0.5 * (d_p2g + d_g2p)).mean()
    elif norm == "l2":
        loss = (d_p2g_sq.mean(dim=1) + d_g2p_sq.mean(dim=1)).mean()
    else:
        raise ValueError(f"Unsupported norm: {norm}")

    return loss, (d_p2g_sq, d_g2p_sq)


@torch.no_grad()
def f_score(pred: torch.Tensor, gt: torch.Tensor, threshold: float = 0.01, chunk_size: int = 2048) -> torch.Tensor:
    """计算点云补全的 F-Score@threshold（值域 [0, 1]，越高越好）。

    定义：
        - Precision(tau): 预测点中，到 GT 最近欧氏距离 < tau 的点占比（衡量“准不准”）
        - Recall(tau):    真值点中，到预测最近欧氏距离 < tau 的点占比（衡量“全不全”）
        - F1(tau) = 2 * P * R / (P + R)

    Args:
        pred:      预测点云，shape = [B, N, 3]
        gt:        真值点云，shape = [B, M, 3]
        threshold: 距离判定阈值 tau（PCN 单位尺度下常取 0.01，对应 1%）
    """
    _, (d_p2g_sq, d_g2p_sq) = chamfer_distance(pred, gt, norm="l2", chunk_size=chunk_size)
    d_p2g = torch.sqrt(d_p2g_sq.clamp(min=0.0))  # [B, N]
    d_g2p = torch.sqrt(d_g2p_sq.clamp(min=0.0))  # [B, M]

    precision = (d_p2g < threshold).float().mean(dim=1)  # [B]
    recall = (d_g2p < threshold).float().mean(dim=1)     # [B]
    f1 = 2.0 * precision * recall / (precision + recall + 1e-8)
    return f1.mean()


def run_unit_test() -> None:
    """边界单元测试：校验乱序不变性、刚体平移解析解以及重合点梯度无 NaN。"""
    torch.manual_seed(42)
    gt = torch.randn(2, 256, 3)

    # 测试 1：完全重合且打乱点顺序 -> CD 必须为 0，F1 必须为 1.0
    perm = torch.randperm(256)
    cd1_same, _ = chamfer_distance(gt[:, perm, :], gt, norm="l1")
    f1_same = f_score(gt[:, perm, :], gt, threshold=0.01)
    assert cd1_same.item() < 1e-5 and abs(f1_same.item() - 1.0) < 1e-5

    # 测试 2：构造稀疏点集沿 X 轴刚体平移 0.02（相邻点间距远大于 0.02，保证最近邻就是平移前的自身）
    # 解析解：CD-L1 = 0.02，CD-L2 = 0.02^2 + 0.02^2 = 0.0008，F1@0.01 = 0.0，F1@0.03 = 1.0
    sparse_gt = torch.arange(0, 20, dtype=torch.float32).view(1, 20, 1).repeat(1, 1, 3)
    shifted = sparse_gt + torch.tensor([[[0.02, 0.0, 0.0]]])
    cd1_shift, _ = chamfer_distance(shifted, sparse_gt, norm="l1")
    cd2_shift, _ = chamfer_distance(shifted, sparse_gt, norm="l2")
    f1_low = f_score(shifted, sparse_gt, threshold=0.01)
    f1_high = f_score(shifted, sparse_gt, threshold=0.03)
    assert abs(cd1_shift.item() - 0.02) < 1e-5
    assert abs(cd2_shift.item() - 0.0008) < 1e-6
    assert f1_low.item() == 0.0 and abs(f1_high.item() - 1.0) < 1e-5

    # 测试 3：pred == gt 时反向传播梯度必须稳定且无 NaN（检验 eps=1e-12 保护是否生效）
    pred_grad = gt.clone().detach().requires_grad_(True)
    loss_zero, _ = chamfer_distance(pred_grad, gt, norm="l1")
    loss_zero.backward()
    assert not torch.isnan(pred_grad.grad).any()
    print("[W10 PASS] CD-L1, CD-L2, F-Score analytical & NaN-free gradient tests passed")


if __name__ == "__main__":
    run_unit_test()
