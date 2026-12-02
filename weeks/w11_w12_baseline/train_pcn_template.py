"""W11-W12: 点云补全 Baseline 端到端训练与消融实验框架模板。

学习目标：
    1. 串联 W09（PCN 模型）与 W10（CD-L1/CD-L2/F-Score 损失与评价指标），打通完整的
       “数据加载 -> Coarse-to-Fine 联合损失调度 -> 梯度裁剪 -> 验证集多指标评估”科研流水线。
    2. 内置合成 3D 几何体（球面 / 立方体 / 圆柱）单视角裁切残缺数据集，
       让你在下载大型 PCN / ShapeNet-55 数据集之前，就能在几秒内本地调试模型改进与消融实验。
    3. 后续接入真实数据集时，只需将 `SyntheticCompletionDataset` 替换为加载 `.pcd`/`.npy`/`.h5` 的
       `PCNDataset`，训练主循环与评估逻辑可原封不动复用。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weeks.utils.device import get_device, set_seed
from weeks.w09_completion_arch.pcn import PCN
from weeks.w10_completion_metrics.metrics import chamfer_distance, f_score


class SyntheticCompletionDataset(Dataset):
    """合成几何体残缺补全数据集（球面、立方体、圆柱）。

    模拟真实的虚拟相机扫描遮挡流程：
        1. 先在规范 3D 几何体表面均匀采样 n_complete 个完整点云作为 Ground Truth；
        2. 随机生成一个 3D 观测视角向量 view_dir，按投影值保留朝向相机一侧约 60% 的可见点；
        3. 从可见区域重采样固定点数 n_partial 作为网络输入的残缺点云。
    """

    def __init__(self, num_samples: int = 200, n_partial: int = 256, n_complete: int = 1024, seed: int = 42):
        super().__init__()
        # 使用独立 Generator 生成数据集，避免受外部随机操作干扰，保证训练/验证集划分严格一致
        g = torch.Generator().manual_seed(seed)
        self.partials = []
        self.completes = []

        for idx in range(num_samples):
            shape_type = idx % 3
            if shape_type == 0:
                # 类别 0：半径 0.5 的球面点云（三维高斯向量归一化即服从球面均匀分布）
                pts = torch.randn(n_complete, 3, generator=g)
                pts = pts / (pts.norm(dim=-1, keepdim=True) + 1e-8) * 0.5
            elif shape_type == 1:
                # 类别 1：边长 1.0 的立方体 6 个表面点云（先在 [-0.5, 0.5]^3 采样，再把某一轴吸附到 ±0.5 面）
                pts = torch.rand(n_complete, 3, generator=g) - 0.5
                face = torch.randint(0, 3, (n_complete,), generator=g)
                sign = torch.randint(0, 2, (n_complete,), generator=g).float() * 1.0 - 0.5
                pts[torch.arange(n_complete), face] = sign
            else:
                # 类别 2：半径 0.4、高 1.0 的圆柱侧面点云
                theta = torch.rand(n_complete, generator=g) * 2 * torch.pi
                z = torch.rand(n_complete, generator=g) - 0.5
                pts = torch.stack([0.4 * torch.cos(theta), 0.4 * torch.sin(theta), z], dim=-1)

            # 模拟单视角自遮挡：沿随机方向裁掉背面 40% 的点，只保留正面 60% 可见区域
            view_dir = torch.randn(3, generator=g)
            proj = pts @ view_dir
            keep_idx = torch.topk(proj, k=int(n_complete * 0.6), largest=True).indices
            visible = pts[keep_idx]

            # 统一重采样为固定点数 n_partial（真实点云补全中常做固定 2048 点采样以便 batch 拼接）
            sample_idx = torch.randint(0, visible.size(0), (n_partial,), generator=g)
            partial = visible[sample_idx]

            self.partials.append(partial)
            self.completes.append(pts)

    def __len__(self) -> int:
        return len(self.partials)

    def __getitem__(self, idx: int):
        # 返回 (残缺输入 [n_partial, 3], 完整真值 [n_complete, 3])
        return self.partials[idx], self.completes[idx]


def get_alpha(epoch: int, total_epochs: int) -> float:
    """Coarse-to-Fine 动态损失权重调度函数：L = L_coarse + alpha * L_fine。

    为什么前期 alpha 要设得很小（0.01）而后期逐步加大到 1.0？
        Fine 阶段预测的是相对 Coarse 粗点的局部偏移；如果训练一开始就给 Fine 很大权重，
        粗骨架还没长成形就被混乱的精修梯度拉扯，极易导致所有点坍缩成原点附近的一团球。
        先稳骨架（Coarse），再雕表面细节（Fine），是点云补全稳定收敛的关键工程技巧。
    """
    ratio = epoch / max(total_epochs, 1)
    if ratio < 0.25:
        return 0.01
    if ratio < 0.5:
        return 0.1
    if ratio < 0.75:
        return 0.5
    return 1.0


def run_training(epochs: int = 3, batch_size: int = 16, lr: float = 1e-3, max_batches: int | None = None) -> dict:
    """运行点云补全 Baseline 训练与验证闭环。

    Args:
        epochs:      训练轮数
        batch_size:  批大小
        lr:          初始学习率
        max_batches: 可选，仅用于冒烟测试时截断每个 epoch 的步数；正式训练传 None
    """
    set_seed(42)
    device = get_device()

    # 构造独立种子的训练集与验证集
    train_ds = SyntheticCompletionDataset(num_samples=96, n_partial=256, n_complete=1024, seed=42)
    val_ds = SyntheticCompletionDataset(num_samples=32, n_partial=256, n_complete=1024, seed=100)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # num_coarse=64, grid_size=4 -> num_fine = 64 * 16 = 1024，与真值点数对齐
    model = PCN(latent_dim=256, num_coarse=64, grid_size=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    metrics = {}
    for ep in range(1, epochs + 1):
        # ---------- 训练阶段 ----------
        model.train()
        alpha = get_alpha(ep, epochs)
        train_loss_sum = 0.0
        steps = 0

        for partial, gt in train_loader:
            partial, gt = partial.to(device), gt.to(device)
            optimizer.zero_grad()

            coarse, fine = model(partial)
            # 分别监督粗骨架与细粒度稠密输出
            loss_c, _ = chamfer_distance(coarse, gt, norm="l1")
            loss_f, _ = chamfer_distance(fine, gt, norm="l1")
            loss = loss_c + alpha * loss_f

            loss.backward()
            # 梯度裁剪：防止个别离群样本引起 CD 梯度尖峰
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            train_loss_sum += loss.item()
            steps += 1
            if max_batches is not None and steps >= max_batches:
                break

        # ---------- 验证阶段（同时记录 CD-L1、CD-L2、F-Score，方便 W12 填消融表） ----------
        model.eval()
        val_cd1, val_cd2, val_f1, v_steps = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for partial, gt in val_loader:
                partial, gt = partial.to(device), gt.to(device)
                _, fine = model(partial)
                cd1, _ = chamfer_distance(fine, gt, norm="l1")
                cd2, _ = chamfer_distance(fine, gt, norm="l2")
                # 合成几何体点数较少（1024），阈值取 0.05 便于观察 F1 随轮数上升；
                # 真实 PCN 16384 点评测请改回论文标准 threshold=0.01
                f1 = f_score(fine, gt, threshold=0.05)

                # 按点云补全论文惯例，CD 指标乘以 1000（x1e3）方便读数与对比
                val_cd1 += cd1.item() * 1e3
                val_cd2 += cd2.item() * 1e3
                val_f1 += f1.item()
                v_steps += 1
                if max_batches is not None and v_steps >= max_batches:
                    break

        metrics = {
            "epoch": ep,
            "train_loss": train_loss_sum / max(steps, 1),
            "val_cd_l1_x1e3": val_cd1 / max(v_steps, 1),
            "val_cd_l2_x1e3": val_cd2 / max(v_steps, 1),
            "val_f1": val_f1 / max(v_steps, 1),
        }
        print(
            f"[W11 Epoch {ep:02d}] alpha={alpha:.2f} | "
            f"loss={metrics['train_loss']:.4f} | "
            f"CD-L1(x1e3)={metrics['val_cd_l1_x1e3']:.2f} | "
            f"CD-L2(x1e3)={metrics['val_cd_l2_x1e3']:.2f} | "
            f"F1@0.05={metrics['val_f1']:.4f}"
        )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="W11-W12 点云补全 Baseline 合成数据快速训练入口")
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数（建议设为 20~50 观察明显收敛）")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    run_training(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
