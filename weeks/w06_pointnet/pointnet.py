"""W06: PointNet 点云分类网络实现（CVPR 2017 开山之作）。

学习目标：
    1. 理解 PointNet 如何用“Shared MLP + 对称函数（MaxPool）”解决点云的无序性难题：
           f({p_1, ..., p_N}) ≈ gamma( max_i h(p_i) )
    2. 理解 T-Net（空间变换对齐网络）以及高维特征变换矩阵的正交正则化损失：
           L_reg = || I - A A^T ||_F^2
    3. 通过单元测试验证 PointNet 对任意打乱点顺序具有严格的置换不变性（Permutation Invariance）。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TNet(nn.Module):
    """小型 PointNet 子网络，用于预测 k x k 的对齐变换矩阵（k=3 坐标对齐，k=64 特征对齐）。

    设计直觉：
        类似 2D 中的 STN（Spatial Transformer Network），试图把不同朝向的输入点云
        自动对齐到规范姿态，从而提升分类模型对刚体旋转的鲁棒性。
    """

    def __init__(self, k: int = 3):
        super().__init__()
        self.k = k
        # Conv1d(kernel_size=1) 在 [B, C, N] 张量上逐点独立施加同一套线性权重，
        # 等价于论文中的 Shared MLP（对 N 个点完全权值共享）
        self.mlp = nn.Sequential(
            nn.Conv1d(k, 64, 1), nn.BatchNorm1d(64), nn.ReLU(True),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(True),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(True),
        )
        # 由全局特征回归出 k*k 个矩阵元素
        self.fc = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(True),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(True),
            nn.Linear(256, k * k),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 点云坐标或特征，shape = [B, k, N]
        Returns:
            trans: 每个样本对应的对齐变换矩阵，shape = [B, k, k]
        """
        B = x.size(0)
        # 对称函数 MaxPool：沿点数维度 dim=2 取最大值，聚合出置换不变的全局特征 [B, 1024]
        feat = torch.max(self.mlp(x), dim=2)[0]
        mat = self.fc(feat).view(B, self.k, self.k)

        # 关键技巧：加上单位阵 I，使训练初期变换矩阵近似恒等变换（不破坏原始坐标），极大稳定收敛
        eye = torch.eye(self.k, device=x.device, dtype=x.dtype).unsqueeze(0).expand(B, -1, -1)
        return mat + eye


class PointNetCls(nn.Module):
    """PointNet 点云分类主干网络。"""

    def __init__(self, num_classes: int = 40):
        super().__init__()
        # 1. 输入空间 3x3 对齐
        self.input_tnet = TNet(k=3)
        # 2. 逐点特征升维 3 -> 64
        self.conv1 = nn.Sequential(nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(True))
        # 3. 高维特征空间 64x64 对齐
        self.feat_tnet = TNet(k=64)
        # 4. 逐点特征继续升维 64 -> 128 -> 1024
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(True),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(True),
        )
        # 5. 全局分类 MLP（注意：全局特征只有 1 个向量，训练时 batch_size 必须 >= 2 才能用 BatchNorm1d）
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, xyz: torch.Tensor):
        """
        Args:
            xyz: 输入三维点云坐标，shape = [B, N, 3]
        Returns:
            logits: 分类得分，shape = [B, num_classes]
            t64: 64x64 特征对齐矩阵，shape = [B, 64, 64]（需传入正交正则损失）
        """
        x = xyz.transpose(1, 2)               # [B, N, 3] -> [B, 3, N] 适配 Conv1d
        t3 = self.input_tnet(x)               # [B, 3, 3]
        x = torch.bmm(t3, x)                  # 批量矩阵乘法完成坐标空间对齐: [B, 3, N]

        x = self.conv1(x)                     # [B, 64, N]
        t64 = self.feat_tnet(x)               # [B, 64, 64]
        x = torch.bmm(t64, x)                 # 特征空间对齐: [B, 64, N]

        x = self.conv2(x)                     # [B, 1024, N]
        # 全局最大池化：选出各通道最大响应点（Critical Point Set），彻底消除点排列顺序的影响
        global_feat = torch.max(x, dim=2)[0]  # [B, 1024]
        logits = self.classifier(global_feat) # [B, num_classes]
        return logits, t64


def feature_transform_reg_loss(trans: torch.Tensor) -> torch.Tensor:
    """高维特征变换矩阵的正交正则化损失：L_reg = mean(|| I - A A^T ||_F^2)。

    为什么要加正交约束？
        64x64 矩阵有 4096 个自由参数，极易过拟合或把特征空间压扁；
        约束 A 近似正交矩阵（A A^T ≈ I）意味着只做旋转/反射而不丢失几何距离与信息量。
        总训练损失通常写为：loss = CE(logits, label) + 0.001 * feature_transform_reg_loss(t64)
    """
    B, k, _ = trans.shape
    eye = torch.eye(k, device=trans.device, dtype=trans.dtype).unsqueeze(0).expand(B, -1, -1)
    diff = eye - torch.bmm(trans, trans.transpose(1, 2))
    return torch.mean(torch.norm(diff, dim=(1, 2)) ** 2)


def run_unit_test() -> None:
    """单元测试：验证打乱点云顺序后，PointNetCls 输出的分类 logits 严格不变。"""
    torch.manual_seed(42)
    B, N = 4, 256
    pts = torch.randn(B, N, 3)
    # 务必切换到 eval()，关闭 Dropout 随机性后再做确定性对比
    model = PointNetCls(num_classes=40).eval()

    perm = torch.randperm(N)
    logits1, t64 = model(pts)
    logits2, _ = model(pts[:, perm, :])
    inv_err = (logits1 - logits2).abs().max().item()
    assert inv_err < 1e-5, f"Permutation invariance failed: {inv_err}"

    reg = feature_transform_reg_loss(t64)
    assert reg.item() >= 0.0
    print(f"[W06 PASS] PointNetCls permutation invariance verified (err={inv_err:.2e}, reg={reg.item():.4f})")


if __name__ == "__main__":
    run_unit_test()
