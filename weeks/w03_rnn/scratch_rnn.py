"""W03: 不调用 nn.RNN，从底层 nn.Parameter 手写简化 RNN，并与官方 nn.RNN 数值对齐。

学习目标：
    1. 理解循环神经网络（RNN）的隐状态时间步递推公式：
           h_t = tanh(x_t @ W_xh + h_{t-1} @ W_hh + b_h)
    2. 理解 BPTT（随时间反向传播）以及为什么训练 RNN 常需要梯度裁剪（clip_grad_norm_）。
    3. 通过“序列 MNIST”（把 28x28 图像按行看作 T=28 个时间步、每步 28 维输入）
       对照观察 Vanilla RNN 与 LSTM / GRU 的收敛差异。
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 将项目根目录加入 sys.path，确保无论从哪里运行脚本都能正确 import weeks.*
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weeks.utils.device import get_device, set_seed


class ScratchRNNCell(nn.Module):
    """单时间步 RNN 计算单元（对应一个时间步 t 的状态更新）。

    数学公式：
        h_t = tanh(x_t W_xh + h_{t-1} W_hh + b_h)
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # 用 nn.Parameter 注册可学习张量，PyTorch 会自动追踪梯度并加入 model.parameters()
        # W_xh: 将当前输入特征 [D_in] 映射到隐空间 [H]
        self.W_xh = nn.Parameter(torch.empty(input_size, hidden_size))
        # W_hh: 将上一时刻隐状态 [H] 映射到当前隐空间 [H]（所有时间步共享同一套权重）
        self.W_hh = nn.Parameter(torch.empty(hidden_size, hidden_size))
        # b_h: 隐状态偏置 [H]
        self.b_h = nn.Parameter(torch.zeros(hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """参照 PyTorch 官方 nn.RNN 的默认初始化：U(-1/sqrt(H), 1/sqrt(H))。
        合理的初始化尺度可缓解前向激活饱和与反向梯度爆炸/消失。
        """
        std = 1.0 / math.sqrt(self.hidden_size)
        nn.init.uniform_(self.W_xh, -std, std)
        nn.init.uniform_(self.W_hh, -std, std)
        nn.init.uniform_(self.b_h, -std, std)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """执行单个时间步更新。

        Args:
            x_t: 当前时刻输入特征，shape = [B, D_in]
            h_prev: 上一时刻隐状态，shape = [B, H]
        Returns:
            h_t: 当前时刻新隐状态，shape = [B, H]
        """
        # 线性组合当前输入与历史记忆，再通过 tanh 将隐状态压缩到 (-1, 1) 区间防止数值发散
        return torch.tanh(x_t @ self.W_xh + h_prev @ self.W_hh + self.b_h)


class ScratchRNN(nn.Module):
    """沿时间维度 T 展开调用 ScratchRNNCell 的完整单层 RNN。"""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.cell = ScratchRNNCell(input_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x: torch.Tensor, h_0: torch.Tensor | None = None):
        """遍历序列每个时间步并收集每一步隐状态。

        Args:
            x: 输入序列，shape = [B, T, D_in]（batch_first 格式）
            h_0: 可选的初始隐状态，shape = [B, H]；不传则默认全 0
        Returns:
            outputs: 所有时间步的隐状态拼接，shape = [B, T, H]
            h_t: 最后一个时间步的隐状态，shape = [B, H]
        """
        B, T, _ = x.shape
        # 若未指定初始隐状态，需保证全 0 张量与输入 x 处于同一 device 和 dtype
        h_t = torch.zeros(B, self.hidden_size, device=x.device, dtype=x.dtype) if h_0 is None else h_0

        outputs = []
        # 按时间顺序 t = 0, 1, ..., T-1 逐步递推（这也解释了为何传统 RNN 难以沿时间并行）
        for t in range(T):
            h_t = self.cell(x[:, t, :], h_t)     # [B, D_in] + [B, H] -> [B, H]
            outputs.append(h_t.unsqueeze(1))     # 增加时间维 -> [B, 1, H]

        # 沿时间维 dim=1 拼接 -> [B, T, H]
        return torch.cat(outputs, dim=1), h_t


class SeqMNISTClassifier(nn.Module):
    """序列 MNIST 分类器：用于直观对比 ScratchRNN / LSTM / GRU。

    思路：将单通道图像 [B, 1, 28, 28] 去掉通道维得到 [B, 28, 28]，
    视作长度 T=28、每步特征维度 D=28 的序列，用最终隐状态 h_T 做 10 分类。
    """

    def __init__(self, arch: str = "scratch_rnn", hidden_size: int = 128, num_classes: int = 10):
        super().__init__()
        self.arch = arch
        if arch == "scratch_rnn":
            self.encoder = ScratchRNN(28, hidden_size)
        elif arch == "lstm":
            # LSTM 内部同时维护隐状态 h_t 与细胞状态 c_t（时间维度的“残差通道”）
            self.encoder = nn.LSTM(28, hidden_size, batch_first=True)
        elif arch == "gru":
            # GRU 将 h_t 与 c_t 合并，通过更新门和重置门简化参数量
            self.encoder = nn.GRU(28, hidden_size, batch_first=True)
        else:
            raise ValueError(f"Unsupported arch: {arch}")

        # 分类头：将最后时刻隐状态 [B, H] 映射到 10 个数字类别的 logits
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, 28, 28] -> seq: [B, 28, 28]
        seq = x.squeeze(1)
        if self.arch == "scratch_rnn":
            _, h_last = self.encoder(seq)        # h_last: [B, H]
        elif self.arch == "lstm":
            _, (h_n, _) = self.encoder(seq)      # h_n: [num_layers, B, H]
            h_last = h_n[-1]                     # 取顶层最后时刻隐状态 -> [B, H]
        else:
            _, h_n = self.encoder(seq)           # h_n: [num_layers, B, H]
            h_last = h_n[-1]
        return self.head(h_last)                 # [B, num_classes]


def run_unit_test() -> None:
    """单元测试：把 ScratchRNN 的权重拷贝给官方 nn.RNN，验证两者前向输出完全一致。"""
    set_seed(42)
    B, T, D_in, H = 4, 12, 8, 16
    x = torch.randn(B, T, D_in)

    scratch = ScratchRNN(D_in, H)
    official = nn.RNN(D_in, H, nonlinearity="tanh", batch_first=True)

    # 官方 nn.RNN 内部计算是 x @ weight_ih.T + bias_ih + h @ weight_hh.T + bias_hh
    # 因此需要将手写矩阵转置后拷入，且把多余的一份 bias_hh 清零，才能严格等价
    with torch.no_grad():
        official.weight_ih_l0.copy_(scratch.cell.W_xh.T)
        official.weight_hh_l0.copy_(scratch.cell.W_hh.T)
        official.bias_ih_l0.copy_(scratch.cell.b_h)
        official.bias_hh_l0.zero_()

    out_s, h_s = scratch(x)
    out_o, h_o = official(x)

    max_err = (out_s - out_o).abs().max().item()
    h_err = (h_s - h_o.squeeze(0)).abs().max().item()
    assert max_err < 1e-6 and h_err < 1e-6, f"Mismatch: {max_err}, {h_err}"

    # 验证反向传播（BPTT）能正常把梯度传回循环权重 W_hh
    loss = out_s.sum()
    loss.backward()
    assert scratch.cell.W_hh.grad is not None
    print(f"[W03 PASS] ScratchRNN matches nn.RNN (max_err={max_err:.2e}, h_err={h_err:.2e})")


def train_seq_mnist(arch: str = "scratch_rnn", epochs: int = 3, batch_size: int = 128, lr: float = 1e-3) -> None:
    """在序列 MNIST 上训练并评估指定循环架构。"""
    set_seed(42)
    device = get_device()
    # 复用仓库统一 data/ 目录下的 MNIST 数据，避免重复下载占用磁盘
    data_dir = ROOT / "data"
    tf = transforms.ToTensor()
    train_ds = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=tf)
    test_ds = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = SeqMNISTClassifier(arch=arch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    print(f"[W03 Train] arch={arch}, device={device}, epochs={epochs}")
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            # RNN 关键训练技巧：限制梯度全局 L2 范数 <= 5.0，防止 BPTT 连乘引发梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)

        model.eval()
        correct = 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                correct += (model(imgs).argmax(dim=1) == labels).sum().item()
        print(f"  Epoch {ep:02d} | train_loss={total_loss / len(train_ds):.4f} | test_acc={correct / len(test_ds):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="W03 手写 RNN 测试与序列 MNIST 对照训练")
    parser.add_argument("--mode", choices=["test", "train"], default="test", help="运行单测或开始训练")
    parser.add_argument("--arch", choices=["scratch_rnn", "lstm", "gru"], default="scratch_rnn")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    run_unit_test()
    if args.mode == "train":
        train_seq_mnist(arch=args.arch, epochs=args.epochs)
