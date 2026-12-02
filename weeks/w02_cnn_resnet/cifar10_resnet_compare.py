"""在 CIFAR-10 上对照训练同深度的 PlainNet 和 ResNet。"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path.home() / ".cache" / "notefordl" / "cifar10"
BATCH_SIZE = 128
LR = 0.1
SEED = 42
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, use_residual):
        super().__init__()
        self.use_residual = use_residual
        self.stride = stride
        self.channel_pad = (out_channels - in_channels) // 2
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # 两组共用主分支，均执行 Conv → BN → ReLU → Conv → BN。
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # PlainNet 直接对主分支输出做 ReLU，ResNet 先加上 shortcut。
        if self.use_residual:
            shortcut = x
            if self.stride == 2:
                # 跨 Stage 时隔点取样，将 shortcut 的高和宽减半。
                shortcut = x[:, :, ::2, ::2]
                # 再在通道两侧补零，与主分支对齐。Option A 保持两组参数量相同。
                shortcut = F.pad(
                    shortcut, (0, 0, 0, 0, self.channel_pad, self.channel_pad)
                )
            out = out + shortcut
        return self.relu(out)


class CIFARNet(nn.Module):
    def __init__(self, depth, use_residual):
        super().__init__()
        if depth not in (20, 32):
            raise ValueError("depth must be 20 or 32")
        # 深度 = 1 层 stem 卷积 + 3 个 Stage × 每个 Stage 的块数 × 2 层卷积 + 1 层全连接。
        # 因此 20 层每个 Stage 放 3 块，32 层放 5 块。
        blocks_per_stage = (depth - 2) // 6
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        stages = []
        # 各 Stage 输出 (C, H, W) 为 (16, 32, 32)、(32, 16, 16)、(64, 8, 8)。
        for in_channels, out_channels, stride in [
            (16, 16, 1),
            (16, 32, 2),
            (32, 64, 2),
        ]:
            # 第 2、3 个 Stage 的首块下采样并增加通道，其他块保持尺寸。
            blocks = [ResidualBlock(in_channels, out_channels, stride, use_residual)]
            blocks.extend(
                ResidualBlock(out_channels, out_channels, 1, use_residual)
                for _ in range(blocks_per_stage - 1)
            )
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)

        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(
                    layer.weight, mode="fan_out", nonlinearity="relu"
                )

    def forward(self, x):
        x = self.stages(self.stem(x))
        # 全局平均池化把每个 8×8 通道压成一个值，分类层输出 10 个 logits。
        return self.fc(self.pool(x).flatten(1))


def load_cifar10(data_dir):
    # 训练集做随机裁剪和翻转，测试集保持原图。两者使用相同的 RGB 归一化。
    normalize = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_set = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_set = datasets.CIFAR10(root=data_dir, train=False, transform=test_transform)
    return train_set, test_set


@torch.no_grad()
def test_accuracy(model, loader, device):
    # 测试时 BatchNorm 使用训练期间积累的运行统计量。
    model.eval()
    correct = torch.zeros((), dtype=torch.int32, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        # 沿类别维取最高分的类别，累加预测正确的样本数。
        correct += (model(images).argmax(dim=1) == labels).sum(dtype=torch.int32)
    return correct.item() / len(loader.dataset)


def train(use_residual, args, train_set, test_set, device, writer, log, run_dir):
    # 每组在建模前重设种子，从相同的初始权重独立训练。
    torch.manual_seed(SEED)
    model = CIFARNet(args.depth, use_residual).to(
        device, memory_format=torch.channels_last
    )
    loader_options = {
        "batch_size": BATCH_SIZE,
        "num_workers": args.workers,
        "persistent_workers": args.workers > 0,
        "pin_memory": device.type == "cuda",
    }
    # 固定 DataLoader 的种子，让两组使用相同的样本顺序和增强随机序列。
    train_loader = DataLoader(
        train_set,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        **loader_options,
    )
    test_loader = DataLoader(test_set, shuffle=False, **loader_options)
    # 交叉熵直接接收模型输出的 logits 和整数类别标签。
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    name = f"{'ResNet' if use_residual else 'PlainNet'}-{args.depth}"
    best_accuracy = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        for images, labels in train_loader:
            images = images.to(
                device, non_blocking=True, memory_format=torch.channels_last
            )
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            # loss 是当前 batch 的均值，乘回样本数后再求全训练集均值。
            # detach 让指标累计脱离反向传播的计算图。
            total_loss += loss.detach() * labels.size(0)

        avg_loss = total_loss.item() / len(train_set)
        accuracy = test_accuracy(model, test_loader, device)
        best_accuracy = max(best_accuracy, accuracy)
        writer.writerow([epoch, name, f"{avg_loss:.6f}", f"{accuracy:.4f}"])
        # 每轮刷新 CSV 缓冲区，训练过程中也能查看进度。
        log.flush()
        print(
            f"{name} {epoch:3d}/{args.epochs}  Train Loss {avg_loss:.4f}"
            f"  Test Acc {accuracy:.2%}",
            flush=True,
        )
        # 每轮结束更新一次学习率，余弦衰减覆盖整个训练周期。
        scheduler.step()

    # 权重文件保存最后一轮的模型，最佳测试准确率单独用于汇报。
    torch.save(model.state_dict(), run_dir / f"{name}.pth")
    print(f"{name}  Best Test Acc {best_accuracy:.2%}  Final Test Acc {accuracy:.2%}")


def export_comparison(csv_path, depth):
    import pandas as pd
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    metrics = pd.read_csv(csv_path)
    fig = Figure(figsize=(11, 4.2), layout="constrained")
    loss_ax, acc_ax = fig.subplots(1, 2, sharex=True)
    fig.suptitle(f"CIFAR-10 · PlainNet-{depth} vs. ResNet-{depth}", fontsize=16)
    for name, color, linestyle in [
        (f"PlainNet-{depth}", "#B45309", "--"),
        (f"ResNet-{depth}", "#2563EB", "-"),
    ]:
        history = metrics.loc[metrics["model"] == name]
        style = {
            "label": name,
            "color": color,
            "linestyle": linestyle,
            "linewidth": 1.8,
            "marker": "o" if len(history) == 1 else None,
        }
        loss_ax.plot(history["epoch"], history["train_loss"], **style)
        # CSV 中的准确率是 0–1 的比例，绘图时转换为百分数。
        acc_ax.plot(history["epoch"], history["test_accuracy"] * 100, **style)

    loss_ax.set(title="Train Loss", ylabel="Cross-entropy")
    acc_ax.set(title="Test Accuracy", ylabel="Accuracy (%)")
    if depth == 20:
        acc_ax.axhline(90, color="#64748B", linestyle=":", label="90% target")

    for ax in (loss_ax, acc_ax):
        ax.set_xlabel("Epoch")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(alpha=0.25)
        ax.legend()

    output = csv_path.with_name("comparison.svg")
    with rc_context({"svg.fonttype": "none"}):
        fig.savefig(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=(20, 32), default=20)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "outputs" / "w02_cifar10_resnet")
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0:
        parser.error("--epochs must be positive and --workers must be nonnegative")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    train_set, test_set = load_cifar10(args.data_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = args.output_dir / f"{timestamp}_cifar10_depth{args.depth}"
    run_dir.mkdir(parents=True)
    csv_path = run_dir / "metrics.csv"
    print(
        f"Device: {device}  Epochs per model: {args.epochs}  Output: {run_dir}",
        flush=True,
    )

    with csv_path.open("w", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "model", "train_loss", "test_accuracy"])
        # 同一训练流程依次运行两组，False 对应 PlainNet，True 对应 ResNet。
        for use_residual in (False, True):
            train(use_residual, args, train_set, test_set, device, writer, log, run_dir)

    print(f"Comparison: {export_comparison(csv_path, args.depth)}")


# DataLoader 子进程导入脚本时，主入口检查会避免重复启动训练。
if __name__ == "__main__":
    main()
