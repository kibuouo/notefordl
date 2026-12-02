from datetime import datetime
from pathlib import Path
import sys

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 将仓库根目录加入搜索路径，方便直接运行本脚本时导入公共绘图工具
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weeks.utils.plot_utils import export_accuracy_chart

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

class ResidualBlock(nn.Module):
    #定义残差块的初始化函数
    def __init__(self, channels):
        super().__init__()
        #定义残差块的卷积层、批归一化层和激活函数
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        #定义第二个卷积层和批归一化层
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
    #定义前向传播函数
    def forward(self, x):
        #残差连接
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        #y=F(x)+x
        out = out + identity
        out = self.relu(out)

        return out


# 0. 卷积层
class ResCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=8,
            kernel_size=3,
            padding=1
        )
# 新增残差块
        self.resblock = ResidualBlock(8)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(8 * 14 * 14, 10)

    def forward(self, x):
        x = self.conv(x)        # [64, 8, 28, 28]
        x = torch.relu(x)      # 激活函数
        #经过残差块
        x = self.resblock(x)   # [64, 8, 28, 28]
        x = self.pool(x)       # [64, 8, 14, 14]
        x = torch.flatten(x, 1) # [64, 1568]
        x = self.fc(x)         # [64, 10]
        return x


# 1. 准备数据（统一指向仓库根目录的 data/ 与 outputs/）
data_dir = ROOT / "data"
save_dir = ROOT / "outputs" / "w02_mnist_cnn"
save_dir.mkdir(parents=True, exist_ok=True)
EPOCHS = 50
BATCH_SIZE = 64
LR = 0.01
train_set = datasets.MNIST(
    root=data_dir,
    train=True,# 训练集
    download=True,# 下载数据集
    transform=transforms.ToTensor() # 将图像转换为张量
)
test_set = datasets.MNIST(
    root=data_dir,
    train=False,# 测试集
    download=True,# 下载数据集
    transform=transforms.ToTensor() # 将图像转换为张量
)
loader = DataLoader(
    train_set,
    batch_size=BATCH_SIZE,
    shuffle=True
)
test_loader = DataLoader(
    test_set,
    batch_size=BATCH_SIZE,
    shuffle=False # 测试集不需要打乱
)
# 2. 定义模型
model = ResCNN().to(device)

# 3. 损失函数
criterion = nn.CrossEntropyLoss()

# 4. 优化器
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=LR
)

# 5. 训练
history = []
for epoch in range(EPOCHS):
    model.train()  # 设置模型为训练模式
    total_loss = 0 

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1}: 平均损失 = {avg_loss:.4f}")
    # 训练结束后测试
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)

            predicted = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    history.append({
        "epoch": epoch + 1,
        "train_loss": avg_loss,
        "test_accuracy": accuracy
    })
    print(f"测试准确率：{accuracy * 100:.2f}%")

time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
# 保存训练指标
csv_path = save_dir / f"{time_str}_Rescnn_lr{LR}_batch{BATCH_SIZE}.csv" # 保存 CSV 文件路径
df = pd.DataFrame(history)

df.to_csv(
    csv_path,
    index=False,
    float_format="%.4f" # 小数位
)
export_accuracy_chart(csv_path) # 导出准确率图表
# 保存训练好的模型参数
torch.save(
    model.state_dict(),
    save_dir / f"{time_str}_Rescnn_model.pth"
)
    