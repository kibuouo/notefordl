import torch
import torch.nn as nn

# 1. 准备数据
X = torch.tensor([
    [[1.], [2.], [3.]],
    [[2.], [3.], [4.]],
    [[3.], [4.], [5.]]
])

y = torch.tensor([[4.], [5.], [6.]])

# 2. 定义 RNN 模型
class RNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=16,
            batch_first=True
        )
        self.fc = nn.Linear(16, 1)

    def forward(self, x):
        out, h = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out

# 3. 初始化模型
model = RNN()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 4. 训练模型
for epoch in range(500):
    pred = model(X)
    loss = criterion(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")

# 5. 测试模型
model.eval()
with torch.no_grad():
    test = torch.tensor([[[2.5], [3.5], [4.5]]])
    print("预测结果:", model(test).item())
    print("期望结果: 5.5")