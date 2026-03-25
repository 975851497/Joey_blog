---
title: PyTorch基础入门：张量、自动求导与简单模型
date: 2022-05-18
tags: Python PyTorch 深度学习
---

# PyTorch 快速上手

<!-- more -->

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# ================== 1. 张量基础 ==================
# 从列表创建
t1 = torch.tensor([1, 2, 3])
t2 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

# 特殊初始化
zeros = torch.zeros(2, 3)
ones = torch.ones(2, 2)
eye = torch.eye(3)           # 单位矩阵
rand = torch.randn(3, 3)      # 标准正态分布
arange = torch.arange(0, 10, 2)  # [0,2,4,6,8]

# 张量属性
print(t2.shape)      # torch.Size([2, 2])
print(t2.dtype)      # torch.float32
print(t2.device)     # cpu

# 与 NumPy 互转
arr = np.array([1, 2, 3])
t_from_np = torch.from_numpy(arr)   # numpy -> tensor
arr_back = t_from_np.numpy()        # tensor -> numpy

# ================== 2. 张量操作 ==================
x = torch.tensor([[1, 2, 3], [4, 5, 6]])

# 索引切片
print(x[1, 2])        # 6
print(x[:, 1:3])      # 所有行，第2-3列

# 形状变换
y = x.view(3, 2)      # 改变形状（3行2列）
z = x.reshape(-1)     # 展平为1维

# 数学运算
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])
print(a + b)          # [5,7,9]
print(a * b)          # [4,10,18]
print(torch.dot(a, b))# 点积 32
print(a.mean())       # 2.0
print(a.pow(2))       # 平方 [1,4,9]

# 拼接与拆分
c = torch.stack((a, b))   # 堆叠为2行
d = torch.cat((a, b))     # 连接为1维 [1,2,3,4,5,6]
split = torch.chunk(c, 2, dim=0)  # 分割成2块

# ================== 3. 自动求导 ==================
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2 + 3 * x + 1
y.backward()          # 自动求导
print(x.grad)         # dy/dx = 2x+3 = 7

# 更复杂的例子
x = torch.randn(3, requires_grad=True)
y = x.sum()
y.backward()
print(x.grad)         # 全1

# 梯度清零
x.grad.zero_()

# ================== 4. 设备管理 ==================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

t = torch.randn(2, 2).to(device)  # 移动到GPU
# t = t.cpu()  # 移回CPU

# ================== 5. 构建简单模型 ==================
class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)  # 输入1维，输出1维
    
    def forward(self, x):
        return self.linear(x)

model = LinearModel().to(device)

# 损失函数和优化器
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 生成模拟数据
x_train = torch.linspace(0, 10, 100).reshape(-1, 1).to(device)
y_train = 2 * x_train + 3 + torch.randn_like(x_train) * 2  # y = 2x+3 +噪声

# ================== 6. 训练循环 ==================
epochs = 100
for epoch in range(epochs):
    # 前向传播
    y_pred = model(x_train)
    loss = criterion(y_pred, y_train)
    
    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 20 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

# 查看训练后的参数
w, b = model.linear.weight.item(), model.linear.bias.item()
print(f"训练结果: y = {w:.2f}x + {b:.2f}")

# ================== 7. 保存与加载 ==================
torch.save(model.state_dict(), 'model.pth')
model.load_state_dict(torch.load('model.pth'))
model.eval()  # 切换到评估模式

# ================== 8. 简单卷积网络示例 ==================
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)  # 输入1通道，输出16通道
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(16 * 14 * 14, 10)       # 假设输入28x28
    
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))     # 14x14
        x = x.view(-1, 16 * 14 * 14)
        x = self.fc1(x)
        return x

cnn = SimpleCNN()
print(cnn)
```