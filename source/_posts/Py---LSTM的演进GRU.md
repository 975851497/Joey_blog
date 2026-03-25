---
title: 门控循环单元（GRU）
date: 2022-11-20
tags: 深度学习 GRU RNN 序列模型 PyTorch
---

# 门控循环单元（GRU）详解

<!-- more -->

## 一、为什么需要GRU？

LSTM虽然解决了RNN的长期依赖问题，但其结构相对复杂，参数量多，训练较慢。**GRU（Gated Recurrent Unit）** 是LSTM的一种简化变体，由Cho等人于2014年提出。它将LSTM的遗忘门和输入门合并为**更新门**，并融合了细胞状态与隐藏状态，在保持性能的同时减少了参数量，训练效率更高。

## 二、GRU的核心思想

GRU同样使用门控机制控制信息流动，但只有两个门：

- **更新门** \(z_t\)：控制前一时刻的隐藏状态有多少保留到当前时刻
- **重置门** \(r_t\)：控制如何将前一时刻的隐藏状态与当前输入结合

GRU没有独立的细胞状态，直接使用隐藏状态\(h_t\)传递信息。

## 三、门控机制详解

### 1. 重置门
\[
r_t = \sigma(W_r \cdot [h_{t-1}, x_t] + b_r)
\]
重置门决定忽略前一时刻隐藏状态的程度。\(r_t\)接近0时，模型会忽略过去的隐藏状态，只根据当前输入生成候选隐藏状态。

### 2. 更新门
\[
z_t = \sigma(W_z \cdot [h_{t-1}, x_t] + b_z)
\]
更新门决定将多少过去的信息传递到未来。它同时起到了LSTM中遗忘门和输入门的作用。

### 3. 候选隐藏状态
\[
\tilde{h}_t = \tanh(W_h \cdot [r_t * h_{t-1}, x_t] + b_h)
\]
候选隐藏状态结合了重置门过滤后的历史信息与当前输入。

### 4. 最终隐藏状态
\[
h_t = (1 - z_t) * h_{t-1} + z_t * \tilde{h}_t
\]
更新门平衡了旧状态和候选状态：\(z_t\)越大，候选状态贡献越多；\(z_t\)越小，旧状态保留越多。

## 四、PyTorch实战

### 1. 基础GRU层
```python
import torch
import torch.nn as nn

# 定义GRU
gru = nn.GRU(input_size=10,    # 输入特征维度
             hidden_size=20,   # 隐藏层维度
             num_layers=2,     # 堆叠层数
             batch_first=True) # 输入形状为 (batch, seq, feature)

# 随机输入: batch=5, seq_len=3, input_size=10
x = torch.randn(5, 3, 10)

# 初始隐藏状态（默认全0）
h0 = torch.randn(2, 5, 20)  # (num_layers, batch, hidden)

out, hn = gru(x, h0)
print(out.shape)  # (5, 3, 20)
print(hn.shape)   # (2, 5, 20)
```

### 2. 用GRU做情感分类示例
```python
class GRUClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)          # (batch, seq_len, embed_dim)
        out, hn = self.gru(emb)          # out: (batch, seq_len, hidden_dim)
        # 取最后一个时间步的输出
        last_out = out[:, -1, :]          # (batch, hidden_dim)
        logits = self.fc(last_out)        # (batch, num_classes)
        return logits

# 使用示例
model = GRUClassifier(vocab_size=10000, embed_dim=128, hidden_dim=256, num_layers=2, num_classes=2)
x = torch.randint(0, 10000, (16, 20))  # 16个句子，每个长度20
y = model(x)
print(y.shape)  # (16, 2)
```

### 3. 训练循环简例
```python
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(10):
    optimizer.zero_grad()
    outputs = model(x)
    loss = criterion(outputs, torch.randint(0, 2, (16,)))  # 随机标签示例
    loss.backward()
    optimizer.step()
    print(f'Epoch {epoch+1}, Loss: {loss.item():.4f}')
```

## 五、GRU vs LSTM

| 对比维度 | LSTM | GRU |
|---------|------|-----|
| **门数量** | 3个（遗忘、输入、输出） | 2个（更新、重置） |
| **细胞状态** | 有独立的细胞状态\(c_t\) | 无，直接使用隐藏状态\(h_t\) |
| **参数量** | 多（约3倍于隐藏维度的平方） | 少（约2倍于隐藏维度的平方） |
| **训练速度** | 较慢 | 较快 |
| **表达能力** | 强（更灵活） | 略弱（但多数任务差异不大） |
| **适用场景** | 需要精细控制记忆的任务 | 数据量较小或对速度敏感的任务 |

研究表明，在多项任务中GRU能达到与LSTM相当的性能，但训练更快。因此GRU常作为LSTM的轻量替代品。

## 六、GRU的优缺点

**优点：**
- 结构简单，参数量少，训练速度快
- 不易过拟合（在小数据集上表现更好）
- 同样能缓解梯度消失，捕捉长距离依赖

**缺点：**
- 表达能力略弱于LSTM（理论上）
- 仍为串行计算，无法并行（与LSTM相同）

## 七、应用场景

GRU广泛应用于需要处理序列数据的各类任务，尤其适合计算资源受限或需要快速迭代的场景：

- **文本分类**（如情感分析、垃圾邮件检测）
- **机器翻译**（编码器-解码器框架）
- **语音识别**（声学模型）
- **时间序列预测**（股票、天气、电力）
- **生成任务**（文本生成、诗歌创作）

## 八、总结

GRU是LSTM的一种高效简化版本，通过融合门控机制减少了参数量，同时保持了处理长期依赖的能力。它在多数任务中能达到与LSTM相当的性能，但训练更快，是实践中值得优先尝试的循环神经网络变体。理解GRU有助于深入掌握现代序列模型的设计思想，并为选择合适模型提供依据。