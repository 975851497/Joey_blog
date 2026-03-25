---
title: 长短期记忆网络（LSTM）
date: 2022-10-18
tags: 深度学习 LSTM RNN 序列模型 PyTorch
---

# 长短期记忆网络（LSTM）深入解析

<!-- more -->

## 一、为什么需要LSTM？

传统RNN在处理长序列时面临**梯度消失/爆炸**问题，导致难以学习长期依赖关系。例如，预测一段话末尾的词可能需要依赖开头的信息，而RNN的梯度在反向传播中指数衰减，使得早期信息无法更新权重。

**LSTM（Long Short-Term Memory）** 通过引入**门控机制**和**细胞状态**，让网络能够自主选择记住或遗忘信息，从而有效捕捉长距离依赖。

## 二、LSTM的核心思想

LSTM的核心是**细胞状态**（cell state）\(C_t\)，它像一条信息传送带，贯穿整个序列，只经过少量线性变换，梯度可以顺畅流动。三个门控单元控制信息的流入与流出：

- **遗忘门**：决定丢弃哪些旧信息
- **输入门**：决定存储哪些新信息
- **输出门**：决定输出哪些信息

![](https://upload.wikimedia.org/wikipedia/commons/6/63/Long_Short-Term_Memory.svg)

## 三、门控机制详解

### 1. 遗忘门
\[
f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)
\]
读取 \(h_{t-1}\) 和 \(x_t\)，输出0~1之间的值，1表示“完全保留”，0表示“完全遗忘”。

### 2. 输入门
\[
i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)
\]
\[
\tilde{C}_t = \tanh(W_c \cdot [h_{t-1}, x_t] + b_c)
\]
输入门决定更新哪些值，\(\tilde{C}_t\) 生成候选新信息。

### 3. 细胞状态更新
\[
C_t = f_t * C_{t-1} + i_t * \tilde{C}_t
\]
遗忘旧信息，加入新信息。

### 4. 输出门
\[
o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)
\]
\[
h_t = o_t * \tanh(C_t)
\]
输出门决定输出哪些细胞状态信息，并生成隐藏状态。

## 四、PyTorch实战

### 1. 基础LSTM层
```python
import torch
import torch.nn as nn

# 定义LSTM
lstm = nn.LSTM(input_size=10,    # 输入特征维度
               hidden_size=20,   # 隐藏层维度
               num_layers=2,     # 堆叠层数
               batch_first=True) # 输入形状为 (batch, seq, feature)

# 随机输入: batch=5, seq_len=3, input_size=10
x = torch.randn(5, 3, 10)

# 初始隐藏状态和细胞状态（默认全0）
h0 = torch.randn(2, 5, 20)  # (num_layers, batch, hidden)
c0 = torch.randn(2, 5, 20)

out, (hn, cn) = lstm(x, (h0, c0))
print(out.shape)  # (5, 3, 20)
print(hn.shape)   # (2, 5, 20)
print(cn.shape)   # (2, 5, 20)
```

### 2. 用LSTM做文本分类示例
```python
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)          # (batch, seq_len, embed_dim)
        out, (hn, cn) = self.lstm(emb)   # out: (batch, seq_len, hidden_dim)
        # 取最后一个时间步的输出
        last_out = out[:, -1, :]          # (batch, hidden_dim)
        logits = self.fc(last_out)        # (batch, num_classes)
        return logits

# 使用示例
model = LSTMClassifier(vocab_size=10000, embed_dim=128, hidden_dim=256, num_layers=2, num_classes=2)
x = torch.randint(0, 10000, (16, 20))  # 16个句子，每个长度20
y = model(x)
print(y.shape)  # (16, 2)
```

## 五、LSTM的优缺点

| 优点 | 缺点 |
|------|------|
| 有效解决梯度消失，捕捉长距离依赖 | 参数量大，训练较慢 |
| 门控机制让模型更灵活 | 难以并行计算（串行时间步） |
| 适用于多种序列任务 | 对超参数敏感 |

## 六、LSTM vs GRU

GRU是LSTM的简化变体，将遗忘门和输入门合并为**更新门**，并融合细胞状态与隐藏状态。参数更少，训练更快，但在某些任务上表达能力略弱于LSTM。

| 对比 | LSTM | GRU |
|------|------|-----|
| 门数量 | 3个门 | 2个门 |
| 细胞状态 | 有独立细胞状态 | 无细胞状态，隐藏状态直接传递 |
| 参数量 | 多 | 少 |
| 训练速度 | 慢 | 快 |

## 七、应用场景

- **自然语言处理**：机器翻译、情感分析、命名实体识别
- **语音识别**：声学建模、语音合成
- **时间序列预测**：股票预测、电力负荷预测
- **生成任务**：文本生成、手写生成

## 八、总结

LSTM通过精巧的门控设计，让循环神经网络具备了长期记忆能力，成为处理序列数据的经典模型。尽管Transformer在许多任务上取代了它，但LSTM在低延迟、小规模场景仍有其不可替代的价值。理解LSTM是掌握现代序列模型的重要一步。