---
title: 循环神经网络（RNN）
date: 2022-09-10
tags: 深度学习 RNN LSTM GRU 序列模型
---

# 循环神经网络（RNN）详解

<!-- more -->

循环神经网络（Recurrent Neural Network, RNN）是一类专门用于处理**序列数据**的神经网络。与传统前馈网络不同，RNN拥有**记忆能力**，能够捕捉时间序列中的依赖关系。

## 一、为什么需要RNN？

传统神经网络（如全连接网络、CNN）假设输入之间相互独立，但在处理序列数据（文本、语音、时间序列）时，上下文信息至关重要。例如：

- 预测句子下一个词需要前文信息
- 语音识别需要考虑前后音节的关联

RNN通过引入**循环连接**，让信息在时间步之间传递，从而具备处理序列的能力。

## 二、RNN的核心原理

### 结构
RNN在每个时间步接收当前输入 \(x_t\) 和上一时间步的隐藏状态 \(h_{t-1}\)，输出当前隐藏状态 \(h_t\) 和预测 \(y_t\)。

![](https://upload.wikimedia.org/wikipedia/commons/b/b5/Recurrent_neural_network_unfold.svg)

### 数学公式
\[
h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b_h)
\]
\[
y_t = W_{hy}h_t + b_y
\]

- \(x_t\)：当前输入
- \(h_t\)：当前隐藏状态（记忆）
- \(W\)：权重矩阵（所有时间步共享）

### 前向传播示例（PyTorch）
```python
import torch
import torch.nn as nn

rnn = nn.RNN(input_size=10, hidden_size=20, batch_first=True)
x = torch.randn(5, 3, 10)  # (batch, seq_len, input_size)
out, h_n = rnn(x)
print(out.shape)  # (5, 3, 20)
print(h_n.shape)  # (1, 5, 20) 最后一层隐藏状态
```

## 三、RNN的训练：BPTT

RNN使用**随时间反向传播**（Backpropagation Through Time, BPTT）算法：

1. 将RNN按时间步展开成深度网络
2. 计算每个时间步的损失
3. 反向传播梯度，更新共享权重

但BPTT面临严重问题：**梯度消失**和**梯度爆炸**。

## 四、RNN的困境：长期依赖问题

当序列较长时，早期信息很难传递到最后。原因在于梯度在反向传播过程中不断乘以权重矩阵，若权重矩阵的特征值小于1，梯度会指数衰减到0（梯度消失）；若大于1，则梯度爆炸。

**后果**：RNN只能捕捉短距离依赖，难以学习长距离关系（如文本中远距离的指代）。

## 五、改进方案：LSTM与GRU

### 1. LSTM（长短期记忆网络）

LSTM引入**门控机制**和**细胞状态**，让信息可以选择性通过。

- **遗忘门**：决定丢弃哪些旧信息
- **输入门**：决定存储哪些新信息  
- **输出门**：决定输出哪些信息

细胞状态\(C_t\)像一条传送带，只经过少量线性变换，梯度可以顺畅流动，有效缓解梯度消失。

**PyTorch实现**：
```python
lstm = nn.LSTM(input_size=10, hidden_size=20, batch_first=True)
x = torch.randn(5, 3, 10)
out, (h_n, c_n) = lstm(x)
print(out.shape)  # (5,3,20)
```

### 2. GRU（门控循环单元）

GRU是LSTM的简化版本，将遗忘门和输入门合并为**更新门**，并合并细胞状态与隐藏状态，参数更少，训练更快。

```python
gru = nn.GRU(input_size=10, hidden_size=20, batch_first=True)
x = torch.randn(5, 3, 10)
out, h_n = gru(x)
```

## 六、RNN的应用场景

- **自然语言处理**：文本分类、机器翻译、情感分析
- **语音识别**：声学模型、语音合成
- **时间序列预测**：股票预测、天气预测
- **序列生成**：文本生成、音乐生成

## 七、现代替代方案：Transformer

近年来，基于自注意力机制的**Transformer**逐渐取代RNN成为序列建模的主流。Transformer通过并行计算和全局感受野，解决了RNN的长距离依赖和串行计算问题。但在某些小规模或低延迟场景，RNN及其变体仍有应用价值。

## 总结

| 模型 | 优点 | 缺点 |
|------|------|------|
| RNN | 结构简单，适合短序列 | 梯度消失/爆炸，长距离依赖弱 |
| LSTM | 门控机制，有效缓解梯度消失 | 参数多，计算量大 |
| GRU | 参数更少，训练快 | 表达能力略弱于LSTM |

RNN是深度学习处理序列数据的基石，理解它的原理和问题，有助于我们更好地选择和使用现代序列模型。