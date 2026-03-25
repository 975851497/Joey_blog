---
title: 序列到序列模型(Seq2Seq)
date: 2022-12-18
tags: 深度学习 Seq2Seq 机器翻译 注意力机制 PyTorch
categories:
  - 技术笔记
---

# 序列到序列模型（Seq2Seq）详解

<!-- more -->

## 一、什么是Seq2Seq？

序列到序列（Sequence-to-Sequence, Seq2Seq）模型是一类将**输入序列**映射为**输出序列**的深度学习框架，由Sutskever等人于2014年提出。它解决了传统神经网络无法处理变长输入输出的问题，成为机器翻译、文本摘要、对话系统等任务的基础。

**核心思想**：使用两个RNN（或其变体）分别作为编码器和解码器：
- **编码器**：读取输入序列，将其编码为一个固定长度的**上下文向量**
- **解码器**：根据上下文向量，逐步生成输出序列

## 二、基础架构

### 1. 编码器
编码器通常是一个RNN（LSTM/GRU），逐个时间步读取输入序列 \(x_1, x_2, ..., x_T\)，更新隐藏状态 \(h_t\)。最终隐藏状态 \(h_T\)（或所有状态的聚合）作为**上下文向量** \(c\) 传递给解码器。

### 2. 解码器
解码器是另一个RNN，以上下文向量 \(c\) 作为初始隐藏状态 \(s_0 = c\)，并逐步生成输出序列 \(y_1, y_2, ..., y_{T'}\)。每个时间步的输入是上一时刻的输出（训练时常用真实标签，即**教师强制**），隐藏状态更新公式为：
\[
s_t = f(s_{t-1}, y_{t-1})
\]
输出概率分布：
\[
P(y_t | y_{<t}, c) = \text{softmax}(W_s s_t + b)
\]

### 3. 简单PyTorch实现（无注意力）
```python
import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
    
    def forward(self, x):
        # x: (batch, seq_len)
        embedded = self.embedding(x)          # (batch, seq_len, embed_dim)
        output, hidden = self.gru(embedded)   # hidden: (1, batch, hidden_dim)
        return hidden  # 返回最后一个时间步的隐藏状态作为上下文

class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x, hidden):
        # x: (batch, 1) 当前输入词
        embedded = self.embedding(x)          # (batch, 1, embed_dim)
        output, hidden = self.gru(embedded, hidden)  # output: (batch, 1, hidden_dim)
        prediction = self.fc(output.squeeze(1))       # (batch, vocab_size)
        return prediction, hidden

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
    
    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        # src: (batch, src_len), tgt: (batch, tgt_len)
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.fc.out_features
        
        # 编码器
        hidden = self.encoder(src)
        
        # 初始化解码器输入为 <SOS>
        decoder_input = tgt[:, 0].unsqueeze(1)  # (batch, 1)
        
        # 存储输出
        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(src.device)
        
        for t in range(1, tgt_len):
            decoder_output, hidden = self.decoder(decoder_input, hidden)
            outputs[:, t, :] = decoder_output
            # 决定是否使用教师强制
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            decoder_input = tgt[:, t].unsqueeze(1) if teacher_force else decoder_output.argmax(1).unsqueeze(1)
        
        return outputs
```

## 三、基础Seq2Seq的瓶颈

上述模型将整个输入序列压缩到一个固定长度的向量 \(c\) 中，当输入序列较长时，这个向量难以携带所有信息，导致**信息丢失**。这是早期Seq2Seq的主要缺陷。

## 四、注意力机制的引入

为了解决信息瓶颈，Bahdanau等人在2015年引入了**注意力机制**。其核心思想是：解码器在每个时间步，**动态地关注编码器输出的不同部分**，而不是依赖单一的上下文向量。

### 1. 注意力计算步骤
- 计算解码器当前隐藏状态 \(s_t\) 与编码器每个时间步隐藏状态 \(h_i\) 的**注意力分数** \(e_{ti}\)
- 通过softmax归一化得到注意力权重 \(\alpha_{ti}\)
- 计算加权和得到**上下文向量** \(c_t = \sum_i \alpha_{ti} h_i\)
- 将 \(c_t\) 与当前解码器输入结合，预测输出

### 2. 带注意力的解码器实现
```python
class AttentionDecoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.attn = nn.Linear(hidden_dim * 2, hidden_dim)  # 用于计算注意力分数
        self.v = nn.Linear(hidden_dim, 1, bias=False)
        self.fc = nn.Linear(hidden_dim * 2, vocab_size)
    
    def forward(self, x, hidden, encoder_outputs):
        # x: (batch, 1)
        # hidden: (1, batch, hidden_dim)
        # encoder_outputs: (batch, src_len, hidden_dim)
        embedded = self.embedding(x)                    # (batch, 1, embed_dim)
        
        # 计算注意力权重
        hidden_expanded = hidden.repeat(encoder_outputs.size(1), 1, 1).permute(1, 0, 2)  # (batch, src_len, hidden_dim)
        energy = torch.tanh(self.attn(torch.cat((hidden_expanded, encoder_outputs), dim=2)))  # (batch, src_len, hidden_dim)
        attention = self.v(energy).squeeze(2)            # (batch, src_len)
        attention_weights = torch.softmax(attention, dim=1)  # (batch, src_len)
        
        # 计算上下文向量
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)  # (batch, 1, hidden_dim)
        
        # GRU输入结合上下文
        gru_input = torch.cat((embedded, context), dim=2)  # (batch, 1, embed_dim+hidden_dim)
        output, hidden = self.gru(gru_input, hidden)
        output = output.squeeze(1)                         # (batch, hidden_dim)
        context = context.squeeze(1)                        # (batch, hidden_dim)
        
        # 最终预测
        prediction = self.fc(torch.cat((output, context), dim=1))  # (batch, vocab_size)
        return prediction, hidden, attention_weights
```

## 五、训练技巧

- **教师强制**：训练时以一定概率使用真实标签作为下一输入，加速收敛
- **梯度裁剪**：防止梯度爆炸
- **Beam Search**：推理时保留多个候选序列，提高生成质量

## 六、应用领域

| 任务 | 输入 | 输出 |
|------|------|------|
| 机器翻译 | 源语言句子 | 目标语言句子 |
| 文本摘要 | 长文档 | 简短摘要 |
| 对话系统 | 用户消息 | 系统回复 |
| 语音识别 | 语音特征 | 文本转录 |
| 代码生成 | 自然语言描述 | 代码片段 |

## 七、总结与展望

Seq2Seq模型是序列生成任务的基石，注意力机制的引入极大提升了其处理长序列的能力。尽管当前Transformer已成为主流（其本质是编码器-解码器+自注意力），但理解Seq2Seq的基本原理仍是掌握现代NLP模型的关键。从经典Seq2Seq到注意力机制，再到Transformer，我们可以看到深度学习在序列建模上的演进脉络。