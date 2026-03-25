---
title: Transformer
date: 2023-03-20
tags: 深度学习 Transformer 注意力机制 NLP PyTorch
---

# Transformer 完全解析：从注意力机制到革命性架构

<!-- more -->

## 一、为什么需要Transformer？

在Transformer出现之前，RNN及其变体（LSTM/GRU）是处理序列任务的主流模型。但它们存在两个致命缺陷：

1. **串行计算**：必须按时间步顺序处理，无法并行，训练效率低。
2. **长距离依赖**：即使有门控机制，长序列的信息传递仍有损耗。

2017年，Google在论文《Attention Is All You Need》中提出了**Transformer**，完全抛弃RNN结构，仅依赖**注意力机制**，实现了并行计算和全局感受野，彻底改变了NLP领域。

## 二、Transformer核心思想

Transformer遵循编码器-解码器架构，但内部全部由**自注意力**和**前馈网络**组成。

- **自注意力**：计算序列中每个位置与其他所有位置的相关性，捕捉全局依赖。
- **多头注意力**：并行多个自注意力，关注不同维度的信息。
- **位置编码**：为序列添加位置信息，弥补自注意力对顺序不敏感的缺陷。

## 三、模型架构详解

![](https://miro.medium.com/max/1400/1*BHzGVskWGS_3jEcYYi6miQ.png)

### 1. 输入嵌入与位置编码

由于自注意力无法感知词序，需要显式添加位置信息：
\[
PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d_{model}})
\]
\[
PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d_{model}})
\]

```python
import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]
```

### 2. 自注意力机制

自注意力通过三个矩阵计算：查询（Q）、键（K）、值（V）。

\[
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

缩放因子 \(\sqrt{d_k}\) 防止点积过大导致梯度消失。

```python
class SelfAttention(nn.Module):
    def __init__(self, d_model, d_k, d_v):
        super().__init__()
        self.d_k = d_k
        self.W_q = nn.Linear(d_model, d_k)
        self.W_k = nn.Linear(d_model, d_k)
        self.W_v = nn.Linear(d_model, d_v)
    
    def forward(self, x):
        # x: (batch, seq_len, d_model)
        Q = self.W_q(x)  # (batch, seq_len, d_k)
        K = self.W_k(x)  # (batch, seq_len, d_k)
        V = self.W_v(x)  # (batch, seq_len, d_v)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (batch, seq_len, seq_len)
        attn_weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)  # (batch, seq_len, d_v)
        return output, attn_weights
```

### 3. 多头注意力

将多个自注意力并行，捕捉不同子空间的信息，然后拼接。

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        
        # 线性变换并分头
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_v).transpose(1, 2)
        
        # 计算注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, V)  # (batch, num_heads, seq_len, d_v)
        
        # 拼接多头
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        output = self.W_o(context)  # (batch, seq_len, d_model)
        return output
```

### 4. 前馈网络

每个注意力层后接一个两层的全连接网络：
\[
\text{FFN}(x) = \text{ReLU}(xW_1 + b_1)W_2 + b_2
\]

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        return self.linear2(self.relu(self.linear1(x)))
```

### 5. 编码器层

每个编码器层包含：多头注意力 + 残差连接 + 层归一化 + 前馈网络。

```python
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # 多头注意力 + 残差连接
        attn_output = self.self_attn(x)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 前馈网络 + 残差连接
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x
```

### 6. 完整编码器

```python
class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # x: (batch, seq_len)
        x = self.embedding(x) * math.sqrt(self.embedding.embedding_dim)
        x = self.pos_encoding(x)
        x = self.dropout(x)
        
        for layer in self.layers:
            x = layer(x)
        return x
```

### 7. 解码器

解码器在编码器基础上增加了**掩码多头注意力**（防止看到未来信息）和**编码器-解码器注意力**（关注输入序列）。

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.masked_self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, encoder_output, mask=None):
        # 掩码自注意力
        attn_output = self.masked_self_attn(x)  # 实际需要传入mask
        x = self.norm1(x + self.dropout(attn_output))
        
        # 编码器-解码器注意力
        cross_output = self.cross_attn(x, encoder_output, encoder_output)  # Q来自解码器，K/V来自编码器
        x = self.norm2(x + self.dropout(cross_output))
        
        # 前馈网络
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        return x
```

## 四、Transformer的优势

| 特性 | RNN | Transformer |
|------|-----|-------------|
| **计算方式** | 串行，无法并行 | 并行，训练极快 |
| **长距离依赖** | 弱（梯度消失） | 强（直接连接任意位置） |
| **路径长度** | O(n) | O(1) |
| **可解释性** | 较差 | 注意力权重可视化 |
| **硬件利用** | 低 | 高（GPU矩阵运算） |

## 五、从Transformer到预训练模型

Transformer架构催生了大量预训练模型：

- **BERT**：Transformer编码器堆叠，双向语言模型
- **GPT**：Transformer解码器堆叠，自回归生成
- **T5**：编码器-解码器完整架构，统一各类NLP任务

## 六、PyTorch简化实现

```python
class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8, d_ff=2048, num_layers=6, max_len=100, dropout=0.1):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, d_model, num_heads, d_ff, num_layers, max_len, dropout)
        self.decoder = Decoder(tgt_vocab_size, d_model, num_heads, d_ff, num_layers, max_len, dropout)
        self.fc = nn.Linear(d_model, tgt_vocab_size)
    
    def forward(self, src, tgt):
        # src: (batch, src_len), tgt: (batch, tgt_len)
        encoder_output = self.encoder(src)
        decoder_output = self.decoder(tgt, encoder_output)
        output = self.fc(decoder_output)  # (batch, tgt_len, tgt_vocab_size)
        return output
```

## 七、总结

Transformer通过**自注意力机制**彻底改变了序列建模的方式。它抛弃了循环结构，实现了并行计算和全局信息交互，成为现代NLP的基石。无论是BERT、GPT还是T5，其核心都可追溯到这个简洁而强大的架构。理解Transformer，是进入深度学习前沿的必经之路。