---
title: Seq2Seq + Attention
date: 2023-02-15
tags: 深度学习 Seq2Seq 注意力机制 机器翻译 PyTorch
categories:
  - 技术笔记
---

# Seq2Seq + Attention：让模型学会关注重点

<!-- more -->

## 一、经典Seq2Seq的瓶颈

在基础的Seq2Seq模型中，编码器将整个输入序列压缩成一个固定长度的**上下文向量**（通常是最后一个时间步的隐藏状态）。解码器仅基于这个向量生成输出序列。

这种方法存在明显缺陷：
- **信息瓶颈**：当输入序列较长时，单一向量难以承载所有信息，早期输入会被“遗忘”。
- **长距离依赖弱**：解码器无法直接访问输入序列的细节，导致生成质量下降，尤其是在机器翻译等任务中。

## 二、注意力机制的引入

为了解决上述问题，Bahdanau等人于2015年提出了**注意力机制（Attention Mechanism）**。其核心思想是：**在解码每个时间步时，模型自动关注输入序列中最相关的部分**，而不是依赖单一的上下文向量。

**直观理解**：翻译句子“I love you”时，生成“我”应该关注“I”，生成“爱”应该关注“love”，生成“你”应该关注“you”。注意力机制正是实现这种动态对齐的关键。

## 三、注意力机制原理

### 1. 基本步骤

假设编码器输出所有时间步的隐藏状态 \( h_1, h_2, ..., h_T \)，解码器在当前时间步 \( t \) 的隐藏状态为 \( s_t \)（计算 \( s_t \) 之前的状态）。

1. **计算注意力分数**：衡量 \( s_t \) 与每个编码器隐藏状态 \( h_i \) 的相关性。
   \[
   e_{ti} = \text{score}(s_t, h_i)
   \]
   常用的评分函数有：
   - **加法注意力（Bahdanau）**：\( e_{ti} = v^T \tanh(W_1 s_t + W_2 h_i) \)
   - **乘法注意力（Luong）**：\( e_{ti} = s_t^T W h_i \) 或 \( e_{ti} = s_t^T h_i \)

2. **归一化得到注意力权重**：
   \[
   \alpha_{ti} = \frac{\exp(e_{ti})}{\sum_{j=1}^{T} \exp(e_{tj})}
   \]

3. **计算上下文向量**：加权求和编码器隐藏状态。
   \[
   c_t = \sum_{i=1}^{T} \alpha_{ti} h_i
   \]

4. **结合上下文向量**：将 \( c_t \) 与当前解码器输入/隐藏状态结合，用于预测输出。

### 2. 两种经典注意力机制对比

| 类型 | 评分函数 | 特点 |
|------|---------|------|
| **Bahdanau Attention**（加法） | \( v^T \tanh(W_1 s_t + W_2 h_i) \) | 参数多，更灵活，常用于RNN |
| **Luong Attention**（乘法） | \( s_t^T W h_i \) 或 点积 | 计算效率高，简单有效 |

## 四、PyTorch实现

下面以 **Luong的乘法注意力** 为例，实现一个带注意力的Seq2Seq模型。

### 1. 编码器（与基础版相同）
```python
import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
    
    def forward(self, x):
        embedded = self.embedding(x)          # (batch, src_len, embed_dim)
        outputs, hidden = self.gru(embedded)  # outputs: (batch, src_len, hidden_dim)
        return outputs, hidden
```

### 2. 带注意力的解码器（Luong风格）
```python
class AttentionDecoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.Wa = nn.Linear(hidden_dim, hidden_dim, bias=False)  # 用于变换s_t
        self.v = nn.Linear(hidden_dim, 1, bias=False)            # 用于计算分数（可选）
        self.fc = nn.Linear(hidden_dim * 2, vocab_size)          # 拼接上下文后预测
    
    def forward(self, x, hidden, encoder_outputs):
        # x: (batch, 1)
        # hidden: (1, batch, hidden_dim)
        # encoder_outputs: (batch, src_len, hidden_dim)
        
        # 1. 嵌入当前输入
        embedded = self.embedding(x)          # (batch, 1, embed_dim)
        
        # 2. GRU前向一步（暂时未用注意力）
        gru_out, hidden = self.gru(embedded, hidden)  # gru_out: (batch, 1, hidden_dim)
        
        # 3. 计算注意力权重（Luong的“乘法”变体）
        #   使用当前GRU输出作为查询
        query = gru_out.squeeze(1)             # (batch, hidden_dim)
        # 计算分数: score = query * encoder_outputs 的点积
        # encoder_outputs: (batch, src_len, hidden_dim) -> (batch, hidden_dim, src_len)
        scores = torch.bmm(query.unsqueeze(1), encoder_outputs.transpose(1, 2))  # (batch, 1, src_len)
        attn_weights = torch.softmax(scores, dim=2)  # (batch, 1, src_len)
        
        # 4. 计算上下文向量
        context = torch.bmm(attn_weights, encoder_outputs)  # (batch, 1, hidden_dim)
        
        # 5. 拼接GRU输出和上下文向量
        combined = torch.cat((gru_out, context), dim=2)     # (batch, 1, hidden_dim*2)
        
        # 6. 输出预测
        output = self.fc(combined.squeeze(1))               # (batch, vocab_size)
        return output, hidden, attn_weights.squeeze(1)
```

### 3. 完整的Seq2Seq模型
```python
class Seq2SeqAttention(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
    
    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.fc.out_features
        
        # 编码
        encoder_outputs, hidden = self.encoder(src)  # hidden: (1, batch, hidden_dim)
        
        # 解码器初始输入为 <SOS>
        decoder_input = tgt[:, 0].unsqueeze(1)       # (batch, 1)
        
        # 存储输出
        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(src.device)
        attentions = torch.zeros(batch_size, tgt_len, src.size(1)).to(src.device)
        
        for t in range(1, tgt_len):
            decoder_output, hidden, attn_weights = self.decoder(decoder_input, hidden, encoder_outputs)
            outputs[:, t, :] = decoder_output
            attentions[:, t, :] = attn_weights
            
            # 教师强制
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            decoder_input = tgt[:, t].unsqueeze(1) if teacher_force else decoder_output.argmax(1).unsqueeze(1)
        
        return outputs, attentions
```

## 五、训练与推理

训练时，我们可以像普通Seq2Seq一样使用教师强制，并可视化注意力权重以检查模型的对齐情况。推理时，通常使用**Beam Search**提高生成质量，同时可以利用注意力权重解释模型行为。

**可视化注意力示例**：
```python
import matplotlib.pyplot as plt

def visualize_attention(src_sentence, tgt_sentence, attentions):
    # attentions: (tgt_len, src_len)
    plt.figure(figsize=(10,8))
    plt.imshow(attentions, cmap='Blues')
    plt.xticks(range(len(src_sentence)), src_sentence, rotation=90)
    plt.yticks(range(len(tgt_sentence)), tgt_sentence)
    plt.xlabel('Source')
    plt.ylabel('Target')
    plt.colorbar()
    plt.show()
```

## 六、注意力机制的优势

- **信息无损**：解码器可直接访问所有编码器输出，避免信息丢失。
- **可解释性**：注意力权重可视化能展示模型的对齐关系，帮助调试和理解。
- **长序列处理**：有效缓解RNN的长期依赖问题，提升翻译、摘要等任务的质量。

## 七、从Attention到Transformer

注意力机制的提出启发了后续的**自注意力（Self-Attention）**和**Transformer**架构。Transformer完全抛弃RNN，仅依赖注意力机制，实现了并行计算和全局感受野，成为当前NLP的主流模型。但理解Seq2Seq+Attention是学习Transformer的基石。

## 八、总结

Seq2Seq+Attention是序列生成任务的一个重要里程碑。通过注意力机制，模型能够在生成每个词时动态关注输入序列的相关部分，显著提升了性能。无论是经典的机器翻译，还是现代的预训练模型，其核心思想都可追溯到这里的“关注重点”能力。掌握这一概念，将为理解更复杂的模型打下坚实基础。