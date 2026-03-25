---
title: 机器学习与深度学习
date: 2022-07-22
tags: 机器学习 深度学习 AI Python
---

# 机器学习与深度学习：核心概念与入门实践

<!-- more -->

## 一、什么是机器学习？

机器学习是一种让计算机从数据中自动学习规律和模式，并利用这些规律对新数据进行预测或决策的技术。简单来说，就是**用数据训练模型，再用模型做预测**。

### 核心要素
- **数据**：训练模型的原料
- **模型**：从数据中学习到的函数
- **目标**：让模型在未知数据上表现良好（泛化能力）

## 二、机器学习的主要类型

### 1. 监督学习
数据带有标签（答案），模型学习输入到输出的映射。
- **分类**：预测离散类别（如垃圾邮件识别）
- **回归**：预测连续值（如房价预测）

### 2. 无监督学习
数据无标签，模型发现数据内在结构。
- **聚类**：将相似样本分组（如客户分群）
- **降维**：压缩数据维度（如PCA）

### 3. 强化学习
智能体通过与环境交互获得奖励，学习最优策略（如AlphaGo）。

## 三、深度学习简介

深度学习是机器学习的一个子集，其核心是使用**多层神经网络**自动提取特征。它的优势在于：

- 自动特征工程，无需人工设计特征
- 适合处理高维数据（图像、文本、音频）
- 随着数据量和计算能力增加，性能持续提升

### 常用网络结构
- **CNN**：处理网格状数据（图像）
- **RNN/LSTM**：处理序列数据（文本、时间序列）
- **Transformer**：当前NLP和CV的主流架构

## 四、代码实践

### 示例1：用Scikit-Learn实现逻辑回归（分类）

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 生成模拟数据
X, y = make_classification(n_samples=500, n_features=2, n_redundant=0, n_clusters_per_class=1, random_state=42)

# 划分训练/测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练逻辑回归模型
model = LogisticRegression()
model.fit(X_train, y_train)

# 预测与评估
y_pred = model.predict(X_test)
print(f"准确率: {accuracy_score(y_test, y_pred):.4f}")

# 可视化决策边界
xx, yy = np.meshgrid(np.linspace(X[:,0].min()-1, X[:,0].max()+1, 100),
                     np.linspace(X[:,1].min()-1, X[:,1].max()+1, 100))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X_train[:,0], X_train[:,1], c=y_train, edgecolors='k', label='train')
plt.scatter(X_test[:,0], X_test[:,1], c=y_test, marker='x', label='test')
plt.legend()
plt.title("Logistic Regression Decision Boundary")
plt.show()
```

### 示例2：用Keras搭建简单的神经网络（深度学习）

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

# 生成非线性可分数据
X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 构建一个简单的MLP模型
model = keras.Sequential([
    layers.Dense(10, activation='relu', input_shape=(2,)),   # 隐藏层1
    layers.Dense(10, activation='relu'),                     # 隐藏层2
    layers.Dense(1, activation='sigmoid')                    # 输出层
])

# 编译模型
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# 训练模型
history = model.fit(X_train, y_train,
                    epochs=50,
                    batch_size=32,
                    validation_split=0.2,
                    verbose=0)

# 评估
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"测试集准确率: {test_acc:.4f}")

# 绘制训练曲线
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.title('Loss')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.title('Accuracy')
plt.legend()
plt.show()
```

## 五、机器学习 vs 深度学习

| 对比维度 | 机器学习 | 深度学习 |
|---------|---------|---------|
| 数据依赖 | 中等数据量即可 | 需要大规模数据 |
| 硬件要求 | CPU即可 | GPU/TPU加速 |
| 特征工程 | 人工设计特征 | 自动提取特征 |
| 可解释性 | 较高（如决策树） | 较低（黑盒） |
| 训练时间 | 较快 | 较慢 |
| 应用场景 | 结构化数据、小样本 | 图像、语音、文本 |

## 六、学习路径建议

1. **数学基础**：线性代数、概率论、微积分、最优化
2. **机器学习基础**：掌握经典算法（回归、决策树、SVM、聚类）
3. **深度学习**：从多层感知机开始，逐步学习CNN/RNN/Transformer
4. **框架实践**：Scikit-Learn → TensorFlow/PyTorch
5. **项目实战**：Kaggle比赛、开源项目

---

机器学习与深度学习是当前AI领域的热点，希望这篇文章能帮助你快速入门。动手实践是最好的学习方式，快去运行上面的代码吧！