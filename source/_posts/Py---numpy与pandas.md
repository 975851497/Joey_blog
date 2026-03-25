---
title: Python---NumPy与Pandas快速入门
date: 2022-02-20
tags: Python 数据分析 NumPy Pandas
---

# 数据分析必备：NumPy 与 Pandas 基础操作

<!-- more -->

```python
import numpy as np
import pandas as pd

# ================== NumPy 基础 ==================
# 1. 创建数组
arr1 = np.array([1, 2, 3, 4, 5])
arr2 = np.zeros((3, 3))
arr3 = np.ones((2, 4))
arr4 = np.arange(0, 10, 2)      # [0 2 4 6 8]
arr5 = np.linspace(0, 1, 5)     # [0.   0.25 0.5  0.75 1.  ]
arr6 = np.random.randn(3, 3)    # 正态分布随机数

print("NumPy 数组:", arr1)
print("形状:", arr1.shape, "维度:", arr1.ndim, "类型:", arr1.dtype)

# 2. 索引与切片
arr = np.arange(10)
print(arr[2:5])          # [2 3 4]
print(arr[::-1])         # 反转

matrix = np.arange(12).reshape(3, 4)
print(matrix[1, 2])       # 6
print(matrix[:2, 1:3])   # 前两行，第2-3列

# 3. 数组运算
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print(a + b)          # [5 7 9]
print(a * b)          # [4 10 18]
print(a ** 2)         # [1 4 9]
print(np.dot(a, b))   # 点积 32

# 4. 通用函数
arr = np.array([1, 2, 3, 4])
print(np.sqrt(arr))          # 平方根
print(np.exp(arr))           # 指数
print(np.sin(arr))           # 正弦
print(np.where(arr > 2, 1, 0))  # [0 0 1 1]

# 5. 聚合操作
print(arr.sum())       # 10
print(arr.mean())      # 2.5
print(arr.max())       # 4
print(arr.argmax())    # 3 (索引)

# ================== Pandas 基础 ==================
# 1. Series
s = pd.Series([1, 3, 5, np.nan, 6, 8])
print(s)

s2 = pd.Series([10, 20, 30], index=['a', 'b', 'c'])
print(s2['b'])   # 20

# 2. DataFrame 创建
df = pd.DataFrame({
    '姓名': ['张三', '李四', '王五'],
    '年龄': [25, 30, 28],
    '城市': ['北京', '上海', '广州']
})
print(df)

# 从 NumPy 数组创建
dates = pd.date_range('20220101', periods=6)
df2 = pd.DataFrame(np.random.randn(6, 4), index=dates, columns=list('ABCD'))
print(df2)

# 3. 查看数据
print(df.head(2))           # 前两行
print(df.info())            # 基本信息
print(df.describe())        # 统计描述
print(df['年龄'].mean())     # 列均值

# 4. 数据选择
print(df['姓名'])            # 单列 -> Series
print(df[['姓名', '城市']])   # 多列 -> DataFrame
print(df.iloc[1])           # 按位置取行
print(df.loc[1])            # 按索引取行（这里索引是0,1,2）
print(df[df['年龄'] > 26])   # 条件筛选

# 5. 处理缺失值
df3 = pd.DataFrame({
    'A': [1, 2, np.nan, 4],
    'B': [5, np.nan, 7, 8],
    'C': ['a', 'b', 'c', 'd']
})
print(df3.isnull())         # 检查缺失
print(df3.dropna())         # 删除包含缺失的行
print(df3.fillna(0))        # 填充为0
print(df3.fillna({'A': df3['A'].mean(), 'B': 0}))  # 不同列不同填充

# 6. 分组与聚合
sales = pd.DataFrame({
    '产品': ['A', 'B', 'A', 'B', 'A', 'C'],
    '销售额': [100, 200, 150, 250, 120, 300],
    '地区': ['北', '南', '北', '南', '北', '东']
})

grouped = sales.groupby('产品')['销售额'].sum()
print(grouped)

# 多级分组
print(sales.groupby(['产品', '地区'])['销售额'].sum())

# 7. 合并与连接
df1 = pd.DataFrame({'key': ['K0', 'K1', 'K2'], 'A': [1, 2, 3]})
df2 = pd.DataFrame({'key': ['K0', 'K1', 'K3'], 'B': [4, 5, 6]})
merged = pd.merge(df1, df2, on='key', how='inner')  # 内连接
print(merged)

# 8. 读写文件
# df.to_csv('data.csv', index=False)
# df = pd.read_csv('data.csv')

# df.to_excel('data.xlsx', index=False)
# df = pd.read_excel('data.xlsx')

# 9. 数据透视表
pivot = sales.pivot_table(
    values='销售额',
    index='产品',
    columns='地区',
    aggfunc=np.sum,
    fill_value=0
)
print(pivot)

# 10. 时间序列
rng = pd.date_range('2022-01-01', periods=10, freq='D')
ts = pd.Series(np.random.randn(10), index=rng)
print(ts)

# 重采样
print(ts.resample('3D').mean())

# ================== 综合示例 ==================
# 读取电商订单数据（示例）
orders = pd.DataFrame({
    '订单号': [1001, 1002, 1003, 1004, 1005],
    '客户': ['A', 'B', 'A', 'C', 'B'],
    '金额': [250, 120, 330, 95, 210],
    '日期': pd.date_range('2022-02-01', periods=5)
})

# 计算每个客户的总消费金额和订单数
customer_stats = orders.groupby('客户').agg({
    '金额': ['sum', 'count'],
    '订单号': 'nunique'
}).round(2)
customer_stats.columns = ['总消费', '订单数', '唯一订单数']
print(customer_stats)

# 找出消费最高的客户
top_customer = customer_stats['总消费'].idxmax()
print(f"消费最高客户: {top_customer}")
```