---
title: Python---基础语法
date: 2021-06-20
tags: Python 基础 编程
---

# Python 基础语法快速入门

<!-- more -->

```python
# 1. 变量和数据类型
name = "张三"      # 字符串
age = 25          # 整数
height = 1.75     # 浮点数  
is_student = True # 布尔值

print(f"姓名：{name}，年龄：{age}")

# 2. 列表
fruits = ["苹果", "香蕉", "橙子"]
fruits.append("葡萄")
print(fruits[0])  # 苹果
print(fruits[-1]) # 葡萄

# 3. 字典
person = {
    "name": "李四",
    "age": 30,
    "city": "北京"
}
print(person["name"])

# 4. 条件判断
score = 85
if score >= 90:
    grade = "A"
elif score >= 80:
    grade = "B"
else:
    grade = "C"
print(f"成绩等级：{grade}")

# 5. 循环
# for循环
for i in range(5):
    print(i)

# while循环
count = 0
while count < 3:
    print(count)
    count += 1

# 6. 函数
def greet(name):
    """简单问候函数"""
    return f"你好，{name}！"

print(greet("Python"))

# 7. 文件操作
# 写入
with open("test.txt", "w", encoding="utf-8") as f:
    f.write("Hello Python")

# 读取
with open("test.txt", "r", encoding="utf-8") as f:
    content = f.read()
    print(content)

# 8. 异常处理
try:
    num = int(input("输入数字："))
    print(10 / num)
except ZeroDivisionError:
    print("除数不能为0")
except ValueError:
    print("请输入数字")

# 9. 列表推导式
squares = [x**2 for x in range(1, 6)]  # [1, 4, 9, 16, 25]
print(squares)

# 10. 类
class Student:
    def __init__(self, name, age):
        self.name = name
        self.age = age
    
    def intro(self):
        return f"{self.name}，{self.age}岁"

stu = Student("小明", 18)
print(stu.intro())
```