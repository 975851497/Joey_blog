---
title: Python---中级进阶
date: 2021-08-15
tags: Python 进阶 装饰器 OOP
---

# Python 中级进阶：函数装饰器与面向对象深入

<!-- more -->

```python
# 1. 装饰器基础
import time
from functools import wraps

def timer(func):
    """计算函数执行时间的装饰器"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} 耗时: {time.time()-start:.4f}s")
        return result
    return wrapper

@timer
def slow_function(n):
    time.sleep(n)
    return n

print(slow_function(1))

# 2. 带参数的装饰器
def repeat(times):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for _ in range(times):
                func(*args, **kwargs)
        return wrapper
    return decorator

@repeat(3)
def say_hello():
    print("Hello!")

say_hello()

# 3. 生成器与yield
def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b

for num in fibonacci(5):
    print(num)

# 4. 上下文管理器
class ManagedFile:
    def __init__(self, filename, mode):
        self.filename = filename
        self.mode = mode
    
    def __enter__(self):
        self.file = open(self.filename, self.mode)
        return self.file
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            self.file.close()

with ManagedFile('test.txt', 'w') as f:
    f.write('Hello, context manager!')

# 5. 面向对象：继承与多态
class Animal:
    def __init__(self, name):
        self.name = name
    
    def speak(self):
        raise NotImplementedError

class Dog(Animal):
    def speak(self):
        return f"{self.name} says 汪汪"

class Cat(Animal):
    def speak(self):
        return f"{self.name} says 喵喵"

animals = [Dog("小黑"), Cat("小白")]
for a in animals:
    print(a.speak())

# 6. 类方法与静态方法
class Date:
    def __init__(self, year, month, day):
        self.year = year
        self.month = month
        self.day = day
    
    @classmethod
    def from_string(cls, date_str):
        year, month, day = map(int, date_str.split('-'))
        return cls(year, month, day)
    
    @staticmethod
    def is_valid(date_str):
        try:
            year, month, day = map(int, date_str.split('-'))
            return 1 <= month <= 12 and 1 <= day <= 31
        except:
            return False

d = Date.from_string("2021-08-15")
print(d.year, d.month, d.day)
print(Date.is_valid("2021-08-15"))

# 7. 常用模块：json, re
import json
import re

data = {"name": "张三", "age": 25}
json_str = json.dumps(data, ensure_ascii=False)
print(json_str)

parsed = json.loads(json_str)
print(parsed['name'])

text = "我的邮箱是 test@example.com 和 admin@python.org"
emails = re.findall(r'\b[\w.-]+@[\w.-]+\.\w+\b', text)
print(emails)

# 8. 异常链与自定义异常
class MyCustomError(Exception):
    pass

def risky():
    raise ValueError("内部错误")

def wrapper():
    try:
        risky()
    except ValueError as e:
        raise MyCustomError("包装异常") from e

try:
    wrapper()
except MyCustomError as e:
    print(f"捕获自定义异常: {e}")
    print(f"原始异常: {e.__cause__}")
```
