---
title: Python---高级特性
date: 2021-11-10
tags: Python 高级 并发 异步 元类
---

# Python 高级特性：并发、异步与元编程

<!-- more -->

```python
# 1. 多线程
import threading
import time

def worker(name, delay):
    print(f"线程 {name} 开始")
    time.sleep(delay)
    print(f"线程 {name} 结束")

threads = []
for i in range(3):
    t = threading.Thread(target=worker, args=(f"Thread-{i}", i))
    threads.append(t)
    t.start()

for t in threads:
    t.join()

# 2. 线程安全与锁
counter = 0
lock = threading.Lock()

def increment():
    global counter
    for _ in range(100000):
        with lock:
            counter += 1

t1 = threading.Thread(target=increment)
t2 = threading.Thread(target=increment)
t1.start(); t2.start()
t1.join(); t2.join()
print(f"counter = {counter}")  # 200000

# 3. 多进程
from multiprocessing import Process, Pool
import os

def square(x):
    return x * x

with Pool(4) as pool:
    results = pool.map(square, range(10))
    print(results)

# 4. 异步IO (asyncio)
import asyncio

async def fetch_data(delay, name):
    print(f"获取 {name} 开始...")
    await asyncio.sleep(delay)
    print(f"获取 {name} 完成")
    return f"数据{name}"

async def main():
    tasks = [
        fetch_data(2, "A"),
        fetch_data(1, "B"),
        fetch_data(3, "C")
    ]
    results = await asyncio.gather(*tasks)
    print(results)

# asyncio.run(main())  # Python 3.7+

# 5. 自定义可等待对象
class AwaitableClass:
    def __await__(self):
        yield from asyncio.sleep(1).__await__()
        return "完成"

async def test():
    result = await AwaitableClass()
    print(result)

# asyncio.run(test())

# 6. 上下文管理器高级用法（异步上下文）
class AsyncResource:
    async def __aenter__(self):
        print("获取资源")
        await asyncio.sleep(0.5)
        return self
    
    async def __aexit__(self, exc_type, exc, tb):
        await asyncio.sleep(0.5)
        print("释放资源")
    
    async def work(self):
        print("工作中...")

async def use_resource():
    async with AsyncResource() as res:
        await res.work()

# asyncio.run(use_resource())

# 7. 元类 (Metaclass)
class Meta(type):
    def __new__(cls, name, bases, dct):
        dct['version'] = 1.0
        dct['created_by'] = 'Meta'
        return super().__new__(cls, name, bases, dct)

class MyClass(metaclass=Meta):
    pass

print(MyClass.version)      # 1.0
print(MyClass.created_by)   # Meta

# 8. 描述符 (Descriptor)
class PositiveNumber:
    def __init__(self, name):
        self.name = name
    
    def __get__(self, obj, objtype=None):
        return obj.__dict__.get(self.name, 0)
    
    def __set__(self, obj, value):
        if value <= 0:
            raise ValueError("必须为正数")
        obj.__dict__[self.name] = value

class Order:
    price = PositiveNumber('price')
    quantity = PositiveNumber('quantity')
    
    def __init__(self, price, quantity):
        self.price = price
        self.quantity = quantity

order = Order(100, 5)
print(order.price, order.quantity)
# order.price = -10  # 抛出 ValueError

# 9. 性能优化：使用 __slots__
class Point:
    __slots__ = ('x', 'y')
    def __init__(self, x, y):
        self.x = x
        self.y = y

p = Point(1, 2)
print(p.x, p.y)
# p.z = 3  # AttributeError

# 10. 类型注解与数据类 (Python 3.7+)
from dataclasses import dataclass
from typing import List

@dataclass
class Person:
    name: str
    age: int
    hobbies: List[str]

p = Person("张三", 30, ["读书", "编程"])
print(p)

# 11. 单元测试示例
import unittest

def add(a, b):
    return a + b

class TestMath(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)
        self.assertEqual(add(-1, 1), 0)

# if __name__ == '__main__':
#     unittest.main()
```