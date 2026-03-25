---
title: LangChain 入门与实践指南
date: 2024-01-15 10:00:00
updated: 2024-01-15 10:00:00
tags:
  - LangChain
  - LLM
  - Python
  - AI开发
categories:
  - 技术笔记
description: 本文系统介绍LangChain的核心概念、主要模块，并通过完整的RAG应用案例，帮助开发者快速上手这个强大的LLM应用开发框架。
---

{% note info modern %}
**阅读本文你将了解：** LangChain的核心概念、环境搭建、RAG应用构建、Agent智能体使用及最佳实践。
{% endnote %}

## 一、LangChain 是什么？

LangChain 是一个用于构建基于大型语言模型（LLM）应用的开发框架，通过**链式组合**多个处理步骤，形成完整的AI工作流。

### 核心模块

| 模块 | 功能说明 |
|------|----------|
| **Models** | 统一封装多种LLM调用接口 |
| **Prompts** | 提示词模板管理 |
| **Chains** | 组件组合成执行链路 |
| **Agents** | LLM自主调用外部工具 |
| **Memory** | 状态记忆管理 |
| **Indexes** | 文档加载、分割、向量化与检索 |

## 二、环境搭建

### 安装依赖
```bash
pip install langchain langchain-openai python-dotenv faiss-cpu tiktoken
```

### 配置环境变量
创建 `.env` 文件：
```env
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

## 三、第一个 LangChain 应用

创建 `basic_chain.py`：
```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser

load_dotenv()

# 初始化模型
model = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

# 定义提示词模板
prompt = ChatPromptTemplate.from_template(
    "你是一个专业的{role}，请解释：{question}"
)

# 构建链
chain = prompt | model | StrOutputParser()

# 执行
result = chain.invoke({
    "role": "Python专家",
    "question": "什么是装饰器？"
})
print("回答：", result)
```

### 带记忆的对话链
```python
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

memory = ConversationBufferMemory()
conversation = ConversationChain(llm=model, memory=memory)

print(conversation.predict(input="我叫张三"))
print(conversation.predict(input="我叫什么名字？"))
```

## 四、RAG 应用实战

创建 `rag_demo.py`：
```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

load_dotenv()

# 1. 加载和切分文档
loader = TextLoader("policy.txt", encoding='utf-8')
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(documents)

# 2. 创建向量存储
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(chunks, embeddings)

# 3. 创建检索QA链
qa_chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model="gpt-3.5-turbo", temperature=0),
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True
)

# 4. 提问
result = qa_chain.invoke({"query": "年假有多少天？"})
print("答案：", result["result"])
```

准备测试文档 `policy.txt`：
```text
公司考勤制度

工作时间：周一至周五 9:00-18:00

请假制度：
- 事假：提前1天申请，扣除当日工资
- 病假：提供证明，享受80%工资
- 年假：入职满1年享5天，满3年享10天

加班规定：工作日1.5倍，周末2倍，法定节假日3倍
```

## 五、Agent 智能体

创建 `agent_demo.py`：
```python
from langchain_openai import ChatOpenAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import tool
from langchain import hub

# 定义工具
@tool
def calculate(expression: str) -> str:
    """计算数学表达式"""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"错误：{e}"

@tool
def get_weather(city: str) -> str:
    """获取天气（模拟）"""
    weather = {"北京": "晴天 22°C", "上海": "多云 24°C"}
    return weather.get(city, f"{city}：晴转多云")

# 创建Agent
tools = [calculate, get_weather]
prompt = hub.pull("hwchase17/react")
agent = create_react_agent(ChatOpenAI(model="gpt-3.5-turbo"), tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# 运行
result = agent_executor.invoke({"input": "北京天气怎么样？然后帮我算 25*4"})
print(result["output"])
```

## 六、最佳实践

1. **使用提示词模板**：将提示词与代码分离
2. **合理设置temperature**：0适合确定性任务，0.7-1适合创意任务
3. **控制token成本**：使用合适的chunk_size和检索数量
4. **错误处理**：添加异常捕获机制
5. **版本锁定**：在requirements.txt中锁定版本

## 总结

LangChain提供了模块化的方式来构建LLM应用。本文介绍了基础调用、RAG检索增强生成和Agent智能体的使用方法，掌握这些内容即可开始构建自己的AI应用。

**参考资料**：
- [LangChain官方文档](https://python.langchain.com/docs/)
- [LangChain中文社区](https://langchain.com.cn/)