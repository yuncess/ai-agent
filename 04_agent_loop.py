"""
第4课：Agent 循环 —— 从"一次调用"到"自主完成任务"
学习目标：理解 Agent 的核心运行机制 —— Think → Act → Observe 循环

上一课的 Function Calling 只能调用一轮工具。
但真正的 Agent 需要：调用工具 → 看结果 → 决定下一步 → 再调工具 → ... 直到任务完成。
这就是 Agent Loop。

           ┌──────────────────────────────┐
           │                              │
           ▼                              │
    ┌─────────────┐    需要工具    ┌──────┴──────┐
    │  Think      │──────────────→│  Act        │
    │  模型思考   │               │  执行工具    │
    └─────┬───────┘               └──────┬──────┘
          │                              │
          │ 不需要工具                    │ 返回结果
          │ (任务完成)                    │
          ▼                              ▼
    ┌─────────────┐               ┌─────────────┐
    │  输出结果    │               │  Observe    │
    │  返回给用户  │               │  模型看结果  │
    └─────────────┘               └──────┬──────┘
                                         │
                                         │ 回到Think
                                         └──→ (循环)
"""

import json
import os
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)

MODEL = "deepseek-chat"
MAX_ITERATIONS = 10  # 防止无限循环


# ============================================================
# 工具集：给 Agent 更多能力
# ============================================================
def get_weather(city: str) -> str:
    """获取天气"""
    data = {
        "北京": "晴，22°C，湿度45%",
        "上海": "多云，26°C，湿度72%",
        "深圳": "雷阵雨，30°C，湿度85%",
    }
    return data.get(city, f"{city}：晴，25°C，湿度50%")


def calculate(expression: str) -> str:
    """计算数学表达式"""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"计算错误: {e}"


def get_current_time() -> str:
    """获取当前时间"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def search_knowledge(query: str) -> str:
    """模拟知识库搜索（实际项目中会接入向量数据库或搜索引擎）"""
    knowledge = {
        "Python": "Python是一种高级编程语言，由Guido van Rossum于1991年创建。适用于Web开发、数据科学、AI等领域。",
        "Agent": "AI Agent是能感知环境、自主决策并执行动作的智能系统。核心组件包括：LLM大脑、工具调用、记忆和规划能力。",
        "RAG": "RAG(检索增强生成)是将外部知识检索与LLM生成结合的技术，让模型能访问训练数据之外的最新信息。",
    }
    for key, value in knowledge.items():
        if key.lower() in query.lower():
            return value
    return f"未找到关于'{query}'的相关知识。"


# 工具定义（JSON Schema）
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期和时间",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "搜索知识库获取信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"},
                },
                "required": ["query"],
            },
        },
    },
]

tool_functions = {
    "get_weather": get_weather,
    "calculate": calculate,
    "get_current_time": get_current_time,
    "search_knowledge": search_knowledge,
}


# ============================================================
# Agent Loop 核心实现
# ============================================================
def agent_run(user_message: str):
    """
    Agent 核心循环：不断 Think → Act → Observe，直到任务完成
    """
    print(f"\n{'='*60}")
    print(f"用户: {user_message}")
    print(f"{'='*60}")

    messages = [
        {
            "role": "system",
            "content": (
                "你是一个智能助手Agent。你可以使用工具来完成任务。\n"
                "如果一个任务需要多个步骤，请逐步完成，每次调用合适的工具。\n"
                "完成所有步骤后，给出完整的总结回答。"
            ),
        },
        {"role": "user", "content": user_message},
    ]

    for i in range(MAX_ITERATIONS):
        print(f"\n--- 第 {i+1} 轮 Think ---")

        # Think：模型思考下一步
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
        )
        msg = response.choices[0].message

        # 如果模型没有调用工具 → 任务完成
        if not msg.tool_calls:
            print(f"[完成] 模型给出最终回答")
            print(f"\n助手: {msg.content}")
            return msg.content

        # Act：执行模型要求的工具
        messages.append(msg)

        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)

            print(f"  [Act] 调用 {func_name}({func_args})")

            # 执行工具
            result = tool_functions[func_name](**func_args)

            print(f"  [Observe] 结果: {result}")

            # 把结果喂回给模型
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result),
            })

    print("[警告] 达到最大循环次数，强制停止")
    return "抱歉，任务处理超时。"


# ============================================================
# 运行示例
# ============================================================
if __name__ == "__main__":
    # 场景1：简单任务（一步完成）
    agent_run("现在几点了？")

    # 场景2：需要多个工具配合
    agent_run("我想知道北京和上海的天气，然后帮我算一下两个城市温度的平均值")

    # 场景3：搜索 + 推理
    agent_run("帮我查一下什么是RAG，然后用一句大白话解释给小学生听")
