"""
第2课：Prompt 工程 + 多轮对话
学习目标：掌握 Prompt 技巧，理解多轮对话的 messages 机制
"""

import json
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)


def chat(messages: list, **kwargs) -> str:
    """通用调用封装"""
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        **kwargs,
    )
    return response.choices[0].message.content


# ============================================================
# 技巧1：Few-shot —— 给几个例子，让模型学会你想要的格式
# ============================================================
def few_shot_example():
    """通过示例教模型输出特定格式"""
    messages = [
        {"role": "system", "content": "你是一个情感分析助手，按示例格式输出。"},
        # 给模型看几个例子
        {"role": "user", "content": "这个餐厅太好吃了，下次还来！"},
        {"role": "assistant", "content": "正面"},
        {"role": "user", "content": "等了一个小时才上菜，体验很差。"},
        {"role": "assistant", "content": "负面"},
        {"role": "user", "content": "味道一般般，不好不坏。"},
        {"role": "assistant", "content": "中性"},
        # 真正要分析的内容
        {"role": "user", "content": "包装破了但是东西还不错"},
    ]
    return chat(messages)


# ============================================================
# 技巧2：结构化输出 —— 让模型返回 JSON
# ============================================================
def structured_output():
    """让模型以 JSON 格式返回结构化数据"""
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个信息提取助手。从用户输入中提取结构化信息，"
                "以 JSON 格式返回，包含以下字段：name, age, city。"
                "如果信息缺失，对应字段填 null。只返回 JSON，不要其他文字。"
            ),
        },
        {
            "role": "user",
            "content": "我叫张三，今年25岁，在北京工作。",
        },
    ]
    result = chat(messages, temperature=0)
    # 解析 JSON 验证格式
    try:
        parsed = json.loads(result)
        return parsed
    except json.JSONDecodeError:
        return {"raw": result, "error": "JSON解析失败"}


# ============================================================
# 技巧3：Chain of Thought —— 让模型分步思考
# ============================================================
def chain_of_thought():
    """引导模型一步步推理，而不是直接给答案"""
    messages = [
        {
            "role": "system",
            "content": "解决问题时，请先分步思考，最后给出答案。格式：\n思考过程：...\n答案：...",
        },
        {
            "role": "user",
            "content": "一个水池，打开进水管3小时可以装满，打开排水管5小时可以排空。如果同时打开，多久能装满？",
        },
    ]
    return chat(messages, temperature=0)


# ============================================================
# 技巧4：多轮对话 —— 模型如何"记住"上下文
# ============================================================
def multi_turn_conversation():
    """
    核心概念：LLM 本身没有记忆！
    每次调用都要把完整的对话历史传过去，模型才能"记住"之前说了什么。
    这就是 Agent 中"记忆"模块的基础原理。
    """
    messages = [
        {"role": "system", "content": "你是一个友好的助手，用中文回答。"},
    ]

    # 模拟3轮对话
    user_inputs = [
        "我叫小明",
        "我喜欢Python和打篮球",
        "你还记得我叫什么吗？我有什么爱好？",  # 测试模型是否"记住"了
    ]

    for user_input in user_inputs:
        print(f"用户: {user_input}")

        # 把用户消息加入历史
        messages.append({"role": "user", "content": user_input})

        # 调用API，传入完整历史
        reply = chat(messages)

        # 把模型回复也加入历史（这样下一轮模型就能看到）
        messages.append({"role": "assistant", "content": reply})

        print(f"助手: {reply}\n")

    # 打印完整的 messages 让你看到实际发送的内容
    print("--- 最终发送给API的完整 messages ---")
    for msg in messages:
        print(f"  [{msg['role']}] {msg['content'][:60]}...")


# ============================================================
# 运行示例
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("技巧1：Few-shot 情感分析")
    print("=" * 50)
    print(f"结果: {few_shot_example()}")

    print("\n" + "=" * 50)
    print("技巧2：结构化 JSON 输出")
    print("=" * 50)
    print(f"结果: {structured_output()}")

    print("\n" + "=" * 50)
    print("技巧3：Chain of Thought 推理")
    print("=" * 50)
    print(chain_of_thought())

    print("\n" + "=" * 50)
    print("技巧4：多轮对话（记忆的本质）")
    print("=" * 50)
    multi_turn_conversation()
