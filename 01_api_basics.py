"""
第1课：LLM API 基础调用
学习目标：理解 OpenAI API 的基本用法，能发送请求并获取响应
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),  # 支持代理，没配就用官方默认
)


# ============================================================
# 示例1：最简单的调用 —— 问一个问题，拿到回答
# ============================================================
def simple_chat(question: str) -> str:
    """最基础的 API 调用"""
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content


# ============================================================
# 示例2：使用 System Prompt 控制模型行为
# ============================================================
def chat_with_system_prompt(system_prompt: str, user_message: str) -> str:
    """通过 system prompt 给模型设定角色和规则"""
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


# ============================================================
# 示例3：控制输出参数
# ============================================================
def chat_with_params(question: str) -> str:
    """
    演示关键参数的作用：
    - temperature: 控制随机性，0=确定性输出，1=更有创意
    - max_tokens: 限制输出长度
    """
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": question}],
        temperature=0,      # 确定性输出，每次结果一致
        max_tokens=200,      # 最多200个token
    )
    return response.choices[0].message.content


# ============================================================
# 示例4：流式输出（打字机效果）
# ============================================================
def stream_chat(question: str):
    """流式输出，适合实时展示给用户"""
    stream = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": question}],
        stream=True,
    )
    for chunk in stream:
        content = chunk.choices[0].delta.content
        if content:
            print(content, end="", flush=True)
    print()  # 换行


# ============================================================
# 运行示例
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("示例1：简单问答")
    print("=" * 50)
    answer = simple_chat("用一句话解释什么是 AI Agent")
    print(answer)

    print("\n" + "=" * 50)
    print("示例2：System Prompt 控制行为")
    print("=" * 50)
    answer = chat_with_system_prompt(
        system_prompt="你是一个Python专家，回答简洁，用中文，每个回答不超过3句话。",
        user_message="装饰器是什么？",
    )
    print(answer)

    print("\n" + "=" * 50)
    print("示例3：参数控制（temperature=0）")
    print("=" * 50)
    answer = chat_with_params("1+1等于几？只回答数字")
    print(answer)

    print("\n" + "=" * 50)
    print("示例4：流式输出")
    print("=" * 50)
    stream_chat("用3句话介绍 Python 的优点")
