"""
第3课：Function Calling 基础
学习目标：理解模型如何"决定"调用工具，以及调用的完整流程

核心概念：
  普通聊天：用户提问 → 模型回答
  Function Calling：用户提问 → 模型说"我需要调用XX工具" → 你执行工具 → 把结果给模型 → 模型回答

  模型并不会真的执行代码！它只是告诉你："我想调用这个函数，参数是这些"。
  你负责真正执行，然后把结果喂回去。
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

MODEL = "deepseek-chat"


# ============================================================
# 第一步：定义你的工具（真正的 Python 函数）
# ============================================================
def get_weather(city: str) -> dict:
    """模拟获取天气信息（实际项目中会调用真实天气API）"""
    fake_data = {
        "北京": {"temp": 22, "condition": "晴", "humidity": 45},
        "上海": {"temp": 26, "condition": "多云", "humidity": 72},
        "深圳": {"temp": 30, "condition": "雷阵雨", "humidity": 85},
    }
    if city in fake_data:
        return {"city": city, **fake_data[city]}
    return {"city": city, "temp": 25, "condition": "晴", "humidity": 50}


def calculate(expression: str) -> dict:
    """计算数学表达式"""
    try:
        result = eval(expression)  # 仅用于演示，生产环境别用eval
        return {"expression": expression, "result": result}
    except Exception as e:
        return {"expression": expression, "error": str(e)}


# ============================================================
# 第二步：用 JSON Schema 描述工具（告诉模型有哪些工具可用）
# ============================================================
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气信息，包括温度、天气状况和湿度",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，例如：北京、上海",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式，支持加减乘除、幂运算等",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，例如：2**10 或 (3+4)*5",
                    },
                },
                "required": ["expression"],
            },
        },
    },
]

# 工具名称 → 实际函数的映射
tool_functions = {
    "get_weather": get_weather,
    "calculate": calculate,
}


# ============================================================
# 第三步：完整的 Function Calling 流程
# ============================================================
def run_with_tools(user_message: str):
    """
    完整流程演示：
    1. 用户提问
    2. 模型决定是否需要调用工具
    3. 如果需要 → 执行工具 → 把结果给模型
    4. 模型生成最终回答
    """
    print(f"\n用户: {user_message}")

    messages = [
        {"role": "system", "content": "你是一个有用的助手，可以查询天气和做数学计算。"},
        {"role": "user", "content": user_message},
    ]

    # 第一次调用：模型决定是否需要工具
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
    )
    msg = response.choices[0].message

    # 情况A：模型不需要工具，直接回答
    if not msg.tool_calls:
        print(f"助手（直接回答）: {msg.content}")
        return

    # 情况B：模型要求调用工具
    print(f"助手（思考）: 我需要调用工具...")

    # 把模型的回复（包含tool_calls）加入消息历史
    messages.append(msg)

    # 执行模型要求的每一个工具调用
    for tool_call in msg.tool_calls:
        func_name = tool_call.function.name
        func_args = json.loads(tool_call.function.arguments)

        print(f"  → 调用工具: {func_name}({func_args})")

        # 真正执行函数
        result = tool_functions[func_name](**func_args)
        print(f"  ← 工具结果: {result}")

        # 把工具执行结果加入消息历史
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(result, ensure_ascii=False),
        })

    # 第二次调用：模型根据工具结果生成最终回答
    final_response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
    )
    print(f"助手（最终回答）: {final_response.choices[0].message.content}")


# ============================================================
# 运行示例
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("场景1：需要调用天气工具")
    print("=" * 60)
    run_with_tools("北京今天天气怎么样？")

    print("\n" + "=" * 60)
    print("场景2：需要调用计算工具")
    print("=" * 60)
    run_with_tools("2的10次方是多少？")

    print("\n" + "=" * 60)
    print("场景3：不需要工具，直接回答")
    print("=" * 60)
    run_with_tools("你好，你是谁？")
