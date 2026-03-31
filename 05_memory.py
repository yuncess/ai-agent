"""
第5课：记忆系统
学习目标：理解 Agent 记忆的本质，实现短期记忆和长期记忆

核心问题：LLM 没有记忆，每次调用都是全新的。
那 Agent 怎么"记住"东西？

答案：你来帮它记！把历史存起来，每次调用时塞进 messages。

记忆分两种：
┌─────────────────────────────────────────────────┐
│  短期记忆（对话历史）                              │
│  就是 messages 数组，随着对话增长                   │
│  问题：太长了 token 会爆，需要策略管理              │
├─────────────────────────────────────────────────┤
│  长期记忆（持久化存储）                            │
│  把重要信息存到文件/数据库，跨会话保留              │
│  下次启动时加载回来                                │
└─────────────────────────────────────────────────┘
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


# ============================================================
# 短期记忆：滑动窗口策略
# ============================================================
class ShortTermMemory:
    """
    短期记忆：只保留最近 N 轮对话。
    为什么？因为 LLM 有 token 上限，不可能把所有历史都塞进去。

    策略：保留 system prompt + 最近 max_turns 轮对话
    """

    def __init__(self, system_prompt: str, max_turns: int = 5):
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.history: list[dict] = []  # 存储 user/assistant 消息对

    def add_user_message(self, content: str):
        self.history.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str):
        self.history.append({"role": "assistant", "content": content})

    def get_messages(self) -> list[dict]:
        """构建发送给 API 的 messages，只保留最近 N 轮"""
        # system prompt 永远在最前面
        messages = [{"role": "system", "content": self.system_prompt}]

        # 保留最近 max_turns 轮（1轮 = 1条user + 1条assistant = 2条消息）
        recent = self.history[-(self.max_turns * 2):]
        messages.extend(recent)

        return messages

    def __len__(self):
        return len(self.history)


def demo_short_term_memory():
    """演示短期记忆：窗口大小为2轮，早期记忆会被丢弃"""
    print("=" * 60)
    print("短期记忆演示（max_turns=2，只记住最近2轮）")
    print("=" * 60)

    memory = ShortTermMemory(
        system_prompt="你是一个助手，回答简洁。",
        max_turns=2,  # 只保留最近2轮
    )

    conversations = [
        "我叫小明",
        "我今年25岁",
        "我住在北京",
        "你还记得我叫什么吗？我多大了？住在哪里？",
    ]

    for user_input in conversations:
        memory.add_user_message(user_input)

        messages = memory.get_messages()
        print(f"\n[发送给API的消息数: {len(messages)}]")

        response = client.chat.completions.create(
            model=MODEL, messages=messages
        )
        reply = response.choices[0].message.content

        memory.add_assistant_message(reply)

        print(f"用户: {user_input}")
        print(f"助手: {reply}")

    # 揭秘：第4轮时，"我叫小明" 已经被滑动窗口丢弃了
    print("\n💡 注意：模型可能不记得名字了，因为第1轮已经滑出窗口！")


# ============================================================
# 长期记忆：持久化存储
# ============================================================
MEMORY_FILE = "long_term_memory.json"


class LongTermMemory:
    """
    长期记忆：把重要信息存到文件，跨会话保留。
    实际项目中可以用数据库（Redis、SQLite等）。
    """

    def __init__(self, file_path: str = MEMORY_FILE):
        self.file_path = file_path
        self.memories: list[dict] = []
        self._load()

    def _load(self):
        """启动时从文件加载"""
        if os.path.exists(self.file_path):
            with open(self.file_path, "r", encoding="utf-8") as f:
                self.memories = json.load(f)

    def _save(self):
        """保存到文件"""
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(self.memories, f, ensure_ascii=False, indent=2)

    def add(self, content: str, category: str = "general"):
        """添加一条记忆"""
        self.memories.append({
            "content": content,
            "category": category,
            "timestamp": datetime.now().isoformat(),
        })
        self._save()

    def search(self, keyword: str) -> list[str]:
        """简单的关键词搜索（后面 RAG 课会升级为向量搜索）"""
        results = []
        for m in self.memories:
            if keyword.lower() in m["content"].lower():
                results.append(m["content"])
        return results

    def get_all(self) -> list[str]:
        return [m["content"] for m in self.memories]

    def clear(self):
        self.memories = []
        self._save()


# ============================================================
# 结合记忆的 Agent
# ============================================================
class MemoryAgent:
    """
    带记忆的 Agent：
    - 短期记忆：当前对话上下文
    - 长期记忆：跨会话的用户信息
    - 模型可以通过工具主动存取长期记忆
    """

    def __init__(self):
        self.long_memory = LongTermMemory()
        self.short_memory = ShortTermMemory(
            system_prompt=self._build_system_prompt(),
            max_turns=10,
        )
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "save_memory",
                    "description": "保存重要信息到长期记忆（如用户偏好、个人信息等）",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "description": "要记住的内容"},
                            "category": {"type": "string", "description": "分类：personal/preference/fact"},
                        },
                        "required": ["content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_memory",
                    "description": "从长期记忆中搜索相关信息",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "keyword": {"type": "string", "description": "搜索关键词"},
                        },
                        "required": ["keyword"],
                    },
                },
            },
        ]

    def _build_system_prompt(self) -> str:
        """把长期记忆注入 system prompt"""
        base = (
            "你是一个有记忆能力的智能助手。\n"
            "- 当用户告诉你重要信息时（名字、偏好、习惯等），用 save_memory 工具保存。\n"
            "- 当需要回忆之前的信息时，用 search_memory 工具搜索。\n"
            "回答简洁友好。\n"
        )
        # 把已有的长期记忆也注入进去
        memories = self.long_memory.get_all()
        if memories:
            base += "\n你已知的关于用户的信息：\n"
            for m in memories:
                base += f"- {m}\n"
        return base

    def chat(self, user_input: str) -> str:
        self.short_memory.add_user_message(user_input)
        messages = self.short_memory.get_messages()

        # Agent Loop
        for _ in range(5):
            response = client.chat.completions.create(
                model=MODEL, messages=messages, tools=self.tools,
            )
            msg = response.choices[0].message

            if not msg.tool_calls:
                reply = msg.content
                self.short_memory.add_assistant_message(reply)
                return reply

            messages.append(msg)
            for tool_call in msg.tool_calls:
                name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)

                if name == "save_memory":
                    self.long_memory.add(args["content"], args.get("category", "general"))
                    result = f"已记住: {args['content']}"
                elif name == "search_memory":
                    found = self.long_memory.search(args["keyword"])
                    result = json.dumps(found, ensure_ascii=False) if found else "没有找到相关记忆"
                else:
                    result = "未知工具"

                print(f"  [记忆操作] {name}({args}) → {result}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

        return "处理超时"


def demo_memory_agent():
    """演示带记忆的 Agent"""
    print("\n" + "=" * 60)
    print("记忆 Agent 演示")
    print("=" * 60)

    agent = MemoryAgent()
    # agent.long_memory.clear()  # 注释掉，这样长期记忆可以跨次运行保留

    conversations = [
        "你好！我叫张三，我是一个Python程序员",
        "我最喜欢吃火锅，不喜欢吃甜食",
        "我有哪些偏好？",
        "给我推荐一个今晚的晚餐",
    ]

    for user_input in conversations:
        print(f"\n用户: {user_input}")
        reply = agent.chat(user_input)
        print(f"助手: {reply}")

    # 展示长期记忆中存了什么
    print(f"\n--- 长期记忆中保存的内容 ---")
    for m in agent.long_memory.memories:
        print(f"  [{m.get('category', 'general')}] {m['content']}")


# ============================================================
# 运行
# ============================================================
if __name__ == "__main__":
    demo_short_term_memory()
    demo_memory_agent()
