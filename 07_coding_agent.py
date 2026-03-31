"""
第7课：综合项目 —— 编程助手 Agent

整合所有前面学到的能力：
  - LLM API + Prompt 工程（第1-2课）
  - Function Calling + Agent Loop（第3-4课）
  - 短期记忆 + 长期记忆（第5课）
  - RAG 知识库检索（第6课）

这个 Agent 能做什么：
  1. 读写文件 —— 查看和修改你的代码
  2. 执行 Python 代码 —— 帮你跑代码看结果
  3. 搜索知识库 —— 查 Python 文档和最佳实践
  4. 记住你的偏好 —— 你喜欢的编码风格、常用的库
  5. 多轮对话 —— 记住上下文，持续帮你解决问题

架构图：
  ┌──────────────────────────────────────────────────┐
  │                  CodingAgent                     │
  │                                                  │
  │  ┌──────────┐  ┌──────────┐  ┌───────────────┐  │
  │  │ 工具系统  │  │ 记忆系统  │  │ RAG 知识库    │  │
  │  │          │  │          │  │               │  │
  │  │ read_file│  │ 短期记忆  │  │ Python 文档   │  │
  │  │ write_file│ │ (对话历史)│  │ 错误解决方案   │  │
  │  │ list_dir │  │          │  │ 最佳实践      │  │
  │  │ run_code │  │ 长期记忆  │  │               │  │
  │  │ search   │  │ (用户偏好)│  │               │  │
  │  └──────────┘  └──────────┘  └───────────────┘  │
  │                                                  │
  │              Agent Loop (Think→Act→Observe)      │
  └──────────────────────────────────────────────────┘
"""

import json
import os
import subprocess
import tempfile
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)

MODEL = "deepseek-chat"
MAX_ITERATIONS = 15
WORKSPACE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace")
MEMORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "coding_agent_memory.json")


# ============================================================
# 1. 工具实现
# ============================================================
def read_file(file_path: str) -> str:
    """读取文件内容"""
    full_path = os.path.join(WORKSPACE, file_path)
    try:
        with open(full_path, "r", encoding="utf-8") as f:
            content = f.read()
        lines = content.split("\n")
        # 加行号，方便定位
        numbered = "\n".join([f"{i+1:4d} | {line}" for i, line in enumerate(lines)])
        return f"文件: {file_path}\n共 {len(lines)} 行\n\n{numbered}"
    except FileNotFoundError:
        return f"错误: 文件 '{file_path}' 不存在"
    except Exception as e:
        return f"错误: {e}"


def write_file(file_path: str, content: str) -> str:
    """写入文件"""
    full_path = os.path.join(WORKSPACE, file_path)
    try:
        os.makedirs(os.path.dirname(full_path) if os.path.dirname(full_path) else WORKSPACE, exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"已写入文件: {file_path} ({len(content)} 字符)"
    except Exception as e:
        return f"错误: {e}"


def list_directory(path: str = ".") -> str:
    """列出目录内容"""
    full_path = os.path.join(WORKSPACE, path)
    try:
        items = os.listdir(full_path)
        if not items:
            return f"目录 '{path}' 为空"
        result = f"目录: {path}\n"
        for item in sorted(items):
            item_path = os.path.join(full_path, item)
            if os.path.isdir(item_path):
                result += f"  📁 {item}/\n"
            else:
                size = os.path.getsize(item_path)
                result += f"  📄 {item} ({size} bytes)\n"
        return result
    except FileNotFoundError:
        return f"错误: 目录 '{path}' 不存在"


def run_python(code: str) -> str:
    """执行 Python 代码并返回结果"""
    try:
        # 写到临时文件执行，更安全
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(code)
            temp_path = f.name

        result = subprocess.run(
            ["python", temp_path],
            capture_output=True,
            text=True,
            timeout=10,  # 10秒超时
            cwd=WORKSPACE,
        )

        os.unlink(temp_path)

        output = ""
        if result.stdout:
            output += f"输出:\n{result.stdout}"
        if result.stderr:
            output += f"错误:\n{result.stderr}"
        if not output:
            output = "代码执行完毕，无输出。"

        return output

    except subprocess.TimeoutExpired:
        return "错误: 代码执行超时（超过10秒）"
    except Exception as e:
        return f"错误: {e}"


# ============================================================
# 2. RAG 知识库
# ============================================================
CODING_KNOWLEDGE = [
    # Python 基础
    "列表推导式(list comprehension)是Python的特色语法：[x**2 for x in range(10)]。比for循环更简洁高效。也支持条件过滤：[x for x in range(10) if x % 2 == 0]。",
    "Python的装饰器(decorator)用@语法，本质是一个接收函数并返回函数的高阶函数。常用于日志、权限验证、缓存等场景。functools.wraps可以保留被装饰函数的元信息。",
    "Python的上下文管理器(context manager)用with语句，自动处理资源的获取和释放。可以用__enter__和__exit__方法实现，也可以用contextlib.contextmanager装饰器。",
    "Python的类型提示(type hints)从3.5开始支持。用法：def greet(name: str) -> str。可以用mypy做静态类型检查。常用类型：list[int], dict[str, Any], Optional[str]。",

    # 错误处理
    "Python常见错误 - IndentationError: 缩进不一致。Python用缩进表示代码块，混用tab和空格会报错。建议统一用4个空格。",
    "Python常见错误 - ModuleNotFoundError: 模块未安装。用 pip install 模块名 安装。如果是虚拟环境，确保已激活。用 pip list 查看已安装的包。",
    "Python常见错误 - TypeError: 类型不匹配。常见于字符串和数字拼接(用f-string解决)、None值操作(先判空)、参数类型错误(检查文档)。",
    "Python常见错误 - KeyError: 字典中不存在的key。用 dict.get(key, default) 代替 dict[key] 可以避免。也可以用 collections.defaultdict。",

    # 最佳实践
    "Python项目结构最佳实践：用虚拟环境(venv)隔离依赖、requirements.txt记录依赖、.gitignore忽略__pycache__和.venv、用模块化组织代码。",
    "Python代码风格遵循PEP 8：变量用snake_case、类名用PascalCase、常量用UPPER_CASE、缩进4空格、行宽不超过79字符。可以用black自动格式化。",
    "Python异步编程用asyncio库。async def定义协程，await等待异步操作。适用于IO密集型任务（网络请求、文件读写）。aiohttp用于异步HTTP请求。",
    "Python单元测试用pytest框架。文件名test_开头，函数名test_开头。用assert断言。pytest-cov可以检查测试覆盖率。fixture用于复用测试数据。",

    # 常用库
    "requests库用于HTTP请求：requests.get(url)获取网页、requests.post(url, json=data)发送POST。response.json()解析JSON、response.status_code检查状态码。",
    "pandas库用于数据处理：pd.read_csv()读取CSV、df.head()查看前几行、df.describe()统计信息、df.groupby()分组聚合、df.to_csv()保存。",
    "FastAPI用于构建API：用装饰器定义路由(@app.get)、自动生成API文档(/docs)、支持类型验证(Pydantic)、异步支持。用uvicorn运行。",
]


def get_embedding(text: str) -> list[float]:
    """文本向量化（模拟）"""
    dims = 64
    vec = np.zeros(dims)
    for char in text:
        vec[ord(char) % dims] += 1.0
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


class KnowledgeBase:
    """编程知识库"""

    def __init__(self, documents: list[str]):
        self.documents = documents
        self.vectors = [get_embedding(doc) for doc in documents]

    def search(self, query: str, top_k: int = 3) -> list[str]:
        query_vec = get_embedding(query)
        scores = [(cosine_similarity(query_vec, vec), i) for i, vec in enumerate(self.vectors)]
        scores.sort(reverse=True)
        return [self.documents[i] for _, i in scores[:top_k]]


# ============================================================
# 3. 记忆系统
# ============================================================
class Memory:
    """整合短期记忆和长期记忆"""

    def __init__(self, system_prompt: str, max_turns: int = 10):
        self.system_prompt = system_prompt
        self.history: list[dict] = []
        self.max_turns = max_turns
        self.long_term: list[dict] = []
        self._load_long_term()

    def _load_long_term(self):
        if os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                self.long_term = json.load(f)

    def _save_long_term(self):
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(self.long_term, f, ensure_ascii=False, indent=2)

    def save_preference(self, content: str, category: str = "preference") -> str:
        self.long_term.append({
            "content": content,
            "category": category,
            "time": datetime.now().isoformat(),
        })
        self._save_long_term()
        return f"已记住: {content}"

    def search_preference(self, keyword: str) -> str:
        results = [m["content"] for m in self.long_term if keyword.lower() in m["content"].lower()]
        return json.dumps(results, ensure_ascii=False) if results else "没有找到相关记忆"

    def add_message(self, role: str, content):
        """添加消息，content 可以是字符串或消息对象"""
        if isinstance(content, str):
            self.history.append({"role": role, "content": content})
        else:
            self.history.append(content)  # tool_calls 等复杂消息

    def add_tool_result(self, tool_call_id: str, content: str):
        self.history.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        })

    def get_messages(self) -> list[dict]:
        """构建 messages：system(含长期记忆) + 最近对话"""
        system = self.system_prompt

        # 注入长期记忆
        if self.long_term:
            system += "\n\n[用户偏好记忆]\n"
            for m in self.long_term:
                system += f"- {m['content']}\n"

        messages = [{"role": "system", "content": system}]

        # 滑动窗口
        recent = self.history[-(self.max_turns * 2):]
        messages.extend(recent)

        return messages


# ============================================================
# 4. CodingAgent 主体
# ============================================================
SYSTEM_PROMPT = """你是一个专业的 Python 编程助手 Agent。

你的能力：
1. 读写文件 - 查看和修改用户的代码
2. 执行代码 - 帮用户运行 Python 代码并查看结果
3. 知识搜索 - 搜索 Python 文档和最佳实践
4. 记忆偏好 - 记住用户的编码偏好和习惯

工作原则：
- 先理解用户的需求，再动手
- 修改代码前先读取当前内容
- 执行代码后检查输出和错误
- 遇到问题时搜索知识库寻找解决方案
- 记住用户告诉你的偏好（如代码风格、常用库等）
- 回答简洁、有代码示例
"""

# 工具定义
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取 workspace 中的文件内容，返回带行号的内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "相对于 workspace 的文件路径"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "创建或覆盖 workspace 中的文件",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "相对于 workspace 的文件路径"},
                    "content": {"type": "string", "description": "要写入的完整文件内容"},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "列出 workspace 中某个目录的文件和文件夹",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "相对于 workspace 的目录路径，默认为根目录"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "执行 Python 代码并返回输出结果和错误信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "要执行的 Python 代码"},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "搜索 Python 编程知识库，查找文档、最佳实践、常见错误解决方案",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索内容，如 'list comprehension' 或 'KeyError 怎么解决'"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_preference",
            "description": "保存用户的编码偏好到长期记忆（如喜欢的代码风格、常用的库等）",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "要记住的偏好信息"},
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_preference",
            "description": "从长期记忆中搜索用户的偏好信息",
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


class CodingAgent:
    """编程助手 Agent —— 整合工具、记忆、RAG"""

    def __init__(self):
        self.memory = Memory(SYSTEM_PROMPT)
        self.knowledge = KnowledgeBase(CODING_KNOWLEDGE)

        # 工具名 → 执行函数 的映射
        self.tool_functions = {
            "read_file": lambda **args: read_file(args["file_path"]),
            "write_file": lambda **args: write_file(args["file_path"], args["content"]),
            "list_directory": lambda **args: list_directory(args.get("path", ".")),
            "run_python": lambda **args: run_python(args["code"]),
            "search_docs": lambda **args: "\n\n".join(self.knowledge.search(args["query"])),
            "save_preference": lambda **args: self.memory.save_preference(args["content"]),
            "search_preference": lambda **args: self.memory.search_preference(args["keyword"]),
        }

        # 确保 workspace 目录存在
        os.makedirs(WORKSPACE, exist_ok=True)

    def chat(self, user_input: str) -> str:
        """处理用户输入，返回回复"""
        self.memory.add_message("user", user_input)

        for i in range(MAX_ITERATIONS):
            messages = self.memory.get_messages()

            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
            )
            msg = response.choices[0].message

            # 没有工具调用 → 任务完成
            if not msg.tool_calls:
                reply = msg.content or ""
                self.memory.add_message("assistant", reply)
                return reply

            # 执行工具
            self.memory.add_message("assistant", msg)

            for tool_call in msg.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)

                print(f"  🔧 {func_name}({json.dumps(func_args, ensure_ascii=False)[:80]})")

                if func_name in self.tool_functions:
                    result = self.tool_functions[func_name](**func_args)
                else:
                    result = f"未知工具: {func_name}"

                # 截断过长的结果
                if len(result) > 2000:
                    result = result[:2000] + "\n...(结果已截断)"

                self.memory.add_tool_result(tool_call.id, result)

        return "处理超时，请简化你的请求。"


# ============================================================
# 5. 交互式运行
# ============================================================
def main():
    print("=" * 60)
    print("  🤖 Python 编程助手 Agent")
    print("  整合了：工具调用 | 记忆系统 | RAG 知识库")
    print("=" * 60)
    print(f"  工作目录: {WORKSPACE}")
    print("  输入 'quit' 退出 | 'clear' 清除对话历史")
    print("=" * 60)

    agent = CodingAgent()

    while True:
        try:
            user_input = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("再见！")
            break
        if user_input.lower() == "clear":
            agent = CodingAgent()
            print("对话已清除。")
            continue

        reply = agent.chat(user_input)
        print(f"\n助手: {reply}")


if __name__ == "__main__":
    main()
