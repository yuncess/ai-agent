"""
第6课：RAG（检索增强生成）
学习目标：让 Agent 能检索外部知识库回答问题

RAG 的核心流程：
  1. 准备知识库 → 把文档切成小块 → 每块生成向量(embedding)
  2. 用户提问 → 问题也生成向量 → 找最相似的文档块
  3. 把找到的相关文档塞进 prompt → 模型基于这些知识回答

    ┌──────────┐     embedding     ┌──────────┐
    │ 知识文档  │ ──────────────→  │ 向量数据库 │
    └──────────┘                   └────┬─────┘
                                        │ 检索最相似的
    ┌──────────┐     embedding          │
    │ 用户问题  │ ──────────────→  比较 ←┘
    └──────────┘                   │
                                   ▼
                            ┌─────────────┐
                            │ 相关文档片段  │ + 用户问题 → LLM → 回答
                            └─────────────┘
"""

import json
import os
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)

MODEL = "deepseek-chat"


# ============================================================
# 第一步：准备知识库（模拟一些文档）
# ============================================================
DOCUMENTS = [
    {
        "id": 1,
        "title": "Python 基础",
        "content": "Python是一种解释型、面向对象的高级编程语言。它由Guido van Rossum于1991年创建。Python以其简洁的语法和强大的标准库著称，广泛应用于Web开发、数据科学、人工智能等领域。",
    },
    {
        "id": 2,
        "title": "什么是机器学习",
        "content": "机器学习是人工智能的一个子领域，它让计算机能从数据中自动学习和改进，而不需要显式编程。常见的机器学习方法包括监督学习、无监督学习和强化学习。",
    },
    {
        "id": 3,
        "title": "大语言模型介绍",
        "content": "大语言模型(LLM)是基于Transformer架构的深度学习模型，通过海量文本数据训练而成。GPT、Claude、DeepSeek都是知名的大语言模型。LLM能理解和生成自然语言，是AI Agent的核心大脑。",
    },
    {
        "id": 4,
        "title": "AI Agent 架构",
        "content": "AI Agent由四个核心模块组成：1)LLM大脑负责推理和决策，2)工具系统让Agent能执行动作，3)记忆模块让Agent能记住上下文，4)规划模块让Agent能分解复杂任务。Agent通过Think-Act-Observe循环自主完成任务。",
    },
    {
        "id": 5,
        "title": "向量数据库",
        "content": "向量数据库专门用于存储和检索高维向量数据。常见的向量数据库包括Pinecone、Milvus、Chroma和FAISS。它们通过近似最近邻(ANN)算法实现快速的相似性搜索，是RAG系统的核心组件。",
    },
    {
        "id": 6,
        "title": "Prompt Engineering",
        "content": "Prompt工程是设计和优化输入提示以获得更好的LLM输出的技术。关键技巧包括：Few-shot给出示例、Chain of Thought分步推理、角色设定用System Prompt、结构化输出用JSON格式等。",
    },
    {
        "id": 7,
        "title": "RAG技术详解",
        "content": "RAG(检索增强生成)通过将外部知识注入LLM的上下文来增强回答质量。相比微调模型，RAG的优势在于：知识可以实时更新、不需要重新训练模型、可以明确知识来源。RAG的关键步骤包括文档分块、向量化、检索和生成。",
    },
    {
        "id": 8,
        "title": "Function Calling 机制",
        "content": "Function Calling让LLM能调用外部工具。开发者用JSON Schema定义可用工具，模型根据用户请求决定是否调用工具以及传什么参数。模型本身不执行代码，只输出调用意图，由开发者负责实际执行并将结果返回给模型。",
    },
]


# ============================================================
# 第二步：Embedding —— 把文本变成向量
# ============================================================
def get_embedding(text: str) -> list[float]:
    """
    调用 Embedding API 把文本转成向量。
    DeepSeek 目前不提供 embedding 接口，所以这里用一个简单的模拟。
    实际项目中可以用 OpenAI 的 text-embedding-3-small 或开源模型。
    """
    # 简单的模拟 embedding：基于字符频率生成固定维度的向量
    # 真实项目请替换为 API 调用
    dims = 64
    vec = np.zeros(dims)
    for i, char in enumerate(text):
        vec[ord(char) % dims] += 1.0
    # 归一化
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """余弦相似度：两个向量越相似，值越接近1"""
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ============================================================
# 第三步：构建向量知识库
# ============================================================
class VectorStore:
    """
    简易向量数据库：
    - 存储文档和它们的向量
    - 支持相似度搜索
    实际项目中会用 Chroma、FAISS、Pinecone 等专业工具。
    """

    def __init__(self):
        self.documents: list[dict] = []
        self.vectors: list[list[float]] = []

    def add_document(self, doc: dict):
        """添加文档并计算向量"""
        embedding = get_embedding(doc["content"])
        self.documents.append(doc)
        self.vectors.append(embedding)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """搜索最相关的 top_k 个文档"""
        query_vec = get_embedding(query)

        # 计算 query 和每个文档的相似度
        scores = []
        for i, doc_vec in enumerate(self.vectors):
            score = cosine_similarity(query_vec, doc_vec)
            scores.append((score, i))

        # 按相似度排序，取 top_k
        scores.sort(reverse=True)
        results = []
        for score, idx in scores[:top_k]:
            doc = self.documents[idx]
            results.append({
                "title": doc["title"],
                "content": doc["content"],
                "score": round(score, 4),
            })
        return results


# ============================================================
# 第四步：RAG 完整流程
# ============================================================
class RAGAgent:
    """
    RAG Agent：检索知识库 → 注入上下文 → 生成回答
    """

    def __init__(self, documents: list[dict]):
        self.vector_store = VectorStore()
        # 建立索引
        print("📚 正在建立知识库索引...")
        for doc in documents:
            self.vector_store.add_document(doc)
        print(f"✅ 已索引 {len(documents)} 篇文档\n")

    def query(self, question: str, top_k: int = 3) -> str:
        """RAG 查询：检索 → 增强 → 生成"""

        # Step 1: 检索相关文档
        print(f"🔍 检索相关文档...")
        results = self.vector_store.search(question, top_k=top_k)
        for r in results:
            print(f"  [{r['score']}] {r['title']}")

        # Step 2: 构建增强后的 prompt
        context = "\n\n".join([
            f"【{r['title']}】\n{r['content']}"
            for r in results
        ])

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个知识助手。基于以下参考资料回答用户问题。\n"
                    "如果参考资料不足以回答，请说明。\n"
                    "回答时引用相关资料的标题作为来源。\n\n"
                    f"参考资料：\n{context}"
                ),
            },
            {"role": "user", "content": question},
        ]

        # Step 3: 生成回答
        print("🤖 生成回答...\n")
        response = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0,
        )
        return response.choices[0].message.content


# ============================================================
# 运行演示
# ============================================================
if __name__ == "__main__":
    rag = RAGAgent(DOCUMENTS)

    questions = [
        "什么是AI Agent？它有哪些核心模块？",
        "RAG和Function Calling有什么区别？",
        "我想学习Prompt工程，有什么建议？",
    ]

    for q in questions:
        print("=" * 60)
        print(f"用户: {q}")
        print("=" * 60)
        answer = rag.query(q)
        print(f"助手: {answer}")
        print()
