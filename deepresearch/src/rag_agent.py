import os

from langchain.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

embeddings = DashScopeEmbeddings(
    model="text-embedding-v4",
    dashscope_api_key=os.getenv('DASHSCOPE_API_KEY'),
)

# 加载向量数据库
index_path = "./deepresearch/faiss_index"
vector_store = FAISS.load_local(
    index_path,
    embeddings,
    allow_dangerous_deserialization=True,
)


def create_llm(model_name: str = "qwen3-30b-a3b-instruct-2507"):
    return ChatOpenAI(
        model=model_name,
        openai_api_key=os.getenv("DASHSCOPE_API_KEY"),
        openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0,
    )


@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """检索相关文档"""
    docs = vector_store.similarity_search(query, k=2)

    unique_docs = []
    seen_keys = set()
    for d in docs:
        key = (
            d.metadata.get("source"),
            d.metadata.get("page"),
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        unique_docs.append(d)
        
    chunks = []
    for i, d in enumerate(unique_docs):
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "unknown")
        chunks.append(
            f"[DOC {i}] 来源: {src} | 页码: {page}\n内容:\n{d.page_content}"
        )

    serialized = "\n\n" + "\n\n".join(chunks)

    return serialized, unique_docs


if __name__ == "__main__":
    tools = [retrieve_context]

    prompt = "你是一个助手，你需要根据用户的问题，从提供的文档中检索出相关的内容。 "
    llm_model = create_llm()
    agent = 0(model=llm_model, tools=tools, system_prompt=prompt)

    query = "有哪些安全相关的文件？"

    for event in agent.stream(
        {"messages": [{"role": "user", "content": query}]},
        stream_mode="values",
    ):
        event["messages"][-1].pretty_print()
