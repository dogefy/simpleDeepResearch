import os
import json
from typing import List, Dict

from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_qwq import ChatQwen
from tavily import TavilyClient
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv

from prompts import *
from states import RefineResult

load_dotenv('')


def create_llm():
    return ChatQwen(
        model="qwen3-30b-a3b-instruct-2507",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("BASE_URL"),
        temperature=0,
    )


def refine_content(query: str, contents: str) -> str:
    """使用LLM对搜索结果进行润色和精简"""
    llm = create_llm().with_structured_output(RefineResult)
    prompt = [
        ("system", REFINER_SYSTEM_PROMPT),
        (
            "human",
            "用户查询:\n{query}\n搜索结果:\n{contents}",
        ),
    ]
    contents = json.loads(contents)
    return_contents = []
    for content in contents:
        messages = ChatPromptTemplate.from_messages(prompt).format_messages(
            query=query,
            contents=content['content'],
        )
        response = llm.invoke(messages)
        if response.is_related == True:
            content['content'] = response.content
            return_contents.append(content)
        
    if return_contents == []:
        return_contents.append('数据库中未能找到相关信息。')

    return return_contents


@tool
def web_search(query: str) -> List[Dict]:
    """使用Tavily进行网络搜索，获取最新信息，每个query只能是一条查询文本

    Args:
        query: 搜索查询语句

    Returns:
        搜索结果的结构化数据列表
    """
    tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    response = tavily.search(
        query, max_results=1, search_depth="advanced", include_raw_content=True
    )
    results = []
    for resp in response['results']:
        results.append(
            {
                "title": resp['title'],
                "source": resp['url'],
                "score": resp['score'],
                "content": resp['raw_content'][:2000],  # 截取前2000字符
            }
        )

    raw_content = json.dumps(results, ensure_ascii=False, indent=2)
    refine_contents = refine_content(query, raw_content)
    
    return refine_contents


@tool
def retrieve_from_rag(query: str) -> List[Dict]:
    """从本地RAG数据库检索相关信息

    Args:
        query: 查询语句

    Returns:
        检索到的相关文档结构化数据列表
    """

    # 初始化嵌入模型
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

    # 搜索相关文档
    results = vector_store.similarity_search_with_score(query, k=3)
    documents_info = []
    for doc, score in results:
        doc_info = {
            "title": 'RAG Result: ' + doc.metadata['source'].split('/')[-1],
            "content": doc.page_content,
            "source": doc.metadata['source'],
            "page": doc.metadata.get('page', 'N/A'),
            "score": float(score),
        }
        documents_info.append(doc_info)

    # 将结果转换为JSON字符串
    raw_content = json.dumps(documents_info, ensure_ascii=False, indent=2)
    refine_contents = refine_content(query, raw_content)
    
    return refine_contents


def get_all_tools():
    """获取所有工具的列表"""
    return [retrieve_from_rag, web_search]


# 测试工具函数
if __name__ == "__main__":
    # 测试工具函数
    '''print("测试网络搜索工具:")
    result = web_search("家庭陪伴机器人的发展现状")
    print(result)
    print("\n" + "=" * 50 + "\n")'''

    print("测试本地RAG检索工具:")
    result = retrieve_from_rag("2024年数据生产量")
    print(result)
    
    '''tools= get_all_tools()
    tools_by_name = {
        tool.name  
        for tool in tools
    }
    print(tools_by_name)'''