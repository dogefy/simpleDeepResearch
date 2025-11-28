import os
import glob
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters.base import Language
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from langchain_community.chat_models import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

import pymupdf4llm

load_dotenv()


def init_vector_store_from_pdfs(
    pdf_paths: list, index_path: str, force_rebuild: bool = False
):
    """
    从多个PDF文件初始化向量数据库

    Args:
        pdf_paths: PDF文件路径列表
        index_path: 向量数据库索引保存路径
        force_rebuild: 是否强制重新构建索引

    Returns:
        FAISS向量数据库实例
    """
    # 检查索引是否存在且不需要强制重建
    if os.path.exists(index_path) and not force_rebuild:
        # 尝试加载现有索引
        embeddings = DashScopeEmbeddings(
            model="text-embedding-v4",
            dashscope_api_key=os.getenv('DASHSCOPE_API_KEY'),
        )
        vector_store = FAISS.load_local(
            index_path,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        print("成功加载现有向量数据库")
        return vector_store

    # 构建新的向量数据库
    print("正在构建向量数据库...")

    # 加载所有PDF文档
    all_docs = []
    for pdf_path in pdf_paths:
        print(f"正在加载PDF文件: {pdf_path}")
        md_text = pymupdf4llm.to_markdown(pdf_path)

        processed_md_text = md_text.replace("\n\n", "")
        
        pdf_filename = os.path.basename(pdf_path)
        original_md_filename = os.path.splitext(pdf_filename)[0] + "_original.md"
        processed_md_filename = os.path.splitext(pdf_filename)[0] + "_processed.md"

        original_md_filepath = os.path.join(
            os.path.dirname(pdf_path), original_md_filename
        )
        processed_md_filepath = os.path.join(
            os.path.dirname(pdf_path), processed_md_filename
        )

        # 保存原始Markdown文件
        with open(original_md_filepath, "w", encoding="utf-8") as f:
            f.write(md_text)

        # 保存处理后的Markdown文件
        with open(processed_md_filepath, "w", encoding="utf-8") as f:
            f.write(processed_md_text)
        print(f"  已保存Markdown文件: {processed_md_filename}")

        # 创建Document对象，使用处理后的文本
        doc = Document(
            page_content=processed_md_text, metadata={"source": pdf_path}
        )
        all_docs.append(doc)
        print(f"  成功转换 {pdf_filename} 为Markdown格式并处理")
        

    print(f"总共处理了 {len(all_docs)} 个PDF文档")

    # 分割文档
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=200, add_start_index=True
    )
    all_splits = text_splitter.split_documents(all_docs)
    print(f"分割成 {len(all_splits)} 个文本块")

    # 初始化嵌入模型
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v4",
        dashscope_api_key=os.getenv('DASHSCOPE_API_KEY'),
    )

    # 构建向量数据库
    vector_store = FAISS.from_documents(all_splits, embeddings)

    # 保存索引到磁盘
    vector_store.save_local(index_path)
    print(f"向量数据库已保存至: {index_path}")

    return vector_store


def init_vector_store_from_pdf_directory(
    pdf_directory: str, index_path: str, force_rebuild: bool = False
):
    """
    从指定目录下的所有PDF文件初始化向量数据库

    Args:
        pdf_directory: 包含PDF文件的目录路径
        index_path: 向量数据库索引保存路径
        force_rebuild: 是否强制重新构建索引

    Returns:
        FAISS向量数据库实例
    """
    # 查找目录下所有PDF文件
    pdf_pattern = os.path.join(pdf_directory, "*.pdf")
    pdf_files = glob.glob(pdf_pattern)

    print(f"找到 {len(pdf_files)} 个PDF文件:")
    for pdf_file in pdf_files:
        print(f"  - {os.path.basename(pdf_file)}")

    return init_vector_store_from_pdfs(pdf_files, index_path, force_rebuild)


if __name__ == "__main__":
    # 配置路径
    pdf_directory_path = "./deepresearch/LocalData"
    index_save_path = "./deepresearch/faiss_index"

    # 从目录中所有PDF文件初始化向量数据库
    vector_store = init_vector_store_from_pdf_directory(
        pdf_directory_path, index_save_path
    )

    # 测试搜索功能
    results = vector_store.similarity_search_with_score("在哪里新设立国际通信业务出入口局", k=4)

    for i, (doc,scores) in enumerate(results):
        print(f"\n--- 结果 {i+1} ---")
        print(doc.page_content)
        print(f"来源: {doc.metadata}")
        print(f'分数: {scores:.4f}')
