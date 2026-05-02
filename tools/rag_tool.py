"""
RAG 工具 - 基于本地知识库检索
"""
from typing import Optional
from langchain_core.tools import tool

import chromadb
from config import CHROMA_PATH, COLLECTION_NAME
from embedding_zhipu import ZhipuAIEmbeddings


_chroma_client = None
_collection = None
_embeddings = None


def get_chroma_collection():
    """获取 ChromaDB 集合"""
    global _chroma_client, _collection, _embeddings

    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        try:
            _collection = _chroma_client.get_collection(COLLECTION_NAME)
        except Exception:
            _collection = _chroma_client.get_or_create_collection(COLLECTION_NAME)
        _embeddings = ZhipuAIEmbeddings()

    return _collection, _embeddings


@tool
def retrieve_knowledge(query: str, top_k: int = 3) -> str:
    """
    从本地知识库检索相关信息。

    当用户询问与本地文档相关的问题时使用，例如：
    - 云函数相关问题
    - API 使用方法
    - 文档内容查询

    Args:
        query: 用户的查询问题
        top_k: 返回的相关文档数量，默认3条

    Returns:
        相关文档内容，如果没有找到返回提示信息
    """
    try:
        collection, embeddings = get_chroma_collection()

        query_vector = embeddings.embed_query(query)

        results = collection.query(
            query_embeddings=[query_vector],
            n_results=top_k
        )

        if results and results['documents'] and len(results['documents'][0]) > 0:
            docs = results['documents'][0]
            context_parts = []
            for i, doc in enumerate(docs, 1):
                context_parts.append(f"[文档 {i}]\n{doc}")
            return "\n\n".join(context_parts)
        else:
            return "知识库中没有找到相关信息"

    except Exception as e:
        return f"知识库检索出错: {str(e)}"


@tool
def get_knowledge_stats() -> str:
    """
    获取知识库的统计信息。

    用于了解知识库中存储了多少文档。

    Returns:
        知识库的文档数量
    """
    try:
        collection, _ = get_chroma_collection()
        count = collection.count()
        return f"知识库当前存储了 {count} 个文档块"
    except Exception as e:
        return f"获取知识库统计失败: {str(e)}"
