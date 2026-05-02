"""
智谱 AI Embedding - LangChain 自定义包装器
严格按照智谱官方 Embedding API 文档实现
"""
from typing import List
import requests
from langchain_core.embeddings import Embeddings

from config import ZHIPU_API_KEY, ZHIPU_API_URL, EMBEDDING_MODEL


class ZhipuAIEmbeddings(Embeddings):
    """
    智谱 AI Embedding LangChain 包装器
    支持文本嵌入和批量嵌入
    """

    api_key: str = ZHIPU_API_KEY
    api_url: str = ZHIPU_API_URL
    model: str = EMBEDDING_MODEL

    def _call_api(self, texts: List[str]) -> List[List[float]]:
        """调用智谱 Embedding API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "input": texts
        }

        response = requests.post(
            self.api_url,
            headers=headers,
            json=payload,
            timeout=60
        )

        result = response.json()

        if "data" not in result or len(result["data"]) == 0:
            raise Exception(f"Embedding API 错误: {result}")

        embeddings = [None] * len(texts)
        for item in result["data"]:
            embeddings[item["index"]] = item["embedding"]

        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """嵌入单个查询文本"""
        return self._call_api([text])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量嵌入文档"""
        all_embeddings = []
        batch_size = 10

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self._call_api(batch)
            all_embeddings.extend(batch_embeddings)

        return all_embeddings


def get_zhipu_embeddings() -> ZhipuAIEmbeddings:
    """获取智谱 Embedding 实例"""
    return ZhipuAIEmbeddings()
