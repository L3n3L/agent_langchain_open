#!/usr/bin/env python3
"""
初始化 RAG 向量数据库
将文档向量化存储到 ChromaDB
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pdfplumber
import chromadb
import requests

from config import (
    ZHIPU_API_KEY, ZHIPU_API_URL, EMBEDDING_MODEL,
    CHROMA_PATH, COLLECTION_NAME, DOCS_PATH
)


def get_embedding(text):
    """调用智谱 Embedding API"""
    headers = {
        "Authorization": f"Bearer {ZHIPU_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": EMBEDDING_MODEL,
        "input": text
    }

    response = requests.post(ZHIPU_API_URL, headers=headers, json=payload)
    result = response.json()

    if "data" in result and len(result["data"]) > 0:
        return result["data"][0]["embedding"]
    else:
        raise Exception(f"Embedding 失败: {result}")


def extract_text_from_pdf(pdf_path):
    """从 PDF 提取文本并分块"""
    chunks = []

    if not os.path.exists(pdf_path):
        return chunks

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            text = page.extract_text()
            if text:
                paragraphs = text.split('\n')
                current_chunk = []
                current_length = 0

                for para in paragraphs:
                    para = para.strip()
                    if not para:
                        continue

                    if current_length + len(para) > 500:
                        if current_chunk:
                            chunk_text = '\n'.join(current_chunk)
                            chunks.append(chunk_text)
                            current_chunk = []
                            current_length = 0

                    current_chunk.append(para)
                    current_length += len(para)

                if current_chunk:
                    chunks.append('\n'.join(current_chunk))

    return chunks


def main():
    print("=" * 50)
    print("RAG 向量数据库初始化")
    print("=" * 50)

    if not os.path.exists(DOCS_PATH):
        os.makedirs(DOCS_PATH)
        print(f"\n已创建 docs 目录: {DOCS_PATH}")
        print("请将 PDF 文档放入该目录后重新运行")
        return

    pdf_files = [f for f in os.listdir(DOCS_PATH) if f.endswith('.pdf')]

    if not pdf_files:
        print(f"\ndocs 目录中没有找到 PDF 文件")
        print(f"请将文档放入: {DOCS_PATH}")
        return

    all_chunks = []
    for pdf_file in pdf_files:
        pdf_path = os.path.join(DOCS_PATH, pdf_file)
        print(f"\n处理: {pdf_file}")
        chunks = extract_text_from_pdf(pdf_path)
        print(f"  提取 {len(chunks)} 个文档块")
        all_chunks.extend(chunks)

    if not all_chunks:
        print("没有提取到文档内容！")
        return

    print(f"\n总计: {len(all_chunks)} 个文档块")

    print("\n初始化向量数据库...")
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        client.delete_collection(COLLECTION_NAME)
        print("已删除旧集合")
    except:
        pass

    collection = client.get_or_create_collection(COLLECTION_NAME)

    print("\n生成向量嵌入...")
    batch_size = 10

    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i + batch_size]
        print(f"  处理 {i + 1} - {min(i + batch_size, len(all_chunks))} / {len(all_chunks)}...")

        embeddings = []
        for chunk in batch:
            emb = get_embedding(chunk)
            embeddings.append(emb)

        ids = [f"doc_{i + j}" for j in range(len(batch))]
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=batch
        )

    print(f"\n完成！共存储 {collection.count()} 个文档块")
    print(f"数据库路径: {CHROMA_PATH}")


if __name__ == "__main__":
    main()
