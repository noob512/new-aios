from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import chromadb
from chromadb.config import Settings
from nltk.tokenize import word_tokenize
import os
from qdrant_client import QdrantClient, models as qmodels
from aios.config.config_manager import config as global_config
import uuid

def simple_tokenize(text):
    return word_tokenize(text)

class SimpleEmbeddingRetriever:
    """Simple retriever using sentence embeddings"""
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = None

    def add_document(self, document: str):
        """Add a document to the retriever.

        Args:
            document: Text content to add
        """
        self.documents.append(document)
        # Update embeddings
        if len(self.documents) == 1:
            self.embeddings = self.model.encode([document])
        else:
            new_embedding = self.model.encode([document])
            self.embeddings = np.vstack([self.embeddings, new_embedding])

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of dictionaries containing document content and similarity score
        """
        if not self.documents:
            return []

        # Get query embedding
        query_embedding = self.model.encode([query])

        # Calculate cosine similarities
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]

        # Get top k results
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append({
                'content': self.documents[idx],
                'score': float(similarities[idx])
            })

        return results

class ChromaRetriever:
    """Vector database retrieval using ChromaDB"""
    def __init__(self, collection_name: str = "memories"):
        """Initialize ChromaDB retriever.

        Args:
            collection_name: Name of the ChromaDB collection
        """
        self.client = chromadb.Client(Settings(allow_reset=True))
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_document(self, document: str, metadata: Dict, doc_id: str):
        """Add a document to ChromaDB.

        Args:
            document: Text content to add
            metadata: Dictionary of metadata
            doc_id: Unique identifier for the document
        """
        # Convert lists to strings in metadata to comply with ChromaDB requirements
        processed_metadata = {}
        for key, value in metadata.items():
            if isinstance(value, list):
                processed_metadata[key] = ", ".join(value)
            else:
                processed_metadata[key] = value

        self.collection.add(
            documents=[document],
            metadatas=[processed_metadata],
            ids=[doc_id]
        )

    def delete_document(self, doc_id: str):
        """Delete a document from ChromaDB.

        Args:
            doc_id: ID of document to delete
        """
        self.collection.delete(ids=[doc_id])

    def search(self, query: str, k: int = 5):
        """Search for similar documents.

        Args:
            query: Query text
            k: Number of results to return

        Returns:
            List of dicts with document text and metadata
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=k
        )

        # Convert string metadata back to lists where appropriate
        if 'metadatas' in results and results['metadatas']:
            for metadata in results['metadatas']:
                for key in ['keywords', 'tags']:
                    if key in metadata and isinstance(metadata[key], str):
                        metadata[key] = [item.strip() for item in metadata[key].split(',')]

        return results


class QdrantRetriever:
    """Vector database retrieval using Qdrant"""
    def __init__(self, collection_name: str = "memories", model_name: Optional[str] = None):
        """Initialize Qdrant retriever.

        Args:
            collection_name: Name of the Qdrant collection
            model_name: SentenceTransformer model for embeddings
        """
        # 从全局配置中获取存储配置，如果未配置则返回空字典
        storage_cfg = global_config.get_storage_config() or {}
        # 从配置或环境变量中获取 Qdrant 服务器的主机地址，默认为 "localhost"
        host = storage_cfg.get("qdrant_host", os.environ.get("QDRANT_HOST", "localhost"))
        # 从配置或环境变量中获取 Qdrant 服务器的端口号，默认为 6333，并转换为整数
        port = int(storage_cfg.get("qdrant_port", os.environ.get("QDRANT_PORT", 6333)))
        # 从配置或环境变量中获取 Qdrant 的 API 密钥，可能为 None
        api_key = storage_cfg.get("qdrant_api_key", os.environ.get("QDRANT_API_KEY"))

        # 创建 QdrantClient 实例，用于与 Qdrant 服务器通信
        # 如果 api_key 为空字符串或 None，则传入 None
        self.client = QdrantClient(host=host, port=port, api_key=api_key or None)
        # 设置要使用的 Qdrant 集合名称，如果未提供则使用默认值 "memories"
        self.collection_name = collection_name or "memories"
        # 确定用于生成嵌入向量的模型名称
        # 优先级：构造函数参数 model_name -> 存储配置 qdrant_model_name -> 环境变量 QDRANT_EMBEDDING_MODEL -> 默认模型
        self.model_name = model_name or storage_cfg.get("qdrant_model_name") or os.environ.get("QDRANT_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

        # 检查指定的集合是否存在
        if self.collection_name and not self.client.collection_exists(self.collection_name):
            # 如果集合不存在，则需要创建它
            # 获取指定模型生成的向量维度大小
            vector_size = self.client.get_embedding_size(self.model_name)
            # 创建 Qdrant 集合
            self.client.create_collection(
                self.collection_name, # 集合名称
                # 配置向量参数
                vectors_config=qmodels.VectorParams(
                    size=vector_size,                    # 向量维度
                    distance=qmodels.Distance.COSINE,    # 使用余弦距离计算相似度
                ),
            )

    def add_document(self, document: str, metadata: Dict, doc_id: str):
        """Add a document to Qdrant.

        Args:
            document: Text content to add
            metadata: Dictionary of metadata
            doc_id: Unique identifier for the document
        """
        processed_metadata = {}
        for key, value in (metadata or {}).items():
            if isinstance(value, list):
                processed_metadata[key] = ", ".join(value)
            else:
                processed_metadata[key] = value

        qdrant_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(doc_id)))
        processed_metadata["original_id"] = str(doc_id)

        self.client.upload_collection(
            collection_name=self.collection_name,
            vectors=[qmodels.Document(text=document, model=self.model_name)],
            ids=[qdrant_id],
            payload=[processed_metadata],
        )

    def delete_document(self, doc_id: str):
        qdrant_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(doc_id)))
        """Delete a document from Qdrant."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=[qdrant_id],
        )

    def search(self, query: str, k: int = 5):
        """Search for similar documents.

        Returns a dict structurally similar to Chroma's response for compatibility
        with existing code paths in memory manager.
        """
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=qmodels.Document(text=query, model=self.model_name),
            limit=k,
        ).points

        ids = [[(r.payload or {}).get("original_id", str(r.id)) for r in results]]
        metadatas = [[(r.payload or {}) for r in results]]
        documents = [[""] * len(results)]

        return {
            "ids": ids,
            "metadatas": metadatas,
            "documents": documents,
        }
