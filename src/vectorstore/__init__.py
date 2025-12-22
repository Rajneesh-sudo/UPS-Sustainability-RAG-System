"""Vector store package.

Implements VectorStore protocol from core.interfaces for multiple backends.
"""

from src.vectorstore.milvus_store import MilvusLiteStore

__all__ = ["MilvusLiteStore"]
