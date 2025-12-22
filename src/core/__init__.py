"""Core package for RAG system abstractions."""

from src.core.interfaces import (
    # Data Models
    Chunk,
    ChunkMetadata,
    DocumentMetadata,
    SearchResult,
    RAGResponse,
    EvaluationMetrics,
    # Protocols
    ChunkingStrategy,
    EmbeddingModel,
    VectorStore,
    Retriever,
    BaseLLM,
    Evaluator,
    # Exceptions
    RAGException,
    ChunkingError,
    EmbeddingError,
    RetrievalError,
    GenerationError,
    VectorStoreError,
)

__all__ = [
    # Data Models
    "Chunk",
    "ChunkMetadata",
    "DocumentMetadata",
    "SearchResult",
    "RAGResponse",
    "EvaluationMetrics",
    # Protocols
    "ChunkingStrategy",
    "EmbeddingModel",
    "VectorStore",
    "Retriever",
    "BaseLLM",
    "Evaluator",
    # Exceptions
    "RAGException",
    "ChunkingError",
    "EmbeddingError",
    "RetrievalError",
    "GenerationError",
    "VectorStoreError",
]
