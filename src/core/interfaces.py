"""Core abstractions and interfaces for the RAG system.

This module defines the core protocols (interfaces) that all components implement.
Following SOLID principles, especially Dependency Inversion Principle (DIP).
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Protocol
from enum import Enum

import numpy as np
from pydantic import BaseModel


# Domain Models (Data Classes)

class ChunkMetadata(BaseModel):
    """Metadata for a document chunk."""
    
    chunk_id: str
    source_file: str
    page: int
    chunk_type: str  # "text", "table", "hybrid"
    chunking_strategy: str
    char_count: int
    token_count: int
    extra: Dict[str, Any] = {}


class Chunk(BaseModel):
    """A chunk of text with metadata."""
    
    text: str
    metadata: ChunkMetadata


class DocumentMetadata(BaseModel):
    """Metadata for a source document."""
    
    title: str
    filename: str
    page_count: int
    created_at: str
    extra: Dict[str, Any] = {}


class SearchResult(BaseModel):
    """Result from vector search."""
    
    chunk: Chunk
    score: float
    rank: int


class RAGResponse(BaseModel):
    """Response from RAG pipeline."""
    
    answer: str
    sources: List[SearchResult]
    metadata: Dict[str, Any] = {}
    error: Optional[str] = None


class EvaluationMetrics(BaseModel):
    """Metrics for RAG evaluation."""
    
    mrr: float
    ndcg_at_10: float
    precision_at_5: float
    recall_at_10: float
    faithfulness: Optional[float] = None
    answer_relevance: Optional[float] = None


# Core Protocols (Interfaces)

class ChunkingStrategy(Protocol):
    """Protocol for chunking strategies.
    
    Strategy Pattern: Allows different chunking algorithms to be swapped
    without changing the code that uses them.
    """
    
    def chunk(self, text: str, metadata: DocumentMetadata) -> List[Chunk]:
        """Chunk text into segments.
        
        Args:
            text: Input text to chunk
            metadata: Document metadata
            
        Returns:
            List of chunks with metadata
        """
        ...


class EmbeddingModel(Protocol):
    """Protocol for embedding models.
    
    Strategy Pattern: Different embedding models can be swapped.
    """
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            2D numpy array of shape (len(texts), embedding_dim)
        """
        ...
    
    @property
    def embedding_dim(self) -> int:
        """Dimension of embeddings produced by this model."""
        ...


class VectorStore(Protocol):
    """Protocol for vector storage.
    
    Repository Pattern: Abstract data access layer.
    """
    
    def insert(
        self,
        vectors: np.ndarray,
        chunks: List[Chunk],
    ) -> None:
        """Insert vectors and their associated chunks.
        
        Args:
            vectors: 2D array of embeddings
            chunks: Corresponding chunks
        """
        ...
    
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Search for similar vectors.
        
        Args:
            query_vector: Query embedding (1D array)
            top_k: Number of results to return
            filters: Optional metadata filters
            
        Returns:
            List of search results with scores
        """
        ...


class Retriever(Protocol):
    """Protocol for document retrieval.
    
    Single Responsibility: Only retrieval logic.
    """
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Retrieve relevant documents for query.
        
        Args:
            query: Search query
            top_k: Number of results
            filters: Optional filters
            
        Returns:
            List of search results
        """
        ...


class BaseLLM(ABC):
    """Abstract base class for LLM providers.
    
    Adapter Pattern: Adapts different LLM APIs to common interface.
    """
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1000,
    ) -> str:
        """Generate response from LLM.
        
        Args:
            prompt: User prompt/question
            context: Optional context from retrieved docs
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated text
        """
        pass
    
    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> Dict[str, Any]:
        """Generate structured JSON response from LLM.
        
        This method supports structured output for data generation tasks.
        Default implementation wraps generate(), but providers can override
        for native JSON mode support (e.g., GPT-4o, Claude 3.5).
        
        Args:
            prompt: User prompt
            system_prompt: Optional system instructions
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Parsed JSON as dictionary
            
        Raises:
            ValueError: If response is not valid JSON
        """
        # Default implementation: regular generate + JSON parsing
        import json
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        response = self.generate(
            prompt=full_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        try:
            return json.loads(response)
        except json.JSONDecodeError as e:
            raise ValueError(f"LLM response is not valid JSON: {e}")
    
    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the model."""
        pass


class Evaluator(Protocol):
    """Protocol for evaluation.
    
    Single Responsibility: Only evaluation logic.
    """
    
    def evaluate(
        self,
        query: str,
        response: RAGResponse,
        ground_truth: Optional[str] = None,
    ) -> EvaluationMetrics:
        """Evaluate RAG response.
        
        Args:
            query: Input query
            response: RAG response
            ground_truth: Optional ground truth answer
            
        Returns:
            Evaluation metrics
        """
        ...


# Exceptions

class RAGException(Exception):
    """Base exception for RAG system."""
    pass


class ChunkingError(RAGException):
    """Error during chunking."""
    pass


class EmbeddingError(RAGException):
    """Error during embedding generation."""
    pass


class RetrievalError(RAGException):
    """Error during retrieval."""
    pass


class GenerationError(RAGException):
    """Error during LLM generation."""
    pass


class VectorStoreError(RAGException):
    """Error with vector store operations."""
    pass
