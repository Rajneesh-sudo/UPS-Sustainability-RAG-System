"""Test suite for core interfaces and protocols.

Following TDD principles: Write tests first to define expected behavior.
Following Meta's approach: Test behavior, not implementation.
"""

import pytest
import numpy as np
from typing import List, Dict, Any, Optional

from src.core import (
    Chunk,
    ChunkMetadata,
    DocumentMetadata,
    SearchResult,
    RAGResponse,
    ChunkingStrategy,
    EmbeddingModel,
    VectorStore,
    ChunkingError,
)


# ============================================================================
# Test Fixtures
# ============================================================================


@pytest.fixture
def sample_metadata() -> DocumentMetadata:
    """Sample document metadata for testing."""
    return DocumentMetadata(
        title="Test Document",
        filename="test.pdf",
        page_count=10,
        created_at="2024-12-20",
    )


@pytest.fixture
def sample_chunk() -> Chunk:
    """Sample chunk for testing."""
    return Chunk(
        text="This is a test chunk about carbon emissions.",
        metadata=ChunkMetadata(
            chunk_id="chunk_001",
            source_file="test.pdf",
            page=1,
            chunk_type="text",
            chunking_strategy="fixed",
            char_count=45,
            token_count=10,
        ),
    )


# ============================================================================
# Data Model Tests
# ============================================================================


class TestChunk:
    """Test Chunk data model."""
    
    def test_chunk_creation(self, sample_chunk):
        """Chunk should be created with valid data."""
        assert sample_chunk.text == "This is a test chunk about carbon emissions."
        assert sample_chunk.metadata.chunk_id == "chunk_001"
        assert sample_chunk.metadata.page == 1
    
    def test_chunk_metadata_validation(self):
        """Chunk metadata should validate types."""
        with pytest.raises(ValueError):
            ChunkMetadata(
                chunk_id="test",
                source_file="test.pdf",
                page="invalid",  # Should be int
                chunk_type="text",
                chunking_strategy="fixed",
                char_count=100,
                token_count=20,
            )


class TestRAGResponse:
    """Test RAGResponse data model."""
    
    def test_response_with_sources(self, sample_chunk):
        """RAGResponse should contain answer and sources."""
        result = SearchResult(chunk=sample_chunk, score=0.95, rank=1)
        response = RAGResponse(
            answer="Carbon emissions have decreased by 20%.",
            sources=[result],
        )
        
        assert response.answer is not None
        assert len(response.sources) == 1
        assert response.sources[0].score == 0.95
        assert response.error is None
    
    def test_response_with_error(self):
        """RAGResponse should handle error state."""
        response = RAGResponse(
            answer="",
            sources=[],
            error="Retrieval failed",
        )
        
        assert response.error == "Retrieval failed"


# ============================================================================
# Protocol Tests (Interfaces)
# ============================================================================


class TestChunkingStrategyProtocol:
    """Test ChunkingStrategy protocol compliance."""
    
    def test_protocol_methods_exist(self):
        """ChunkingStrategy implementations must have chunk method."""
        
        # Mock implementation for testing
        class MockChunker:
            def chunk(self, text: str, metadata: DocumentMetadata) -> List[Chunk]:
                return [
                    Chunk(
                        text=text,
                        metadata=ChunkMetadata(
                            chunk_id="1",
                            source_file=metadata.filename,
                            page=1,
                            chunk_type="text",
                            chunking_strategy="mock",
                            char_count=len(text),
                            token_count=len(text.split()),
                        ),
                    )
                ]
        
        chunker = MockChunker()
        doc_meta = DocumentMetadata(
            title="Test",
            filename="test.pdf",
            page_count=1,
            created_at="2024-12-20",
        )
        
        # Should work as ChunkingStrategy
        result = chunker.chunk("test text", doc_meta)
        assert len(result) == 1
        assert isinstance(result[0], Chunk)


class TestEmbeddingModelProtocol:
    """Test EmbeddingModel protocol compliance."""
    
    def test_protocol_methods_exist(self):
        """EmbeddingModel implementations must have embed method and embedding_dim property."""
        
        class MockEmbedder:
            def embed(self, texts: List[str]) -> np.ndarray:
                return np.random.rand(len(texts), 384)
            
            @property
            def embedding_dim(self) -> int:
                return 384
        
        embedder = MockEmbedder()
        
        # Should work as EmbeddingModel
        vectors = embedder.embed(["test1", "test2"])
        assert vectors.shape == (2, 384)
        assert embedder.embedding_dim == 384


class TestVectorStoreProtocol:
    """Test VectorStore protocol compliance."""
    
    def test_protocol_methods_exist(self, sample_chunk):
        """VectorStore implementations must have insert and search methods."""
        
        class MockVectorStore:
            def __init__(self):
                self.data = []
            
            def insert(self, vectors: np.ndarray, chunks: List[Chunk]) -> None:
                for vec, chunk in zip(vectors, chunks):
                    self.data.append((vec, chunk))
            
            def search(
                self,
                query_vector: np.ndarray,
                top_k: int = 5,
                filters: Optional[Dict[str, Any]] = None,
            ) -> List[SearchResult]:
                return [
                    SearchResult(chunk=sample_chunk, score=0.9, rank=1)
                ]
        
        store = MockVectorStore()
        
        # Test insert
        vectors = np.random.rand(1, 384)
        store.insert(vectors, [sample_chunk])
        
        # Test search
        results = store.search(np.random.rand(384), top_k=5)
        assert len(results) == 1
        assert isinstance(results[0], SearchResult)


# ============================================================================
# Integration Tests
# ============================================================================


class TestProtocolInteroperability:
    """Test that protocols work together correctly."""
    
    def test_chunking_to_embedding_to_storage(self, sample_metadata):
        """Test full pipeline: chunk → embed → store."""
        
        # Mock implementations
        class SimpleChunker:
            def chunk(self, text: str, metadata: DocumentMetadata) -> List[Chunk]:
                words = text.split()
                return [
                    Chunk(
                        text=" ".join(words[:5]),
                        metadata=ChunkMetadata(
                            chunk_id="1",
                            source_file=metadata.filename,
                            page=1,
                            chunk_type="text",
                            chunking_strategy="simple",
                            char_count=len(" ".join(words[:5])),
                            token_count=5,
                        ),
                    )
                ]
        
        class SimpleEmbedder:
            def embed(self, texts: List[str]) -> np.ndarray:
                return np.random.rand(len(texts), 384)
            
            @property
            def embedding_dim(self) -> int:
                return 384
        
        class SimpleStore:
            def __init__(self):
                self.data = []
            
            def insert(self, vectors: np.ndarray, chunks: List[Chunk]) -> None:
                for vec, chunk in zip(vectors, chunks):
                    self.data.append((vec, chunk))
            
            def search(
                self,
                query_vector: np.ndarray,
                top_k: int = 5,
                filters: Optional[Dict[str, Any]] = None,
            ) -> List[SearchResult]:
                return []
        
        # Pipeline
        chunker = SimpleChunker()
        embedder = SimpleEmbedder()
        store = SimpleStore()
        
        # Process
        text = "This is a test document about carbon emissions and sustainability."
        chunks = chunker.chunk(text, sample_metadata)
        assert len(chunks) == 1
        
        texts = [chunk.text for chunk in chunks]
        vectors = embedder.embed(texts)
        assert vectors.shape == (1, 384)
        
        store.insert(vectors, chunks)
        assert len(store.data) == 1
