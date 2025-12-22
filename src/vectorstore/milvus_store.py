"""Milvus Lite vector store implementation.

Uses Milvus Lite (embedded version) for lightweight vector storage.
Implements VectorStore protocol from core.interfaces.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
from pymilvus import MilvusClient, DataType
from loguru import logger

from src.core.interfaces import VectorStore, SearchResult, Chunk, VectorStoreError


class MilvusLiteStore:
    """Milvus Lite implementation of VectorStore protocol.
    
    Features:
    - Local file-based storage (no server required)
    - Metadata filtering for table-aware retrieval
    - Batch operations for efficiency
    - COSINE similarity metric
    
    Implements VectorStore protocol from core.interfaces.
    """
    
    def __init__(
        self,
        db_path: str = "data/milvus_lite.db",
        collection_name: str = "ups_chunks",
        embedding_dim: int = 384
    ):
        """Initialize Milvus Lite store.
        
        Args:
            db_path: Path to local database file
            collection_name: Name of collection to create
            embedding_dim: Dimension of embeddings to store
            
        Raises:
            VectorStoreError: If initialization fails
        """
        try:
            # Create data directory if needed
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Initializing Milvus Lite at {db_path}")
            self.client = MilvusClient(db_path)
            self.collection_name = collection_name
            self.embedding_dim = embedding_dim
            
            self._setup_collection()
            logger.info(f"Milvus Lite initialized with collection: {collection_name}")
            
        except Exception as e:
            raise VectorStoreError(f"Failed to initialize Milvus Lite: {e}") from e
    
    def _setup_collection(self):
        """Create collection with schema if it doesn't exist."""
        try:
            # Only create if doesn't exist
            if self.client.has_collection(self.collection_name):
                logger.info(f"Collection {self.collection_name} already exists, using it")
                return
            
            # Create schema
            schema = MilvusClient.create_schema(
                auto_id=False,
                enable_dynamic_field=True  # Allow extra metadata
            )
            
            # Add fields
            schema.add_field(
                field_name="chunk_id",
                datatype=DataType.VARCHAR,
                is_primary=True,
                max_length=100
            )
            schema.add_field(
                field_name="embedding",
                datatype=DataType.FLOAT_VECTOR,
                dim=self.embedding_dim
            )
            schema.add_field(
                field_name="text",
                datatype=DataType.VARCHAR,
                max_length=65535  # Max for VARCHAR
            )
            schema.add_field(
                field_name="page",
                datatype=DataType.INT64
            )
            schema.add_field(
                field_name="chunk_type",
                datatype=DataType.VARCHAR,
                max_length=50
            )
            
            # Create collection
            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema
            )
            
            # Create index for vector search
            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="embedding",
                index_type="IVF_FLAT",
                metric_type="COSINE",
                params={"nlist": 128}
            )
            
            self.client.create_index(
                collection_name=self.collection_name,
                index_params=index_params
            )
            
            logger.info(f"Created collection with {self.embedding_dim}D vectors")
            
        except Exception as e:
            raise VectorStoreError(f"Failed to setup collection: {e}") from e
    
    def insert(
        self,
        vectors: np.ndarray,
        chunks: List[Chunk]
    ) -> None:
        """Insert vectors and their associated chunks.
        
        Args:
            vectors: 2D array of embeddings (N, embedding_dim)
            chunks: Corresponding chunks (length N)
            
        Raises:
            VectorStoreError: If insertion fails
        """
        if len(vectors) != len(chunks):
            raise VectorStoreError(
                f"Mismatch: {len(vectors)} vectors but {len(chunks)} chunks"
            )
        
        if vectors.shape[1] != self.embedding_dim:
            raise VectorStoreError(
                f"Wrong embedding dim: expected {self.embedding_dim}, got {vectors.shape[1]}"
            )
        
        try:
            # Prepare data
            data = []
            for i, (vector, chunk) in enumerate(zip(vectors, chunks)):
                data.append({
                    "chunk_id": chunk.metadata.chunk_id,
                    "embedding": vector.tolist(),
                    "text": chunk.text,
                    "page": chunk.metadata.page,
                    "chunk_type": chunk.metadata.chunk_type
                })
            
            # Insert batch
            self.client.insert(
                collection_name=self.collection_name,
                data=data
            )
            
            logger.info(f"Inserted {len(data)} vectors into {self.collection_name}")
            
        except Exception as e:
            raise VectorStoreError(f"Failed to insert vectors: {e}") from e
    
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search for similar vectors.
        
        Args:
            query_vector: Query embedding (1D array of size embedding_dim)
            top_k: Number of results to return
            filters: Optional metadata filters
                - chunk_type: Filter by chunk type (e.g., "table")
                - page: Filter by specific page number
            
        Returns:
            List of search results sorted by score (descending)
            
        Raises:
            VectorStoreError: If search fails
        """
        if query_vector.shape[0] != self.embedding_dim:
            raise VectorStoreError(
                f"Wrong query dim: expected {self.embedding_dim}, got {query_vector.shape[0]}"
            )
        
        try:
            # Build filter expression
            filter_expr = self._build_filter_expression(filters)
            
            # Search
            results = self.client.search(
                collection_name=self.collection_name,
                data=[query_vector.tolist()],
                filter=filter_expr,
                limit=top_k,
                output_fields=["chunk_id", "text", "page", "chunk_type"]
            )
            
            # Convert to SearchResult objects
            search_results = []
            for rank, hit in enumerate(results[0]):  # results[0] = first query
                chunk = Chunk(
                    text=hit["entity"]["text"],
                    metadata={
                        "chunk_id": hit["entity"]["chunk_id"],
                        "page": hit["entity"]["page"],
                        "chunk_type": hit["entity"]["chunk_type"],
                        "source_file": "ups_gri_report.pdf",  # Default
                        "chunking_strategy": "recursive",
                        "char_count": len(hit["entity"]["text"]),
                        "token_count": -1
                    }
                )
                
                search_results.append(
                    SearchResult(
                        chunk=chunk,
                        score=float(hit["distance"]),  # COSINE similarity
                        rank=rank + 1
                    )
                )
            
            logger.debug(f"Search returned {len(search_results)} results")
            return search_results
            
        except Exception as e:
            raise VectorStoreError(f"Search failed: {e}") from e
    
    def _build_filter_expression(
        self,
        filters: Optional[Dict[str, Any]]
    ) -> Optional[str]:
        """Build Milvus filter expression from dict.
        
        Args:
            filters: Filter dictionary
            
        Returns:
            Filter expression string or None
        """
        if not filters:
            return None
        
        expressions = []
        
        if "chunk_type" in filters:
            expressions.append(f'chunk_type == "{filters["chunk_type"]}"')
        
        if "page" in filters:
            expressions.append(f'page == {filters["page"]}')
        
        if not expressions:
            return None
        
        # Combine with AND
        return " && ".join(expressions)
    
    def delete(self, chunk_ids: List[str]) -> None:
        """Delete chunks by IDs.
        
        Args:
            chunk_ids: List of chunk IDs to delete
            
        Raises:
            VectorStoreError: If deletion fails
        """
        try:
            self.client.delete(
                collection_name=self.collection_name,
                filter=f"chunk_id in {chunk_ids}"
            )
            logger.info(f"Deleted {len(chunk_ids)} chunks")
        except Exception as e:
            raise VectorStoreError(f"Delete failed: {e}") from e
    
    def count(self) -> int:
        """Get total number of vectors in store.
        
        Returns:
            Number of vectors
        """
        try:
            stats = self.client.get_collection_stats(self.collection_name)
            return stats["row_count"]
        except Exception as e:
            logger.warning(f"Failed to get count: {e}")
            return 0
