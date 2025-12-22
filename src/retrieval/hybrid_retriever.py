"""Hybrid retrieval combining dense (vector) and sparse (BM25) methods.

Implements Retriever protocol from core.interfaces.
"""

from typing import List, Dict, Optional, Any
import numpy as np
from rank_bm25 import BM25Okapi
from loguru import logger

from src.core.interfaces import (
    Retriever,
    SearchResult,
    EmbeddingModel,
    VectorStore,
    Chunk,
    RetrievalError
)


class HybridRetriever:
    """Hybrid retrieval combining dense and sparse methods.
    
    Strategy:
    1. Dense: Vector similarity (semantic understanding)
    2. Sparse: BM25 (keyword/lexical matching)
    3. Fusion: Reciprocal Rank Fusion (RRF) to combine scores
    
    Best of both worlds - captures both semantic and lexical relevance.
    
    Implements Retriever protocol.
    """
    
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        chunks: List[Chunk],
        alpha: float = 0.5
    ):
        """Initialize hybrid retriever.
        
        Args:
            embedding_model: Model to embed queries
            vector_store: Vector store for dense retrieval
            chunks: All chunks for BM25 index
            alpha: Weight for dense vs BM25 (0=BM25 only, 1=dense only)
        """
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.alpha = alpha
        
        # Build BM25 index
        logger.info("Building BM25 index from chunks")
        tokenized_chunks = [chunk.text.lower().split() for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_chunks)
        self.chunks = chunks
        
        logger.info(
            f"Initialized HybridRetriever with {len(chunks)} chunks (alpha={alpha})"
        )
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Retrieve using hybrid approach (dense + BM25).
        
        Args:
            query: Search query string
            top_k: Number of results to return
            filters: Optional metadata filters
            
        Returns:
            List of search results sorted by fused score (descending)
            
        Raises:
            RetrievalError: If retrieval fails
        """
        try:
            logger.debug(f"Hybrid retrieval for query: '{query[:50]}...'")
            
            # 1. Dense retrieval
            query_vector = self.embedding_model.embed([query])[0]
            dense_results = self.vector_store.search(
                query_vector=query_vector,
                top_k=top_k * 3,  # Get more candidates
                filters=filters
            )
            
            # 2. BM25 retrieval
            tokenized_query = query.lower().split()
            bm25_scores = self.bm25.get_scores(tokenized_query)
            
            # Get top BM25 indices
            top_bm25_indices = np.argsort(bm25_scores)[-top_k*3:][::-1]
            
            # 3. Reciprocal Rank Fusion (RRF)
            fused_scores = self._reciprocal_rank_fusion(
                dense_results=dense_results,
                bm25_indices=top_bm25_indices,
                bm25_scores=bm25_scores
            )
            
            # 4. Sort by fused score and return top-k
            sorted_results = sorted(
                fused_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )[:top_k]
            
            # 5. Convert back to SearchResult objects
            final_results = []
            for rank, (chunk_id, score) in enumerate(sorted_results, 1):
                # Find the chunk
                chunk = next(
                    (r.chunk for r in dense_results if r.chunk.metadata.chunk_id == chunk_id),
                    None
                )
                if chunk is None:
                    # Chunk from BM25 only
                    idx = int(chunk_id.split("_")[-1]) if "_" in chunk_id else 0
                    chunk = self.chunks[idx] if idx < len(self.chunks) else None
                
                if chunk:
                    final_results.append(
                        SearchResult(chunk=chunk, score=float(score), rank=rank)
                    )
            
            logger.info(f"Hybrid retrieval returned {len(final_results)} results")
            return final_results
            
        except Exception as e:
            raise RetrievalError(f"Hybrid retrieval failed: {e}") from e
    
    def _reciprocal_rank_fusion(
        self,
        dense_results: List[SearchResult],
        bm25_indices: np.ndarray,
        bm25_scores: np.ndarray,
        k: int = 60
    ) -> Dict[str, float]:
        """Combine dense and BM25 scores using Reciprocal Rank Fusion.
        
        RRF formula: score = sum(1 / (k + rank_i))
        
        Args:
            dense_results: Results from dense retrieval
            bm25_indices: Top BM25 result indices
            bm25_scores: All BM25 scores
            k: RRF constant (default 60)
            
        Returns:
            Dict mapping chunk_id to fused score
        """
        fused_scores = {}
        
        # Add dense scores
        for rank, result in enumerate(dense_results, 1):
            chunk_id = result.chunk.metadata.chunk_id
            dense_score = 1 / (k + rank)
            fused_scores[chunk_id] = self.alpha * dense_score
        
        # Add BM25 scores
        for rank, idx in enumerate(bm25_indices, 1):
            chunk_id = self.chunks[idx].metadata.chunk_id
            bm25_score = 1 / (k + rank)
            
            if chunk_id in fused_scores:
                fused_scores[chunk_id] += (1 - self.alpha) * bm25_score
            else:
                fused_scores[chunk_id] = (1 - self.alpha) * bm25_score
        
        return fused_scores
