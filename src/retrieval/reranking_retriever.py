"""Reranking retrieval with cross-encoder for high accuracy.

Two-stage approach: fast initial retrieval → accurate reranking.
Implements Retriever protocol from core.interfaces.
"""

from typing import List, Dict, Optional, Any
from sentence_transformers import CrossEncoder
from loguru import logger

from src.core.interfaces import (
    Retriever,
    SearchResult,
    RetrievalError
)


class RerankingRetriever:
    """Two-stage retrieval with cross-encoder reranking.
    
    Strategy:
    1. Initial retrieval: Fast bi-encoder model (gets candidates)
    2. Reranking: Expensive but accurate cross-encoder (reranks top candidates)
    
    Best quality but slower than dense/hybrid.
    
    Implements Retriever protocol.
    """
    
    def __init__(
        self,
        base_retriever: Retriever,
        rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        rerank_top_k: int = 3
    ):
        """Initialize reranking retriever.
        
        Args:
            base_retriever: Initial retriever (dense or hybrid)
            rerank_model: Cross-encoder model for reranking
            rerank_top_k: Multiplier for initial retrieval (get more candidates)
        """
        self.base_retriever = base_retriever
        self.rerank_top_k = rerank_top_k
        
        logger.info(f"Loading cross-encoder: {rerank_model}")
        self.reranker = CrossEncoder(rerank_model)
        
        logger.info(f"Initialized RerankingRetriever with {rerank_top_k}x oversampling")
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Retrieve with two-stage reranking.
        
        Args:
            query: Search query string
            top_k: Final number of results to return
            filters: Optional metadata filters
            
        Returns:
            List of reranked search results sorted by score (descending)
            
        Raises:
            RetrievalError: If retrieval fails
        """
        try:
            logger.debug(f"Reranking retrieval for query: '{query[:50]}...'")
            
            # Stage 1: Initial retrieval (get more candidates)
            candidates = self.base_retriever.retrieve(
                query=query,
                top_k=top_k * self.rerank_top_k,  # Oversample
                filters=filters
            )
            
            if not candidates:
                logger.warning("No candidates from initial retrieval")
                return []
            
            logger.debug(f"Got {len(candidates)} candidates for reranking")
            
            # Stage 2: Rerank with cross-encoder
            pairs = [[query, result.chunk.text] for result in candidates]
            rerank_scores = self.reranker.predict(pairs)
            
            # Update scores
            for result, score in zip(candidates, rerank_scores):
                result.score = float(score)
            
            # Sort by new scores and take top-k
            reranked = sorted(
                candidates,
                key=lambda x: x.score,
                reverse=True
            )[:top_k]
            
            # Update ranks
            for rank, result in enumerate(reranked, 1):
                result.rank = rank
            
            logger.info(f"Reranked to {len(reranked)} final results")
            return reranked
            
        except Exception as e:
            raise RetrievalError(f"Reranking retrieval failed: {e}") from e
