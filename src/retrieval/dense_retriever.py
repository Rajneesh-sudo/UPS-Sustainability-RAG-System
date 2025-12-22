"""Dense retrieval strategy using vector similarity.

Standard vector similarity search - baseline approach.
Implements Retriever protocol from core.interfaces.
"""

from typing import List, Dict, Optional, Any
from loguru import logger

from src.core.interfaces import Retriever, SearchResult, EmbeddingModel, VectorStore, RetrievalError


class DenseRetriever:
    """Dense retrieval using vector similarity search.
    
    This is the baseline retrieval strategy:
    1. Embed query using embedding model
    2. Search vector store for similar embeddings
    3. Return top-k results
    
    Implements Retriever protocol.
    """
    
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore
    ):
        """Initialize dense retriever.
        
        Args:
            embedding_model: Model to embed queries
            vector_store: Store to search for similar vectors
        """
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        logger.info(
            f"Initialized DenseRetriever with {embedding_model.__class__.__name__}"
        )
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Retrieve relevant documents using dense vector search.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            filters: Optional metadata filters (e.g., chunk_type, page)
            
        Returns:
            List of search results sorted by relevance (descending)
            
        Raises:
            RetrievalError: If retrieval fails
        """
        try:
            logger.debug(f"Dense retrieval for query: '{query[:50]}...'")
            
            # 1. Embed query
            query_vector = self.embedding_model.embed([query])[0]
            logger.debug(f"Query embedded to {query_vector.shape[0]}D vector")
            
            # 2. Search vector store
            results = self.vector_store.search(
                query_vector=query_vector,
                top_k=top_k,
                filters=filters
            )
            
            logger.info(f"Retrieved {len(results)} results")
            return results
            
        except Exception as e:
            raise RetrievalError(f"Dense retrieval failed: {e}") from e
