"""all-MiniLM-L6-v2 embedding model.

MTEB Score: 58.80
Dimensions: 384
Use case: Baseline, very fast retrieval, resource-constrained environments
"""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger

from src.core.interfaces import EmbeddingError


class MiniLM:
    """all-MiniLM-L6-v2 embedding model.
    
    Advantages:
    - Very fast (smallest model)
    - Tiny dimension (384) = fastest search and lowest memory  
    - Good baseline for comparison
    - Widely used reference model
    
    Implements EmbeddingModel protocol.
    """
    
    def __init__(self, device: str = "cpu"):
        """Initialize all-MiniLM-L6-v2 model.
        
        Args:
            device: Device to run model on ("cpu" or "cuda")
        
        Raises:
            EmbeddingError: If model fails to load
        """
        try:
            logger.info(f"Loading all-MiniLM-L6-v2 on {device}")
            self.model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device=device
            )
            self._embedding_dim = 384
            logger.info("all-MiniLM-L6-v2 loaded successfully")
        except Exception as e:
            raise EmbeddingError(f"Failed to load MiniLM: {e}") from e
    
    @property
    def embedding_dim(self) -> int:
        """Dimension of embeddings (384 for MiniLM)."""
        return self._embedding_dim
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            2D numpy array of shape (len(texts), 384)
            
        Raises:
            EmbeddingError: If embedding generation fails
        """
        if not texts:
            return np.array([]).reshape(0, self._embedding_dim)
        
        try:
            logger.debug(f"Embedding {len(texts)} texts with MiniLM")
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=len(texts) > 100,
                batch_size=32
            )
            
            if embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)
            
            logger.debug(f"Generated embeddings shape: {embeddings.shape}")
            return embeddings
            
        except Exception as e:
            raise EmbeddingError(f"Failed to generate embeddings: {e}") from e
