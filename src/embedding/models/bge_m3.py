"""BGE-M3 multilingual embedding model.

MTEB Score: 59.56
Dimensions: 1024
Use case: Multilingual support, fast retrieval
"""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger

from src.core.interfaces import EmbeddingError


class BGEM3:
    """BGE-M3 multilingual embedding model.
    
    Advantages:
    - Multilingual support (100+ languages)
    - Smaller dimension (1024) = fastest search
    - Good balance of quality and speed
    
    Implements EmbeddingModel protocol.
    """
    
    def __init__(self, device: str = "cpu"):
        """Initialize BGE-M3 model.
        
        Args:
            device: Device to run model on ("cpu" or "cuda")
        
        Raises:
            EmbeddingError: If model fails to load
        """
        try:
            logger.info(f"Loading BGE-M3 on {device}")
            self.model = SentenceTransformer(
                "BAAI/bge-m3",
                device=device
            )
            self._embedding_dim = 1024
            logger.info("BGE-M3 loaded successfully")
        except Exception as e:
            raise EmbeddingError(f"Failed to load BGE-M3: {e}") from e
    
    @property
    def embedding_dim(self) -> int:
        """Dimension of embeddings (1024 for BGE-M3)."""
        return self._embedding_dim
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts.
        
        Args:
            texts: List of text strings (multilingual supported)
            
        Returns:
            2D numpy array of shape (len(texts), 1024)
            
        Raises:
            EmbeddingError: If embedding generation fails
        """
        if not texts:
            return np.array([]).reshape(0, self._embedding_dim)
        
        try:
            logger.debug(f"Embedding {len(texts)} texts with BGE-M3")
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
