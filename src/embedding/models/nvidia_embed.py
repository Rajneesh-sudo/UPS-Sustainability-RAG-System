"""NVIDIA NV-Embed-v2 embedding model.

MTEB Score: 72.31 (highest quality)
Dimensions: 4096
Use case: Production quality retrieval
"""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger

from src.core.interfaces import EmbeddingModel, EmbeddingError


class NVEmbedV2:
    """NVIDIA NV-Embed-v2 implementation using sentence-transformers.
    
    This is the highest quality embedding model on MTEB leaderboard (72.31 score).
    Suitable for production use where quality is critical.
    
    Implements EmbeddingModel protocol from core.interfaces.
    """
    
    def __init__(self, device: str = "cpu"):
        """Initialize NV-Embed-v2 model.
        
        Args:
            device: Device to run model on ("cpu" or "cuda")
        
        Raises:
            EmbeddingError: If model fails to load
        """
        try:
            logger.info(f"Loading NV-Embed-v2 on {device}")
            self.model = SentenceTransformer(
                "nvidia/NV-Embed-v2",
                device=device,
                trust_remote_code=True  # Required for NVIDIA custom code
            )
            self._embedding_dim = 4096
            logger.info("NV-Embed-v2 loaded successfully")
        except Exception as e:
            raise EmbeddingError(f"Failed to load NV-Embed-v2: {e}") from e
    
    @property
    def embedding_dim(self) -> int:
        """Dimension of embeddings (4096 for NV-Embed-v2)."""
        return self._embedding_dim
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            2D numpy array of shape (len(texts), 4096)
            
        Raises:
            EmbeddingError: If embedding generation fails
        """
        if not texts:
            return np.array([]).reshape(0, self._embedding_dim)
        
        try:
            logger.debug(f"Embedding {len(texts)} texts with NV-Embed-v2")
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=len(texts) > 100,
                batch_size=32
            )
            
            # Ensure correct shape
            if embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)
            
            logger.debug(f"Generated embeddings shape: {embeddings.shape}")
            return embeddings
            
        except Exception as e:
            raise EmbeddingError(f"Failed to generate embeddings: {e}") from e
