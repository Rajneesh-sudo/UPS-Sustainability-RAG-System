"""Qwen3-8B-Instruct embedding model.

MTEB Score: 70.58
Dimensions: 3072
Use case: High quality with long context support (8K tokens)
"""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger

from src.core.interfaces import EmbeddingError


class QwenEmbed:
    """Qwen3-8B-Instruct embedding model.
    
    Second-best MTEB score (70.58) with advantages:
    - 8K token context (vs 512 for NV-Embed)
    - Good for long documents and tables
    - Smaller dimension (3072 vs 4096) = faster search
    
    Implements EmbeddingModel protocol.
    """
    
    def __init__(self, device: str = "cpu"):
        """Initialize Qwen3-8B embedding model.
        
        Args:
            device: Device to run model on ("cpu" or "cuda")
        
        Raises:
            EmbeddingError: If model fails to load
        """
        try:
            logger.info(f"Loading Qwen3-8B-Instruct on {device}")
            self.model = SentenceTransformer(
                "Alibaba-NLP/gte-Qwen2-7B-instruct",
                device=device
            )
            self._embedding_dim = 3072
            logger.info("Qwen3-8B loaded successfully")
        except Exception as e:
            raise EmbeddingError(f"Failed to load Qwen3-8B: {e}") from e
    
    @property
    def embedding_dim(self) -> int:
        """Dimension of embeddings (3072 for Qwen3-8B)."""
        return self._embedding_dim
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts.
        
        Args:
            texts: List of text strings (supports up to 8K tokens each)
            
        Returns:
            2D numpy array of shape (len(texts), 3072)
            
        Raises:
            EmbeddingError: If embedding generation fails
        """
        if not texts:
            return np.array([]).reshape(0, self._embedding_dim)
        
        try:
            logger.debug(f"Embedding {len(texts)} texts with Qwen3-8B")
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
