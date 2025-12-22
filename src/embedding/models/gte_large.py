"""GTE-Large embedding model.

Wraps thenlPer/gte-large for sentence embeddings.
Lightweight high-quality model from Alibaba DAMO Academy.
"""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger

from src.core.interfaces import EmbeddingModel


class GTELarge:
    """GTE-Large embedding model.
    
    Model: Alibaba-NLP/gte-large-en-v1.5
    - MTEB Score: ~65
    - Dimensions: 1024
    - Size: ~670MB
    - Context: 512 tokens
    - Use case: High quality, lightweight
    """
    
    def __init__(self, device: str = "cpu"):
        """Initialize GTE-Large model.
        
        Args:
            device: Device to run on ('cpu' or 'cuda')
        """
        logger.info(f"Loading GTE-Large on {device}")
        self.model = SentenceTransformer(
            "Alibaba-NLP/gte-large-en-v1.5",
            device=device,
            trust_remote_code=True
        )
        self.embedding_dim = 1024
        logger.info("GTE-Large loaded successfully")
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed texts into vectors.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            2D numpy array of embeddings (N, 1024)
        """
        if not texts:
            return np.array([]).reshape(0, self.embedding_dim)
        
        logger.debug(f"Embedding {len(texts)} texts with GTE-Large")
        
        # Batch encoding with progress bar
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True,  # Normalize for better similarity
            convert_to_numpy=True
        )
        
        logger.debug(f"Generated embeddings shape: {embeddings.shape}")
        return embeddings
