"""Multilingual E5 Large embedding model.

Wraps intfloat/multilingual-e5-large for sentence embeddings.
Good balance of quality, speed, and multilingual support.
"""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger

from src.core.interfaces import EmbeddingModel


class E5Large:
    """Multilingual E5 Large embedding model.
    
    Model: int float/multilingual-e5-large
    - MTEB Score: ~64
    - Dimensions: 1024
    - Context: 512 tokens
    - Multilingual: 100+ languages
    - Use case: Production, multilingual
    """
    
    def __init__(self, device: str = "cpu"):
        """Initialize E5 Large model.
        
        Args:
            device: Device to run on ('cpu' or 'cuda')
        """
        logger.info(f"Loading multilingual-e5-large on {device}")
        self.model = SentenceTransformer(
            "intfloat/multilingual-e5-large",
            device=device
        )
        self.embedding_dim = 1024
        logger.info("multilingual-e5-large loaded successfully")
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed texts into vectors.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            2D numpy array of embeddings (N, 1024)
        """
        if not texts:
            return np.array([]).reshape(0, self.embedding_dim)
        
        logger.debug(f"Embedding {len(texts)} texts with E5 Large")
        
        # E5 models need "query: " or "passage: " prefix for best results
        # For retrieval: prefix queries with "query: " and docs with "passage: "
        # Since we're embedding both, we'll use "passage: " (more general)
        prefixed_texts = [f"passage: {text}" for text in texts]
        
        # Batch encoding with progress bar
        embeddings = self.model.encode(
            prefixed_texts,
            batch_size=32,  # Standard batch size
            show_progress_bar=True,
            normalize_embeddings=True,  # E5 models benefit from normalization
            convert_to_numpy=True
        )
        
        logger.debug(f"Generated embeddings shape: {embeddings.shape}")
        return embeddings
