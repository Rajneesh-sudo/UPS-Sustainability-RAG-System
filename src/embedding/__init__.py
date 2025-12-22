"""Embedding models package.

Implements EmbeddingModel protocol from core.interfaces for multiple models.
All models use sentence-transformers for consistency and efficiency.
"""

from src.embedding.models.nvidia_embed import NVEmbedV2
from src.embedding.models.qwen_embed import QwenEmbed
from src.embedding.models.bge_m3 import BGEM3
from src.embedding.models.minilm import MiniLM

__all__ = [
    "NVEmbedV2",
    "QwenEmbed",
    "BGEM3",
    "MiniLM",
]
