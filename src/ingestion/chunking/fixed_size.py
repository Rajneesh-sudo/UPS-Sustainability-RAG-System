"""Fixed-size chunking strategy.

Splits text into fixed-size chunks with overlap. Simple baseline strategy.
"""

from typing import List, Dict, Any

from src.core.interfaces import Chunk, ChunkMetadata


class FixedSizeChunking:
    """Fixed-size chunking with overlap.
    
    Baseline strategy: simple, predictable, good for experimentation.
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 50,
        by_tokens: bool = False,
    ):
        """Initialize fixed-size chunking.
        
        Args:
            chunk_size: Size of each chunk (characters or tokens)
            overlap: Overlap between chunks
            by_tokens: If True, chunk by tokens; else by characters
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.by_tokens = by_tokens
    
    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[Chunk]:
        """Chunk text into fixed-size pieces.
        
        Args:
            text: Text to chunk
            metadata: Document metadata (source_file, page, etc.)
            
        Returns:
            List of Chunk objects
        """
        if self.by_tokens:
            return self._chunk_by_tokens(text, metadata)
        else:
            return self._chunk_by_chars(text, metadata)
    
    def _chunk_by_chars(self, text: str, metadata: Dict[str, Any]) -> List[Chunk]:
        """Chunk by characters."""
        chunks = []
        start = 0
        chunk_idx = 0
        
        while start < len(text):
            # Extract chunk
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]
            
            # Create chunk object
            chunk_meta = ChunkMetadata(
                chunk_id=f"{metadata.get('source_file', 'doc')}_{metadata.get('page', 0)}_{chunk_idx}",
                source_file=metadata.get("source_file", ""),
                page=metadata.get("page", 0),
                chunk_type="text",
                chunking_strategy="fixed_size",
                char_count=len(chunk_text),
                token_count=len(chunk_text.split()),  # Rough estimate
                extra={"chunk_size": self.chunk_size, "overlap": self.overlap},
            )
            
            chunks.append(Chunk(text=chunk_text, metadata=chunk_meta))
            
            # Move to next chunk
            start += self.chunk_size - self.overlap
            chunk_idx += 1
        
        return chunks
    
    def _chunk_by_tokens(self, text: str, metadata: Dict[str, Any]) -> List[Chunk]:
        """Chunk by tokens (word-based approximation)."""
        words = text.split()
        chunks = []
        start = 0
        chunk_idx = 0
        
        while start < len(words):
            # Extract chunk
            end = min(start + self.chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)
            
            # Create chunk object
            chunk_meta = ChunkMetadata(
                chunk_id=f"{metadata.get('source_file', 'doc')}_{metadata.get('page', 0)}_{chunk_idx}",
                source_file=metadata.get("source_file", ""),
                page=metadata.get("page", 0),
                chunk_type="text",
                chunking_strategy="fixed_size_tokens",
                char_count=len(chunk_text),
                token_count=len(chunk_words),
                extra={"chunk_size": self.chunk_size, "overlap": self.overlap},
            )
            
            chunks.append(Chunk(text=chunk_text, metadata=chunk_meta))
            
            # Move to next chunk
            start += self.chunk_size - self.overlap
            chunk_idx += 1
        
        return chunks
