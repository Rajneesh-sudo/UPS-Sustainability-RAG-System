"""Recursive chunking strategy.

Splits text hierarchically: paragraphs → sentences → words.
Preserves document structure better than fixed-size.
"""

import re
from typing import List, Dict, Any

from src.core.interfaces import Chunk, ChunkMetadata


class RecursiveChunking:
    """Recursive text chunking respecting document structure.
    
    Tries to split on natural boundaries:
    1. Double newlines (paragraphs)
    2. Single newlines  
    3. Sentences (periods)
    4. Words (spaces)
    """
    
    def __init__(
        self,
        max_chunk_size: int = 512,
        overlap: int = 50,
    ):
        """Initialize recursive chunking.
        
        Args:
            max_chunk_size: Maximum chunk size in characters
            overlap: Overlap between chunks
        """
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap
        
        # Split separators in priority order
        self.separators = ["\n\n", "\n", ". ", " ", ""]
    
    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[Chunk]:
        """Chunk text recursively.
        
        Args:
            text: Text to chunk
            metadata: Document metadata
            
        Returns:
            List of Chunk objects
        """
        chunks = self._recursive_split(text, 0)
        
        # Convert to Chunk objects
        result = []
        for idx, chunk_text in enumerate(chunks):
            chunk_meta = ChunkMetadata(
                chunk_id=f"{metadata.get('source_file', 'doc')}_{metadata.get('page', 0)}_{idx}",
                source_file=metadata.get("source_file", ""),
                page=metadata.get("page", 0),
                chunk_type="text",
                chunking_strategy="recursive",
                char_count=len(chunk_text),
                token_count=len(chunk_text.split()),
                extra={"max_size": self.max_chunk_size},
            )
            
            result.append(Chunk(text=chunk_text, metadata=chunk_meta))
        
        return result
    
    def _recursive_split(self, text: str, separator_idx: int) -> List[str]:
        """Recursively split text using separators.
        
        Args:
            text: Text to split
            separator_idx: Index in separators list
            
        Returns:
            List of text chunks
        """
        if len(text) <= self.max_chunk_size:
            return [text] if text else []
        
        if separator_idx >= len(self.separators):
            # No more separators, force split
            chunks = []
            for i in range(0, len(text), self.max_chunk_size - self.overlap):
                chunks.append(text[i:i + self.max_chunk_size])
            return chunks
        
        separator = self.separators[separator_idx]
        
        # Split by current separator
        parts = text.split(separator) if separator else list(text)
        
        # Combine parts into chunks
        chunks = []
        current_chunk = ""
        
        for part in parts:
            # Try adding part to current chunk
            test_chunk = current_chunk + (separator if current_chunk else "") + part
            
            if len(test_chunk) <= self.max_chunk_size:
                current_chunk = test_chunk
            else:
                # Current chunk is full
                if current_chunk:
                    chunks.append(current_chunk)
                
                # If part itself is too large, recursively split it
                if len(part) > self.max_chunk_size:
                    sub_chunks = self._recursive_split(part, separator_idx + 1)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = part
        
        # Add remaining chunk
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
