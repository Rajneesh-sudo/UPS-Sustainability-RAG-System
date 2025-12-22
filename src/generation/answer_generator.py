"""Answer generator using LLM.

Simple implementation - takes context + question, returns answer with citations.
"""

import re
import time
from typing import List
from dataclasses import dataclass
from loguru import logger

from src.core.interfaces import Chunk, BaseLLM
from src.generation.prompts import build_rag_prompt


@dataclass
class GeneratedAnswer:
    """LLM-generated answer with metadata."""
    text: str
    citations: List[str]  # Chunk IDs referenced
    model: str
    generation_time_ms: float


class AnswerGenerator:
    """Generate grounded answers from retrieved context.
    
    Uses LLM to generate answers that cite sources and stay grounded.
    """
    
    def __init__(self, llm: BaseLLM, model_name: str = "gemma2:2b"):
        """Initialize generator.
        
        Args:
            llm: LLM provider (Ollama, Claude, etc.)
            model_name: Model to use for generation
        """
        self.llm = llm
        self.model_name = model_name
        logger.info(f"Initialized AnswerGenerator with {model_name}")
    
    def generate(
        self,
        query: str,
        context_chunks: List[Chunk],
        temperature: float = 0.3,
        max_tokens: int = 500
    ) -> GeneratedAnswer:
        """Generate answer from context.
        
        Args:
            query: User question
            context_chunks: Retrieved chunks
            temperature: LLM temperature (lower = more focused)
            max_tokens: Max tokens in response
            
        Returns:
            GeneratedAnswer with text and citations
        """
        if not context_chunks:
            logger.warning("No context chunks provided")
            return GeneratedAnswer(
                text="I don't have any relevant information to answer this question.",
                citations=[],
                model=self.model_name,
                generation_time_ms=0.0
            )
        
        # Build prompt
        prompt = build_rag_prompt(query, context_chunks)
        
        # Combine system and user prompts for Ollama
        # OllamaLLM uses context parameter, not system_prompt
        full_prompt = f"{prompt['system']}\n\n{prompt['user']}"
        
        # Generate
        logger.debug(f"Generating answer for: {query[:50]}...")
        start_time = time.time()
        
        try:
            response = self.llm.generate(
                prompt=full_prompt,
                context=None,  # Context already in prompt
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            elapsed_ms = (time.time() - start_time) * 1000
            
            # Extract citations
            citations = self._extract_citations(response)
            
            logger.info(f"Generated answer in {elapsed_ms:.0f}ms with {len(citations)} citations")
            
            return GeneratedAnswer(
                text=response,
                citations=citations,
                model=self.model_name,
                generation_time_ms=elapsed_ms
            )
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return GeneratedAnswer(
                text=f"Error generating answer: {str(e)}",
                citations=[],
                model=self.model_name,
                generation_time_ms=(time.time() - start_time) * 1000
            )
    
    def _extract_citations(self, text: str) -> List[str]:
        """Extract chunk IDs from citations like [page_X_chunk_Y].
        
        Args:
            text: Generated answer text
            
        Returns:
            List of cited chunk IDs
        """
        # Pattern: [page_X_chunk_Y]
        pattern = r'\[page_\d+_chunk_\d+\]'
        matches = re.findall(pattern, text)
        
        # Clean up - remove brackets
        citations = [m.strip('[]') for m in matches]
        
        return list(set(citations))  # Unique citations only
