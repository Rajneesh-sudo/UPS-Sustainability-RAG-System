"""RAG Pipeline - orchestrates retrieval + generation.

Simple end-to-end pipeline: Query → Retrieve → Generate → Answer
"""

import time
from typing import List
from dataclasses import dataclass
from loguru import logger

from src.core.interfaces import Chunk
from src.generation.answer_generator import AnswerGenerator


@dataclass
class RAGResponse:
    """Complete RAG pipeline response."""
    question: str
    answer: str
    sources: List[Chunk]
    citations: List[str]
    retrieval_scores: List[float]
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float


class RAGPipeline:
    """End-to-end RAG: Query → Retrieve → Generate → Answer.
    
    Orchestrates retrieval (using best strategy from Phase 5) and
    generation (using LLM) into simple query() interface.
    """
    
    def __init__(
        self,
        retriever,  # Any retriever with retrieve() method
        generator: AnswerGenerator
    ):
        """Initialize pipeline.
        
        Args:
            retriever: Retrieval strategy (Dense, Hybrid, or Reranking)
            generator: Answer generator with LLM
        """
        self.retriever = retriever
        self.generator = generator
        logger.info("Initialized RAGPipeline")
    
    def query(
        self,
        question: str,
        top_k: int = 10,
        temperature: float = 0.3,
        max_tokens: int = 500
    ) -> RAGResponse:
        """Ask question, get grounded answer.
        
        Args:
            question: User question
            top_k: Number of chunks to retrieve
            temperature: LLM temperature
            max_tokens: Max tokens in answer
            
        Returns:
            RAGResponse with answer, sources, citations, timing
        """
        total_start = time.time()
        
        # Step 1: Retrieve relevant chunks
        logger.info(f"Query: {question[:80]}...")
        retrieval_start = time.time()
        
        try:
            results = self.retriever.retrieve(question, top_k=top_k)
            retrieval_time_ms = (time.time() - retrieval_start) * 1000
            
            logger.info(f"Retrieved {len(results)} chunks in {retrieval_time_ms:.0f}ms")
            
            # Step 2: Generate answer from context
            answer = self.generator.generate(
                query=question,
                context_chunks=[r.chunk for r in results],
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            total_time_ms = (time.time() - total_start) * 1000
            
            logger.info(f"Total time: {total_time_ms:.0f}ms (retrieval: {retrieval_time_ms:.0f}ms, generation: {answer.generation_time_ms:.0f}ms)")
            
            # Step 3: Return structured response
            return RAGResponse(
                question=question,
                answer=answer.text,
                sources=[r.chunk for r in results],
                citations=answer.citations,
                retrieval_scores=[r.score for r in results],
                retrieval_time_ms=retrieval_time_ms,
                generation_time_ms=answer.generation_time_ms,
                total_time_ms=total_time_ms
            )
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise
