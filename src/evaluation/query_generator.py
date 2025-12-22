"""LLM-based synthetic query generator for golden dataset creation.

Uses BaseLLM abstraction to generate diverse, high-quality evaluation queries
from document chunks with proper validation and quality control.

Following SOLID principles:
- Dependency Inversion: Depends on BaseLLM abstraction, not concrete OpenAI
- Open/Closed: Can work with any BaseLLM implementation
"""

from typing import List, Dict, Any, Optional
import json
from pathlib import Path

from loguru import logger

from src.core.interfaces import BaseLLM
from src.evaluation.golden_dataset import (
    GoldenDatasetEntry,
    QueryType,
    Difficulty,
)


class QueryGenerationPrompt:
    """Prompts for LLM query generation."""
    
    SYSTEM_PROMPT = """You are an expert at creating evaluation queries for RAG systems.
Your task is to generate diverse, high-quality questions from document chunks.

Guidelines:
1. Create natural, realistic questions users would actually ask
2. Ensure answers are grounded in the provided text
3. Vary query types: factual, numerical, comparative, multi-hop
4. Include both simple and complex questions
5. For tables, create questions that require understanding table data
6. Provide accurate, concise answers based on the text

Output format: JSON only, no additional text."""
    
    @staticmethod
    def generate_query_prompt(chunk_text: str, page: int, chunk_type: str) -> str:
        """Create prompt for generating queries from a chunk."""
        return f"""Generate 3-5 evaluation queries from this document chunk:

Chunk (Page {page}, Type: {chunk_type}):
```
{chunk_text}
```

For each query, provide:
{{
  "query": "The actual question",
  "ground_truth_answer": "Concise answer based on the chunk",
  "query_type": "factual|numerical|multi_hop|table_based|comparative|temporal|causal",
  "difficulty": "easy|medium|hard",
  "tables_required": true/false
}}

Return as JSON array: [{{ query1 }}, {{ query2 }}, ...]"""


class SyntheticQueryGenerator:
    """Generate synthetic queries using any LLM provider.
    
    Uses dependency injection with BaseLLM for flexibility.
    """
    
    def __init__(self, llm: BaseLLM):
        """Initialize generator with LLM provider.
        
        Args:
            llm: Any implementation of BaseLLM (OpenAI, Claude, etc.)
        """
        self.llm = llm
        logger.info(f"Initialized SyntheticQueryGenerator with {llm.model_name}")
    
    
    def generate_from_chunk(
        self,
        chunk_text: str,
        page: int,
        chunk_id: str,
        chunk_type: str = "text",
    ) -> List[GoldenDatasetEntry]:
        """Generate queries from a single chunk.
        
        Args:
            chunk_text: Text content of the chunk
            page: Page number
            chunk_id: Unique chunk identifier
            chunk_type: Type of chunk (text, table, hybrid)
            
        Returns:
            List of generated dataset entries
        """
        try:
            # Use BaseLLM's generate_json method
            queries_data = self.llm.generate_json(
                prompt=QueryGenerationPrompt.generate_query_prompt(
                    chunk_text, page, chunk_type
                ),
                system_prompt=QueryGenerationPrompt.SYSTEM_PROMPT,
                temperature=0.7,
            )
            
            # Handle multiple response formats:
            # 1. Object with 'queries' key: {"queries": [{...}, {...}]}
            # 2. Array: [{...}, {...}]
            # 3. Single query object: {"query": "...", "ground_truth_answer": "...", ...} (Ollama)
            if isinstance(queries_data, dict):
                if "queries" in queries_data:
                    queries_list = queries_data["queries"]
                elif "query" in queries_data:
                    # Single query object - wrap in list
                    queries_list = [queries_data]
                else:
                    logger.warning(f"Unexpected dict format: {queries_data}")
                    return []
            elif isinstance(queries_data, list):
                queries_list = queries_data
            else:
                logger.warning(f"Unexpected response type: {type(queries_data)}")
                return []
            
            # Create dataset entries
            entries = []
            for q in queries_list:
                try:
                    entry = GoldenDatasetEntry(
                        query=q["query"],
                        ground_truth_answer=q["ground_truth_answer"],
                        source_pages=[page],
                        relevant_chunks=[chunk_id],
                        query_type=QueryType(q["query_type"]),
                        difficulty=Difficulty(q["difficulty"]),
                        tables_required=q.get("tables_required", False),
                        generated_by=self.llm.model_name,
                    )
                    entries.append(entry)
                except Exception as e:
                    logger.warning(f"Failed to parse query: {e}")
                    continue
            
            logger.info(f"Generated {len(entries)} queries from chunk {chunk_id}")
            return entries
            
        except Exception as e:
            logger.error(f"Error generating queries: {e}")
            return []
    
    def generate_from_chunks(
        self,
        chunks: List[Dict[str, Any]],
        max_queries: int = 100,
    ) -> List[GoldenDatasetEntry]:
        """Generate queries from multiple chunks.
        
        Args:
            chunks: List of chunk dictionaries with 'text', 'page', 'chunk_id', 'chunk_type'
            max_queries: Maximum number of queries to generate
            
        Returns:
            List of dataset entries
        """
        all_entries = []
        
        for chunk in chunks:
            if len(all_entries) >= max_queries:
                break
            
            entries = self.generate_from_chunk(
                chunk_text=chunk["text"],
                page=chunk.get("page", 0),
                chunk_id=chunk["chunk_id"],
                chunk_type=chunk.get("chunk_type", "text"),
            )
            all_entries.extend(entries)
        
        # Trim to max_queries
        final_entries = all_entries[:max_queries]
        logger.info(f"Generated {len(final_entries)} total queries")
        
        return final_entries
    
    
    def generate_negative_examples(
        self,
        domain: str = "UPS sustainability report",
        count: int = 20,
    ) -> List[GoldenDatasetEntry]:
        """Generate negative examples (out-of-domain queries).
        
        Args:
            domain: Domain description
            count: Number of negative examples
            
        Returns:
            List of negative example entries
        """
        prompt = f"""Generate {count} questions that are OUT OF SCOPE for a {domain}.

These should be:
1. Realistic questions users might ask
2. Clearly not answerable from the document
3. Varied in topic and complexity

For each query:
{{
  "query": "The out-of-scope question",
  "ground_truth_answer": "This information is not available in the UPS sustainability report.",
  "query_type": "factual",  
  "difficulty": "easy"
}}

Return as JSON array."""
        
        try:
            # Use BaseLLM's generate_json method
            queries_data = self.llm.generate_json(
                prompt=prompt,
                system_prompt=QueryGenerationPrompt.SYSTEM_PROMPT,
                temperature=0.8,  # Higher for diversity
            )
            
            # Handle multiple response formats (same as generate_from_chunk):
            # 1. Object with 'queries' key: {"queries": [{...}, {...}]}
            # 2. Array: [{...}, {...}]
            # 3. Single query object: {"query": "...", "ground_truth_answer": "...", ...} (Ollama)
            if isinstance(queries_data, dict):
                if "queries" in queries_data:
                    queries_list = queries_data["queries"]
                elif "questions" in queries_data:
                    # GPT-4o-mini uses "questions" key
                    queries_list = queries_data["questions"]
                elif "query" in queries_data:
                    # Single query object - wrap in list
                    queries_list = [queries_data]
                else:
                    logger.warning(f"Unexpected dict format in negative examples: {list(queries_data.keys() if queries_data else [])}")
                    queries_list = []
            elif isinstance(queries_data, list):
                queries_list = queries_data
            else:
                queries_list = []
            
            entries = []
            for q in queries_list[:count]:
                try:
                    entry = GoldenDatasetEntry(
                        query=q["query"],
                        ground_truth_answer=q.get(
                            "ground_truth_answer",
                            "This information is not available in the document."
                        ),
                        source_pages=[],
                        relevant_chunks=[],
                        query_type=QueryType(q.get("query_type", "factual")),
                        difficulty=Difficulty(q.get("difficulty", "medium")),
                        tables_required=False,
                        generated_by=self.llm.model_name,
                        metadata={"negative_example": True},
                    )
                    entries.append(entry)
                except Exception as e:
                    logger.warning(f"Failed to parse negative example: {e}")
                    continue
            
            logger.info(f"Generated {len(entries)} negative examples")
            return entries
            
        except Exception as e:
            logger.error(f"Error generating negative examples: {e}")
            return []

