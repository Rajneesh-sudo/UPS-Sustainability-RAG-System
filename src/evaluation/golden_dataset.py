"""Golden dataset generation for RAG evaluation.

This module creates high-quality evaluation datasets using LLM-based
synthetic data generation with multi-model validation.
"""

from typing import List, Dict, Any, Optional
from enum import Enum
from pathlib import Path
import json

from pydantic import BaseModel, Field
from loguru import logger


class QueryType(str, Enum):
    """Types of queries in the golden dataset."""
    
    FACTUAL = "factual"  # "What is X?"
    NUMERICAL = "numerical"  # "How many/much?"
    MULTI_HOP = "multi_hop"  # Requires multiple documents
    TABLE_BASED = "table_based"  # Answer from tables
    COMPARATIVE = "comparative"  # "How do X and Y compare?"
    TEMPORAL = "temporal"  # "When did X happen?"
    CAUSAL = "causal"  # "Why did X happen?"


class Difficulty(str, Enum):
    """Query difficulty levels."""
    
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class GoldenDatasetEntry(BaseModel):
    """Single entry in the golden dataset."""
    
    query: str = Field(..., description="User question")
    ground_truth_answer: str = Field(..., description="Expected answer")
    source_pages: List[int] = Field(default_factory=list, description="Relevant page numbers")
    relevant_chunks: List[str] = Field(default_factory=list, description="Chunk IDs")
    query_type: QueryType
    difficulty: Difficulty
    tables_required: bool = Field(default=False, description="Answer requires table data")
    generated_by: str = Field(..., description="Model that generated this (gpt-4o, claude, etc.)")
    validated_by: Optional[str] = Field(None, description="Model that validated this")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GoldenDataset(BaseModel):
    """Collection of golden dataset entries."""
    
    name: str
    description: str
    version: str
    entries: List[GoldenDatasetEntry]
    
    def save(self, path: Path) -> None:
        """Save dataset to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.model_dump(), f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(self.entries)} entries to {path}")
    
    @classmethod
    def load(cls, path: Path) -> "GoldenDataset":
        """Load dataset from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data['entries'])} entries from {path}")
        return cls(**data)
    
    def filter_by_type(self, query_type: QueryType) -> List[GoldenDatasetEntry]:
        """Filter entries by query type."""
        return [e for e in self.entries if e.query_type == query_type]
    
    def filter_by_difficulty(self, difficulty: Difficulty) -> List[GoldenDatasetEntry]:
        """Filter entries by difficulty."""
        return [e for e in self.entries if e.difficulty == difficulty]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        return {
            "total_entries": len(self.entries),
            "by_type": {
                qt.value: len(self.filter_by_type(qt))
                for qt in QueryType
            },
            "by_difficulty": {
                d.value: len(self.filter_by_difficulty(d))
                for d in Difficulty
            },
            "tables_required": sum(1 for e in self.entries if e.tables_required),
            "avg_pages_per_query": sum(len(e.source_pages) for e in self.entries) / len(self.entries) if self.entries else 0,
        }
