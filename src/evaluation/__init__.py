"""Evaluation package for RAG metrics and golden dataset."""

from src.evaluation.golden_dataset import (
    GoldenDataset,
    GoldenDatasetEntry,
    QueryType,
    Difficulty,
)

__all__ = [
    "GoldenDataset",
    "GoldenDatasetEntry",
    "QueryType",
    "Difficulty",
]
