"""Tests for golden dataset models and generators."""

import pytest
import json
from pathlib import Path

from src.evaluation.golden_dataset import (
    GoldenDataset,
    GoldenDatasetEntry,
    QueryType,
    Difficulty,
)


class TestGoldenDatasetEntry:
    """Test GoldenDatasetEntry model."""
    
    def test_entry_creation(self):
        """Should create entry with valid data."""
        entry = GoldenDatasetEntry(
            query="What is UPS's carbon emission target?",
            ground_truth_answer="50% reduction by 2030",
            source_pages=[12, 13],
            relevant_chunks=["chunk_123", "chunk_124"],
            query_type=QueryType.FACTUAL,
            difficulty=Difficulty.EASY,
            tables_required=False,
            generated_by="gpt-4o",
        )
        
        assert entry.query is not None
        assert entry.query_type == QueryType.FACTUAL
        assert entry.difficulty == Difficulty.EASY
        assert len(entry.source_pages) == 2
    
    def test_entry_with_validation(self):
        """Should create entry validated by second model."""
        entry = GoldenDatasetEntry(
            query="Test query",
            ground_truth_answer="Test answer",
            query_type=QueryType.NUMERICAL,
            difficulty=Difficulty.MEDIUM,
            generated_by="gpt-4o",
            validated_by="claude-3.5-sonnet",
        )
        
        assert entry.validated_by == "claude-3.5-sonnet"


class TestGoldenDataset:
    """Test GoldenDataset collection model."""
    
    def test_dataset_creation(self):
        """Should create dataset with entries."""
        entries = [
            GoldenDatasetEntry(
                query="Test 1",
                ground_truth_answer="Answer 1",
                query_type=QueryType.FACTUAL,
                difficulty=Difficulty.EASY,
                generated_by="gpt-4o",
            ),
            GoldenDatasetEntry(
                query="Test 2",
                ground_truth_answer="Answer 2",
                query_type=QueryType.NUMERICAL,
                difficulty=Difficulty.HARD,
                tables_required=True,
                generated_by="gpt-4o",
            ),
        ]
        
        dataset = GoldenDataset(
            name="test-dataset",
            description="Test dataset",
            version="0.1.0",
            entries=entries,
        )
        
        assert len(dataset.entries) == 2
        assert dataset.name == "test-dataset"
    
    def test_filter_by_type(self):
        """Should filter entries by query type."""
        entries = [
            GoldenDatasetEntry(
                query="Factual",
                ground_truth_answer="Answer",
                query_type=QueryType.FACTUAL,
                difficulty=Difficulty.EASY,
                generated_by="gpt-4o",
            ),
            GoldenDatasetEntry(
                query="Numerical",
                ground_truth_answer="42",
                query_type=QueryType.NUMERICAL,
                difficulty=Difficulty.EASY,
                generated_by="gpt-4o",
            ),
        ]
        
        dataset = GoldenDataset(
            name="test",
            description="Test",
            version="0.1.0",
            entries=entries,
        )
        
        factual = dataset.filter_by_type(QueryType.FACTUAL)
        assert len(factual) == 1
        assert factual[0].query_type == QueryType.FACTUAL
    
    def test_get_statistics(self):
        """Should calculate dataset statistics."""
        entries = [
            GoldenDatasetEntry(
                query="Q1",
                ground_truth_answer="A1",
                source_pages=[1, 2],
                query_type=QueryType.FACTUAL,
                difficulty=Difficulty.EASY,
                generated_by="gpt-4o",
            ),
            GoldenDatasetEntry(
                query="Q2",
                ground_truth_answer="A2",
                source_pages=[3],
                query_type=QueryType.NUMERICAL,
                difficulty=Difficulty.HARD,
                tables_required=True,
                generated_by="gpt-4o",
            ),
        ]
        
        dataset = GoldenDataset(
            name="test",
            description="Test",
            version="0.1.0",
            entries=entries,
        )
        
        stats = dataset.get_statistics()
        assert stats["total_entries"] == 2
        assert stats["tables_required"] == 1
        assert stats["by_difficulty"]["easy"] == 1
        assert stats["by_difficulty"]["hard"] == 1
    
    def test_save_and_load(self, tmp_path):
        """Should save and load dataset from JSON."""
        entries = [
            GoldenDatasetEntry(
                query="Test",
                ground_truth_answer="Answer",
                query_type=QueryType.FACTUAL,
                difficulty=Difficulty.EASY,
                generated_by="gpt-4o",
            ),
        ]
        
        dataset = GoldenDataset(
            name="test",
            description="Test dataset",
            version="0.1.0",
            entries=entries,
        )
        
        # Save
        path = tmp_path / "dataset.json"
        dataset.save(path)
        assert path.exists()
        
        # Load
        loaded = GoldenDataset.load(path)
        assert loaded.name == dataset.name
        assert len(loaded.entries) == len(dataset.entries)
        assert loaded.entries[0].query == dataset.entries[0].query
