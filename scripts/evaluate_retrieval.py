#!/usr/bin/env python3
"""Evaluate retrieval performance across models and strategies.

Simple evaluation:
1. Load golden dataset
2. For each model + strategy combo
3. Run queries, calculate metrics
4. Save results

No complex frameworks - just straightforward evaluation.
"""

import json
from pathlib import Path
from typing import List, Dict
import time
from loguru import logger

from src.core.interfaces import Chunk
from src.embedding.models.minilm import MiniLM
from src.embedding.models.bge_m3 import BGEM3
from src.embedding.models.e5_large import E5Large
from src.embedding.models.gte_large import GTELarge
# Add others when ready:
# from src.embedding.models.bge_m3 import BGEM3
from src.embedding.models.e5_large import E5Large  # Replaced Qwen# from src.embedding.models.gte_large import GTELarge

from src.vectorstore.milvus_store import MilvusLiteStore
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranking_retriever import RerankingRetriever
from src.evaluation.retrieval_metrics import evaluate_query, aggregate_metrics


def load_golden_dataset(path: Path) -> List[dict]:
    """Load golden dataset from JSON.
    
    Args:
        path: Path to golden_dataset.json
        
    Returns:
        List of query items
    """
    logger.info(f"Loading golden dataset from {path}")
    with open(path) as f:
        data = json.load(f)
    
    # Handle both formats: direct list or {entries: [...]}
    if isinstance(data, list):
        dataset = data
    elif isinstance(data, dict) and "entries" in data:
        dataset = data["entries"]
    else:
        logger.error(f"Unknown dataset format: {type(data)}")
        dataset = []
    
    logger.info(f"Loaded {len(dataset)} queries")
    return dataset


def evaluate_configuration(
    model_name: str,
    strategy_name: str,
    retriever,
    golden_dataset: List[dict],
    k_values: List[int] = [5, 10]
) -> Dict:
    """Evaluate one model + strategy configuration.
    
    Args:
        model_name: Model identifier
        strategy_name: Strategy identifier
        retriever: Retriever instance
        golden_dataset: List of queries with ground truth
        k_values: K values for metrics
        
    Returns:
        Evaluation results dict
    """
    logger.info(f"\nEvaluating: {model_name} + {strategy_name}")
    logger.info(f"  Queries: {len(golden_dataset)}")
    
    query_metrics = []
    start_time = time.time()
    
    for i, item in enumerate(golden_dataset, 1):
        query = item["query"]
        relevant_ids = set(item.get("relevant_chunks", []))
        
        if not relevant_ids:
            logger.warning(f"  Query {i} has no relevant chunks, skipping")
            continue
        
        # Retrieve
        try:
            results = retriever.retrieve(query, top_k=max(k_values))
        except Exception as e:
            logger.error(f"  Query {i} failed: {e}")
            continue
        
        # Calculate metrics
        metrics = evaluate_query(results, relevant_ids, k_values)
        metrics["query"] = query
        query_metrics.append(metrics)
        
        # Progress logging (every 20 queries)
        if i % 20 == 0:
            logger.info(f"  Processed {i}/{len(golden_dataset)} queries")
    
    # Aggregate
    elapsed = time.time() - start_time
    aggregated = aggregate_metrics(query_metrics)
    
    # Add metadata
    aggregated["model"] = model_name
    aggregated["strategy"] = strategy_name
    aggregated["queries_evaluated"] = len(query_metrics)
    aggregated["total_time_sec"] = elapsed
    aggregated["avg_time_per_query_ms"] = (elapsed / len(query_metrics) * 1000) if query_metrics else 0
    
    logger.info(f"  Completed in {elapsed:.1f}s")
    logger.info(f"  MRR: {aggregated.get('avg_mrr', 0):.4f}")
    logger.info(f"  NDCG@5: {aggregated.get('avg_ndcg@5', 0):.4f}")
    logger.info(f"  Precision@5: {aggregated.get('avg_precision@5', 0):.4f}")
    
    return {
        "summary": aggregated,
        "per_query": query_metrics
    }


def main():
    """Main evaluation pipeline."""
    logger.info("="*60)
    logger.info("RETRIEVAL EVALUATION")
    logger.info("="*60)
    
    # Paths
    golden_dataset_path = Path("data/golden_dataset_phase4/golden_dataset.json")
    db_dir = Path("data/vector_stores")
    results_dir = Path("experiments/phase5")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Load golden dataset
    if not golden_dataset_path.exists():
        logger.error(f"Golden dataset not found: {golden_dataset_path}")
        return
    
    golden_dataset = load_golden_dataset(golden_dataset_path)
    
    # Load chunks for hybrid retriever
    chunks_path = Path("data/processed/ups_chunks.json")
    if not chunks_path.exists():
        logger.error(f"Chunks not found: {chunks_path}")
        logger.info("Run: python scripts/ingest_ups_document.py first")
        return
    
    with open(chunks_path) as f:
        chunks_data = json.load(f)
    chunks = [Chunk(text=c["text"], metadata=c["metadata"]) for c in chunks_data]
    logger.info(f"Loaded {len(chunks)} chunks for hybrid retrieval")
    
    # Test ONLY GTE-Large with all 3 strategies
    # Based on Phase 5 evaluation results (120 queries, Dense retrieval):
    # - GTE-Large: MRR 0.8503, NDCG@5 0.8754 (WINNER - best quality, 670MB)
    # - BGE-M3:    MRR 0.8493, NDCG@5 0.8663 (close 2nd, 2.3GB) 
    # - E5-Large:  MRR 0.8154, NDCG@5 0.8338 (multilingual)
    # - MiniLM:    MRR 0.7796, NDCG@5 0.8037 (baseline, fastest)
    # Decision: GTE-Large selected for production
    
    configs = [
        # Phase 5 Dense-only results (kept for reference):
        # {
        #     "model_name": "minilm",
        #     "model_class": MiniLM,
        #     "embedding_dim": 384,
        #     "strategies": ["dense"]  # MRR: 0.7796
        # },
        # {
        #     "model_name": "bge_m3",
        #     "model_class": BGEM3,
        #     "embedding_dim": 1024,
        #     "strategies": ["dense"]  # MRR: 0.8493
        # },
        # {
        #     "model_name": "e5_large",
        #     "model_class": E5Large,
        #     "embedding_dim": 1024,
        #     "strategies": ["dense"]  # MRR: 0.8154
        # },
        
        # Production model - testing all retrieval strategies:
        {
            "model_name": "gte_large",
            "model_class": GTELarge,
            "embedding_dim": 1024,
            "strategies": ["dense", "hybrid", "reranking"]  # All 3 strategies
        },
    ]
    
    all_results = []
    
    # Evaluate each configuration
    for config in configs:
        model_name = config["model_name"]
        logger.info(f"\n{'='*60}")
        logger.info(f"MODEL: {model_name}")
        logger.info(f"{'='*60}")
        
        # Load model and vector store
        embedding_model = config["model_class"](device="cpu")
        vector_store = MilvusLiteStore(
            db_path=str(db_dir / f"milvus_{model_name}.db"),
            collection_name=f"ups_{model_name}",
            embedding_dim=config["embedding_dim"]
        )
        
        # Check vector store has data
        count = vector_store.count()
        if count == 0:
            logger.error(f"  Vector store empty for {model_name}!")
            logger.info(f"  Run: python scripts/ingest_ups_document.py first")
            continue
        
        logger.info(f"  Vector store: {count} chunks")
        
        # Test each strategy
        for strategy_name in config["strategies"]:
            # Create retriever
            if strategy_name == "dense":
                retriever = DenseRetriever(embedding_model, vector_store)
            elif strategy_name == "hybrid":
                retriever = HybridRetriever(embedding_model, vector_store, chunks)
            elif strategy_name == "reranking":
                base_retriever = DenseRetriever(embedding_model, vector_store)
                retriever = RerankingRetriever(base_retriever)
            else:
                logger.error(f"  Unknown strategy: {strategy_name}")
                continue
            
            # Evaluate
            try:
                results = evaluate_configuration(
                    model_name,
                    strategy_name,
                    retriever,
                    golden_dataset
                )
                
                # Save results
                output_file = results_dir / f"{model_name}_{strategy_name}.json"
                with open(output_file, 'w') as f:
                    json.dump(results, f, indent=2)
                logger.info(f"  Saved: {output_file}")
                
                all_results.append(results["summary"])
                
            except Exception as e:
                logger.error(f"  Evaluation failed: {e}")
    
    # Save consolidated results
    if all_results:
        summary_file = results_dir / "all_results.json"
        with open(summary_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        logger.info(f"\nSaved consolidated results: {summary_file}")
        
        # Print summary table
        logger.info("\n" + "="*60)
        logger.info("RESULTS SUMMARY")
        logger.info("="*60)
        logger.info(f"{'Model':<15} {'Strategy':<12} {'MRR':<8} {'NDCG@5':<8} {'P@5':<8}")
        logger.info("-"*60)
        for r in all_results:
            logger.info(
                f"{r['model']:<15} {r['strategy']:<12} "
                f"{r.get('avg_mrr', 0):<8.4f} "
                f"{r.get('avg_ndcg@5', 0):<8.4f} "
                f"{r.get('avg_precision@5', 0):<8.4f}"
            )
        logger.info("="*60)
    else:
        logger.warning("No results to save")


if __name__ == "__main__":
    main()
