"""Retrieval evaluation metrics.

Simple, pure functions for measuring retrieval quality.
No fancy abstractions - just clean math.
"""

from typing import List, Set
import numpy as np
from loguru import logger

from src.core.interfaces import SearchResult


def mean_reciprocal_rank(results: List[SearchResult], relevant_ids: Set[str]) -> float:
    """Calculate MRR - position of first relevant result.
    
    Args:
        results: Ranked search results
        relevant_ids: Set of relevant chunk IDs
        
    Returns:
        1/rank of first relevant result, or 0 if none found
    """
    for rank, result in enumerate(results, 1):
        if result.chunk.metadata.chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def precision_at_k(results: List[SearchResult], relevant_ids: Set[str], k: int) -> float:
    """Calculate Precision@K - relevant results in top K.
    
    Args:
        results: Ranked search results
        relevant_ids: Set of relevant chunk IDs
        k: Number of top results to consider
        
    Returns:
        Precision score (0.0 to 1.0)
    """
    if k == 0 or not results:
        return 0.0
    
    top_k = results[:k]
    relevant_count = sum(1 for r in top_k if r.chunk.metadata.chunk_id in relevant_ids)
    return relevant_count / k


def recall_at_k(results: List[SearchResult], relevant_ids: Set[str], k: int) -> float:
    """Calculate Recall@K - fraction of relevant results retrieved.
    
    Args:
        results: Ranked search results
        relevant_ids: Set of relevant chunk IDs
        k: Number of top results to consider
        
    Returns:
        Recall score (0.0 to 1.0)
    """
    if not relevant_ids:
        return 0.0
    
    top_k = results[:k]
    retrieved_relevant = sum(1 for r in top_k if r.chunk.metadata.chunk_id in relevant_ids)
    return retrieved_relevant / len(relevant_ids)


def ndcg_at_k(results: List[SearchResult], relevant_ids: Set[str], k: int) -> float:
    """Calculate NDCG@K - ranking quality metric.
    
    NDCG accounts for position - earlier relevant docs score higher.
    
    Args:
        results: Ranked search results
        relevant_ids: Set of relevant chunk IDs
        k: Number of top results to consider
        
    Returns:
        NDCG score (0.0 to 1.0)
    """
    if not relevant_ids or k == 0:
        return 0.0
    
    top_k = results[:k]
    
    # DCG: sum of (relevance / log2(rank + 1))
    dcg = 0.0
    for rank, result in enumerate(top_k, 1):
        relevance = 1.0 if result.chunk.metadata.chunk_id in relevant_ids else 0.0
        dcg += relevance / np.log2(rank + 1)
    
    # IDCG: best possible DCG (all relevant docs at top)
    num_relevant = min(len(relevant_ids), k)
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, num_relevant + 1))
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def hit_rate_at_k(results: List[SearchResult], relevant_ids: Set[str], k: int) -> float:
    """Calculate Hit Rate@K - whether ANY relevant doc is in top K.
    
    Args:
        results: Ranked search results
        relevant_ids: Set of relevant chunk IDs
        k: Number of top results to consider
        
    Returns:
        1.0 if at least one relevant doc found, else 0.0
    """
    top_k = results[:k]
    for result in top_k:
        if result.chunk.metadata.chunk_id in relevant_ids:
            return 1.0
    return 0.0


def evaluate_query(
    results: List[SearchResult],
    relevant_ids: Set[str],
    k_values: List[int] = [5, 10]
) -> dict:
    """Evaluate all metrics for a single query.
    
    Args:
        results: Ranked search results
        relevant_ids: Set of relevant chunk IDs
        k_values: K values to evaluate (default: [5, 10])
        
    Returns:
        Dict with all metrics
    """
    metrics = {
        "mrr": mean_reciprocal_rank(results, relevant_ids),
        "num_relevant": len(relevant_ids),
        "num_retrieved": len(results)
    }
    
    # Calculate metrics for each K
    for k in k_values:
        metrics[f"precision@{k}"] = precision_at_k(results, relevant_ids, k)
        metrics[f"recall@{k}"] = recall_at_k(results, relevant_ids, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(results, relevant_ids, k)
        metrics[f"hit_rate@{k}"] = hit_rate_at_k(results, relevant_ids, k)
    
    return metrics


def aggregate_metrics(query_metrics: List[dict]) -> dict:
    """Aggregate metrics across all queries.
    
    Args:
        query_metrics: List of per-query metric dicts
        
    Returns:
        Dict with averaged metrics
    """
    if not query_metrics:
        return {}
    
    # Get all metric keys (exclude counts and strings)
    metric_keys = [k for k in query_metrics[0].keys() 
                   if k not in ["num_relevant", "num_retrieved", "query"]]
    
    aggregated = {}
    for key in metric_keys:
        values = [m[key] for m in query_metrics if key in m]
        # Only aggregate if values are numeric
        if values and isinstance(values[0], (int, float)):
            aggregated[f"avg_{key}"] = float(np.mean(values))
            aggregated[f"std_{key}"] = float(np.std(values))
    
    # Add summary stats
    aggregated["num_queries"] = len(query_metrics)
    aggregated["total_relevant"] = sum(m["num_relevant"] for m in query_metrics)
    
    return aggregated
