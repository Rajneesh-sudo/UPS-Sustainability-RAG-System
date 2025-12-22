#!/usr/bin/env python3
"""Evaluate RAG generation quality on selected golden dataset queries.

Phase 7: Simple LLM-as-judge evaluation
- Faithfulness: Answer grounded in context
- Relevance: Answer addresses the question  
- Citation Accuracy: Citations are valid chunk IDs
"""

import json
import time
import re
from pathlib import Path
from typing import List, Dict, Tuple
from loguru import logger

from scripts.rag_demo import setup_pipeline
from src.generation.providers.ollama_provider import OllamaLLM


def load_evaluation_queries() -> List[Dict]:
    """Load selected evaluation queries."""
    queries_path = "experiments/phase7/evaluation_queries.json"
    with open(queries_path) as f:
        data = json.load(f)
    return data["queries"]


def evaluate_faithfulness(question: str, context: str, answer: str, judge_llm: OllamaLLM) -> float:
    """Evaluate if answer is grounded in context using LLM-as-judge.
    
    Returns:
        Score from 0.0 (unfaithful) to 1.0 (perfectly grounded)
    """
    prompt = f"""You are evaluating answer faithfulness.

Question: {question}

Context (from retrieved documents):
{context[:2000]}...

Answer:
{answer}

Does the answer ONLY use information from the context above? 
Rate the faithfulness from 0.0 to 1.0:
- 1.0 = Completely grounded in context, no hallucinations
- 0.5 = Partially grounded, some unsupported claims
- 0.0 = Not grounded, makes up information

Respond with ONLY a number between 0.0 and 1.0, nothing else."""

    try:
        response = judge_llm.generate(prompt=prompt, temperature=0.0, max_tokens=10)
        # Extract number from response
        match = re.search(r'0\.\d+|1\.0|0|1', response.strip())
        if match:
            score = float(match.group())
            return min(1.0, max(0.0, score))  # Clamp to [0, 1]
        else:
            logger.warning(f"Could not parse faithfulness score from: {response}")
            return 0.5  # Default to neutral
    except Exception as e:
        logger.error(f"Faithfulness eval error: {e}")
        return 0.5


def evaluate_relevance(question: str, answer: str, judge_llm: OllamaLLM) -> float:
    """Evaluate if answer addresses the question using LLM-as-judge.
    
    Returns:
        Score from 0.0 (irrelevant) to 1.0 (perfectly relevant)
    """
    prompt = f"""You are evaluating answer relevance.

Question: {question}

Answer: {answer}

Does the answer directly address the question?
Rate the relevance from 0.0 to 1.0:
- 1.0 = Directly answers the question
- 0.5 = Partially answers, missing some aspects
- 0.0 = Completely irrelevant or "I don't have enough information"

Respond with ONLY a number between 0.0 and 1.0, nothing else."""

    try:
        response = judge_llm.generate(prompt=prompt, temperature=0.0, max_tokens=10)
        match = re.search(r'0\.\d+|1\.0|0|1', response.strip())
        if match:
            score = float(match.group())
            return min(1.0, max(0.0, score))
        else:
            logger.warning(f"Could not parse relevance score from: {response}")
            return 0.5
    except Exception as e:
        logger.error(f"Relevance eval error: {e}")
        return 0.5


def evaluate_citation_accuracy(answer: str, retrieved_chunk_ids: List[str]) -> Tuple[float, Dict]:
    """Evaluate citation accuracy.
    
    Checks if extracted citations match retrieved chunk IDs.
    
    Returns:
        Tuple of (accuracy_score, details_dict)
    """
    # Extract citations from answer
    pattern = r'\[page_\d+_chunk_\d+\]'
    citations = re.findall(pattern, answer)
    citations = [c.strip('[]') for c in citations]
    
    if not citations:
        return 0.0, {"extracted": [], "valid": [], "invalid": [], "reason": "no_citations"}
    
    # Check validity
    valid_chunk_ids = set(retrieved_chunk_ids)
    valid_citations = [c for c in citations if c in valid_chunk_ids]
    invalid_citations = [c for c in citations if c not in valid_chunk_ids]
    
    accuracy = len(valid_citations) / len(citations) if citations else 0.0
    
    return accuracy, {
        "extracted": citations,
        "valid": valid_citations,
        "invalid": invalid_citations,
        "total_retrieved": len(retrieved_chunk_ids)
    }


def main():
    print("\n" + "="*80)
    print("PHASE 7: GENERATION EVALUATION")
    print("="*80 + "\n")
    
    # Setup
    logger.info("Setting up RAG pipeline...")
    pipeline = setup_pipeline(model_choice="gemma2:2b")
    
    logger.info("Setting up LLM judge (gemma2:2b)...")
    judge_llm = OllamaLLM(model="gemma2:2b", default_temperature=0.0)
    
    # Load queries
    queries = load_evaluation_queries()
    logger.info(f"Loaded {len(queries)} evaluation queries")
    
    # Run evaluation
    results = []
    start_time = time.time()
    
    for i, query_data in enumerate(queries, 1):
        query = query_data["query"]
        logger.info(f"\n{'='*80}")
        logger.info(f"Query {i}/{len(queries)}: {query[:60]}...")
        logger.info(f"{'='*80}")
        
        try:
            # Run RAG pipeline
            response = pipeline.query(query, top_k=10)
            
            # Build context for faithfulness check
            context = "\n\n".join([
                f"[{c.metadata.chunk_id}]\n{c.text}"
                for c in response.sources[:5]  # Top 5 chunks
            ])
            
            # Evaluate faithfulness
            logger.info("Evaluating faithfulness...")
            faithfulness = evaluate_faithfulness(query, context, response.answer, judge_llm)
            
            # Evaluate relevance
            logger.info("Evaluating relevance...")
            relevance = evaluate_relevance(query, response.answer, judge_llm)
            
            # Evaluate citation accuracy
            logger.info("Evaluating citation accuracy...")
            retrieved_ids = [c.metadata.chunk_id for c in response.sources]
            citation_acc, citation_details = evaluate_citation_accuracy(response.answer, retrieved_ids)
            
            # Save result
            result = {
                "query_id": i,
                "query": query,
                "answer": response.answer,
                "citations_extracted": citation_details["extracted"],
                "faithfulness": round(faithfulness, 3),
                "relevance": round(relevance, 3),
                "citation_accuracy": round(citation_acc, 3),
                "citation_details": citation_details,
                "latency_ms": round(response.total_time_ms, 0),
                "retrieval_ms": round(response.retrieval_time_ms, 0),
                "generation_ms": round(response.generation_time_ms, 0)
            }
            results.append(result)
            
            logger.info(f"Results - Faith: {faithfulness:.2f}, Rel: {relevance:.2f}, Cite: {citation_acc:.2f}, Time: {response.total_time_ms:.0f}ms")
            
        except Exception as e:
            logger.error(f"Failed on query {i}: {e}")
            results.append({
                "query_id": i,
                "query": query,
                "error": str(e),
                "faithfulness": 0.0,
                "relevance": 0.0,
                "citation_accuracy": 0.0
            })
    
    elapsed = time.time() - start_time
    
    # Calculate aggregates
    successful = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]
    
    if successful:
        avg_faithfulness = sum(r["faithfulness"] for r in successful) / len(successful)
        avg_relevance = sum(r["relevance"] for r in successful) / len(successful)
        avg_citation_acc = sum(r["citation_accuracy"] for r in successful) / len(successful)
        avg_latency = sum(r["latency_ms"] for r in successful) / len(successful)
    else:
        avg_faithfulness = avg_relevance = avg_citation_acc = avg_latency = 0.0
    
    # Print summary
    print("\n" + "="*80)
    print("EVALUATION SUMMARY")
    print("="*80)
    print(f"Total queries: {len(queries)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")
    print(f"\nMetrics (average):")
    print(f"  Faithfulness: {avg_faithfulness:.1%}")
    print(f"  Relevance: {avg_relevance:.1%}")
    print(f"  Citation Accuracy: {avg_citation_acc:.1%}")
    print(f"  Latency: {avg_latency:.0f}ms")
    print(f"\nTotal evaluation time: {elapsed/60:.1f} minutes")
    print("="*80 + "\n")
    
    # Save detailed results
    output_path = "experiments/phase7/generation_evaluation.json"
    with open(output_path, "w") as f:
        json.dump({
            "metadata": {
                "evaluation_date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "total_queries": len(queries),
                "successful_queries": len(successful),
                "failed_queries": len(failed),
                "total_time_seconds": round(elapsed, 1)
            },
            "summary": {
                "faithfulness": round(avg_faithfulness, 3),
                "relevance": round(avg_relevance, 3),
                "citation_accuracy": round(avg_citation_acc, 3),
                "avg_latency_ms": round(avg_latency, 0)
            },
            "results": results
        }, f, indent=2)
    
    logger.info(f"Saved detailed results to {output_path}")
    
    # Production readiness assessment
    print("\nPRODUCTION READINESS ASSESSMENT:")
    print("-" * 80)
    
    if avg_faithfulness >= 0.85:
        print(f"Faithfulness: PASS ({avg_faithfulness:.1%} >= 85%)")
    else:
        print(f"Faithfulness: FAIL ({avg_faithfulness:.1%} < 85%)")
    
    if avg_relevance >= 0.85:
        print(f"Relevance: PASS ({avg_relevance:.1%} >= 85%)")
    else:
        print(f"Relevance: FAIL ({avg_relevance:.1%} < 85%)")
    
    if avg_citation_acc >= 0.90:
        print(f"Citation Accuracy: PASS ({avg_citation_acc:.1%} >= 90%)")
    else:
        print(f"Citation Accuracy: FAIL ({avg_citation_acc:.1%} < 90%)")
    
    if avg_latency < 5000:
        print(f"Latency: PASS ({avg_latency:.0f}ms < 5000ms)")
    else:
        print(f"Latency: FAIL ({avg_latency:.0f}ms >= 5000ms)")
    
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
