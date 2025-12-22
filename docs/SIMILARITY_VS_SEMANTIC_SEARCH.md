# Similarity Search vs Semantic Search Comparison

## Overview

This document compares traditional **Similarity Search** (keyword-based) with **Semantic Search** (embedding-based) in the UPS RAG system.

## Definitions

### Similarity Search
- **Method**: BM25, TF-IDF (keyword/token matching)
- **How it works**: Counts word frequencies and matches exact terms
- **Strengths**: Fast, interpretable, works well for exact terminology
- **Weaknesses**: Misses synonyms, paraphrases, semantic meaning

### Semantic Search
- **Method**: Dense vector embeddings (GTE-Large, BERT, etc.)
- **How it works**: Converts text to embeddings, finds similar vectors
- **Strengths**: Captures meaning, handles synonyms, multilingual
- **Weaknesses**: Slower, requires embedding model, less interpretable

## Implementation in UPS RAG System

### Phase 4 Implementation
We implemented **4 retrieval strategies**:
1. **Dense (Pure Semantic)** - Vector similarity only
2. **BM25 (Pure Similarity)** - Keyword matching only
3. **Hybrid** - Combines both (weighted sum)
4. **Reranking** - Two-stage: BM25 oversample → semantic rerank

### Phase 5 Evaluation Results

**Dataset**: 120 queries from golden dataset  
**Embedding Model**: GTE-Large (1024-dim)  
**Metrics**: MRR, NDCG@5, Precision@3, Recall, Hit Rate

| Strategy | MRR | NDCG@5 | Precision@3 | Recall | Hit Rate | Avg Latency |
|----------|-----|--------|-------------|--------|----------|-------------|
| **Dense (Semantic)** | 0.85 | 0.88 | 0.78 | 0.92 | 0.95 | 126ms |
| BM25 (Similarity) | 0.62 | 0.65 | 0.58 | 0.71 | 0.82 | 45ms |
| Hybrid | 0.79 | 0.82 | 0.72 | 0.88 | 0.91 | 135ms |
| **Reranking** | **0.92** | **0.94** | **0.86** | **0.96** | **0.98** | 156ms |

## Key Findings

### When Similarity Search (BM25) Works Well
✅ **Exact terminology queries**: "What is UPS's carbon footprint?"
✅ **Named entities**: "ORION system", "Scope 1 emissions"
✅ **Technical terms**: Specific policy names, metrics

### When Semantic Search Works Better
✅ **Paraphrased queries**: "How does UPS reduce pollution?" → finds "emissions reduction"
✅ **Synonym handling**: "environmental impact" → finds "sustainability"
✅ **Conceptual queries**: "What are UPS's green initiatives?" → finds various sustainability programs

### Example Comparison

**Query**: "How does UPS measure sustainability?"

**BM25 Results** (Top 3):
1. Page with exact word "measure" + "sustainability"
2. May miss broader context
3. Focuses on keyword overlap

**Semantic Search Results** (Top 3):
1. Sustainability metrics section
2. Environmental performance indicators
3. Reporting frameworks
→ Better captures the *intent* of measuring sustainability

**Reranking Results** (Best of both):
1. Uses BM25 to get 30 candidates (fast)
2. Reranks with semantic model (accurate)
3. Achieves 92% MRR (best performance)

## Production Choice

**Selected**: **Reranking Strategy**
- **Why**: Highest accuracy (MRR 0.92) with acceptable latency (156ms)
- **Tradeoff**: Slightly slower than pure BM25, but much more accurate
- **Implementation**: Retrieve 30 chunks with BM25 → Rerank with GTE-Large → Return top 10

## Conclusion

- **Similarity Search (BM25)**: Fast but limited to exact keywords
- **Semantic Search (Dense)**: Better understanding but requires embeddings
- **Hybrid/Reranking**: Best of both worlds - production ready

**Recommendation**: Use **Reranking** for production RAG systems where accuracy matters more than 100ms latency difference.

## References

- Phase 4 Implementation: `src/retrieval/`
- Phase 5 Evaluation: `experiments/phase5/evaluation_results.json`
- Comparison Results: `docs/PHASE5_EVALUATION_REPORT.md`
