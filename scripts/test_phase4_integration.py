#!/usr/bin/env python3
"""Quick integration test for Phase 4 components.

Tests the full pipeline:
1. Load embedding model (MiniLM for speed)
2. Create Milvus vector store
3. Insert sample chunks
4. Test dense retrieval
5. Verify results

This is a smoke test to ensure all components work together.
"""

from pathlib import Path
from loguru import logger

from src.core.interfaces import Chunk, ChunkMetadata
from src.embedding.models.minilm import MiniLM
from src.vectorstore.milvus_store import MilvusLiteStore
from src.retrieval.dense_retriever import DenseRetriever


def main():
    """Run integration test."""
    logger.info("Starting Phase 4 integration test")
    
    # 1. Initialize embedding model (MiniLM for speed)
    logger.info("Loading MiniLM embedding model")
    embedder = MiniLM(device="cpu")
    logger.info(f"Embedding dimension: {embedder.embedding_dim}")
    
    # 2. Create vector store
    logger.info("Creating Milvus Lite vector store")
    db_path = "data/test_milvus.db"
    Path(db_path).unlink(missing_ok=True)  # Clean start
    
    vector_store = MilvusLiteStore(
        db_path=db_path,
        collection_name="test_chunks",
        embedding_dim=embedder.embedding_dim
    )
    
    # 3. Create sample chunks
    logger.info("Creating sample chunks")
    sample_chunks = [
        Chunk(
            text="UPS is committed to carbon neutrality by 2050 through sustainable delivery practices and alternative fuel vehicles.",
            metadata=ChunkMetadata(
                chunk_id="chunk_001",
                source_file="test.pdf",
                page=1,
                chunk_type="text",
                chunking_strategy="recursive",
                char_count=120,
                token_count=25
            )
        ),
        Chunk(
            text="The company reduced Scope 1 emissions by 12% and Scope 2 emissions by 10% between 2020 and 2024.",
            metadata=ChunkMetadata(
                chunk_id="chunk_002",
                source_file="test.pdf",
                page=1,
                chunk_type="text",
                chunking_strategy="recursive",
                char_count=98,
                token_count=22
            )
        ),
        Chunk(
            text="UPS operates over 130,000 alternative fuel and advanced technology vehicles globally.",
            metadata=ChunkMetadata(
                chunk_id="chunk_003",
                source_file="test.pdf",
                page=2,
                chunk_type="text",
                chunking_strategy="recursive",
                char_count=87,
                token_count=15
            )
        ),
    ]
    
    # 4. Embed and insert chunks
    logger.info("Embedding chunks")
    texts = [chunk.text for chunk in sample_chunks]
    embeddings = embedder.embed(texts)
    logger.info(f"Generated embeddings shape: {embeddings.shape}")
    
    logger.info("Inserting into vector store")
    vector_store.insert(embeddings, sample_chunks)
    
    count = vector_store.count()
    logger.info(f"Vector store contains {count} vectors")
    
    # 5. Test retrieval
    logger.info("Testing dense retrieval")
    retriever = DenseRetriever(
        embedding_model=embedder,
        vector_store=vector_store
    )
    
    # Test query
    query = "What are UPS's carbon reduction goals?"
    logger.info(f"Query: {query}")
    
    results = retriever.retrieve(query, top_k=3)
    
    # 6. Display results
    logger.info(f"\nRetrieved {len(results)} results:")
    for i, result in enumerate(results, 1):
        logger.info(f"\nRank {i} (score: {result.score:.4f})")
        logger.info(f"  Text: {result.chunk.text[:100]}...")
        logger.info(f"  Page: {result.chunk.metadata.page}")
        logger.info(f"  Chunk ID: {result.chunk.metadata.chunk_id}")
    
    # 7. Test with filters
    logger.info("\n\nTesting retrieval with page filter (page=1)")
    filtered_results = retriever.retrieve(
        query=query,
        top_k=3,
        filters={"page": 1}
    )
    
    logger.info(f"Filtered results: {len(filtered_results)}")
    for i, result in enumerate(filtered_results, 1):
        logger.info(f"  {i}. Page {result.chunk.metadata.page}: {result.chunk.text[:60]}...")
    
    # Cleanup
    Path(db_path).unlink(missing_ok=True)
    
    logger.success("Integration test PASSED")
    return True


if __name__ == "__main__":
    try:
        success = main()
        if success:
            print("\nAll tests passed!")
    except Exception as e:
        logger.error(f"Test failed: {e}")
        raise
