#!/usr/bin/env python3
"""Interactive RAG demo - ask questions about UPS GRI Report.

Simple CLI for testing the full RAG pipeline.
"""

import sys
import json
from pathlib import Path
from loguru import logger

from src.core.interfaces import Chunk
from src.embedding.models.gte_large import GTELarge
from src.vectorstore.milvus_store import MilvusLiteStore
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.reranking_retriever import RerankingRetriever
from src.generation.providers.ollama_provider import OllamaLLM
from src.generation.answer_generator import AnswerGenerator
from src.rag.pipeline import RAGPipeline


def setup_pipeline(model_choice: str = "gemma2:2b"):
    """Set up RAG pipeline with production config.
    
    Args:
        model_choice: Ollama model to use
        
    Returns:
        RAGPipeline instance
    """
    logger.info("Setting up RAG pipeline...")
    
    # Load embedding model (GTE-Large from Phase 5)
    logger.info("Loading GTE-Large embedding model...")
    embedding_model = GTELarge(device="cpu")
    
    # Load vector store
    db_path = "data/vector_stores/milvus_gte_large.db"
    logger.info(f"Loading vector store from {db_path}...")
    vector_store = MilvusLiteStore(
        db_path=db_path,
        collection_name="ups_gte_large",
        embedding_dim=1024
    )
    
    count = vector_store.count()
    logger.info(f"Vector store has {count} chunks")
    
    # Create retriever (using Reranking from Phase 5 - best performance)
    logger.info("Setting up Reranking retriever...")
    dense_retriever = DenseRetriever(embedding_model, vector_store)
    retriever = RerankingRetriever(dense_retriever)
    
    # Create generator
    logger.info(f"Setting up generator with {model_choice}...")
    llm = OllamaLLM(model=model_choice)
    generator = AnswerGenerator(llm, model_name=model_choice)
    
    # Create pipeline
    pipeline = RAGPipeline(retriever, generator)
    
    logger.info("Pipeline ready!")
    return pipeline


def print_response(response):
    """Pretty-print RAG response with expandable chunks.
    
    Args:
        response: RAGResponse object
    """
    print("\n" + "="*80)
    print("ANSWER:")
    print("="*80)
    print(response.answer)
    
    print("\n" + "-"*80)
    print(f"SOURCES ({len(response.sources)} chunks retrieved):")
    print("-"*80)
    
    # Show sources as expandable items
    for i, (chunk, score) in enumerate(zip(response.sources, response.retrieval_scores), 1):
        chunk_id = chunk.metadata.chunk_id
        chunk_type = chunk.metadata.chunk_type
        preview = chunk.text[:80].replace("\n", " ") + "..."
        
        print(f"\n{i}. [{chunk_id}] ({chunk_type}) - Score: {score:.3f}")
        print(f"   Preview: {preview}")
        print(f"   → Type '{i}' to see full text")
    
    if response.citations:
        print("\n" + "-"*80)
        print(f"CITATIONS: {', '.join(response.citations)}")
    
    print("\n" + "-"*80)
    print(f"TIMING:")
    print(f"  Retrieval: {response.retrieval_time_ms:.0f}ms")
    print(f"  Generation: {response.generation_time_ms:.0f}ms")
    print(f"  Total: {response.total_time_ms:.0f}ms")
    print("="*80 + "\n")
    
    # Interactive chunk expansion
    while True:
        choice = input("Enter chunk number to expand (or 'c' to continue): ").strip()
        
        if choice.lower() in ['c', 'continue', '']:
            break
        
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(response.sources):
                chunk = response.sources[idx]
                print("\n" + "="*80)
                print(f"CHUNK: {chunk.metadata.chunk_id}")
                print("="*80)
                print(f"Type: {chunk.metadata.chunk_type}")
                print(f"Score: {response.retrieval_scores[idx]:.4f}")
                print("-"*80)
                print(chunk.text)
                print("="*80 + "\n")
            else:
                print(f"Invalid: choose 1-{len(response.sources)}")
        except ValueError:
            if choice.lower() not in ['c', 'continue']:
                print("Invalid input. Enter a number or 'c' to continue.")



def main():
    """Run interactive RAG demo."""
    print("\n" + "="*80)
    print("UPS RAG SYSTEM - Interactive Demo")
    print("="*80)
    print("Configuration: GTE-Large + Reranking + Ollama")
    print("Type 'quit' or 'exit' to stop")
    print("="*80 + "\n")
    
    # Check if we have arguments for model choice
    model = "gemma2:2b"
    if len(sys.argv) > 1:
        model = sys.argv[1]
        logger.info(f"Using model from args: {model}")
    
    # Setup pipeline
    try:
        pipeline = setup_pipeline(model_choice=model)
    except Exception as e:
        logger.error(f"Setup failed: {e}")
        print(f"\nERROR: Failed to set up pipeline: {e}")
        print("\nTroubleshooting:")
        print("1. Run ingestion: python scripts/ingest_ups_document.py")
        print("2. Check Ollama: ollama list")
        print("3. Verify vector store: data/vector_stores/milvus_gte_large.db")
        return
    
    # Interactive loop
    while True:
        try:
            # Get question
            question = input("\nYour question: ").strip()
            
            if not question:
                continue
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            # Query pipeline
            print("\nProcessing...")
            response = pipeline.query(question)
            
            # Print response
            print_response(response)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Query failed: {e}")
            print(f"\nERROR: {e}")


if __name__ == "__main__":
    main()
