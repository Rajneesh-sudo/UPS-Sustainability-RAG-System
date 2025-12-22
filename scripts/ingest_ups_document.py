#!/usr/bin/env python3
"""Ingest UPS document into vector stores for all embedding models.

Simple script:
1. Extract chunks from UPS PDF
2. For each model, embed and insert into Milvus
3. Report stats

No fancy patterns - just get data into vectors stores.
"""

import json
from pathlib import Path
from loguru import logger

from src.ingestion.extractors.pdf_extractor import PDFExtractor
from src.ingestion.chunking.recursive import RecursiveChunking
from src.embedding.models.gte_large import GTELarge
from src.embedding.models.e5_large import E5Large
from src.embedding.models.bge_m3 import BGEM3
from src.embedding.models.minilm import MiniLM
from src.vectorstore.milvus_store import MilvusLiteStore


def extract_chunks(pdf_path: Path, output_path: Path):
    """Extract chunks from PDF and save to JSON.
    
    Args:
        pdf_path: Path to UPS PDF
        output_path: Where to save chunks JSON
        
    Returns:
        List of chunks
    """
    logger.info(f"Extracting chunks from {pdf_path}")
    
    # Extract text
    extractor = PDFExtractor()
    result = extractor.extract(pdf_path)  # Returns dict
    pages = result["pages"]  # List of dicts with 'page', 'text'
    logger.info(f"Extracted {len(pages)} pages")
    
    # Chunk text
    chunker = RecursiveChunking(max_chunk_size=512, overlap=50)
    
    all_chunks = []
    for page_dict in pages:
        # Use simple page_X_chunk_Y format to match golden dataset
        page_num = page_dict["page"]
        metadata = {
            "source_file": "ups_gri_report",  # Simplified
            "page": page_num
        }
        page_chunks = chunker.chunk(page_dict["text"], metadata)
        
        # Renumber chunks to match golden dataset format: page_1_chunk_0, page_1_chunk_1, etc.
        for chunk_idx, chunk in enumerate(page_chunks):
            chunk.metadata.chunk_id = f"page_{page_num}_chunk_{chunk_idx}"
            all_chunks.append(chunk)
    
    logger.info(f"Created {len(all_chunks)} chunks")
    
    # Save chunks
    chunks_data = [
        {
            "text": chunk.text,
            "metadata": chunk.metadata.__dict__  # Convert to dict
        }
        for chunk in all_chunks
    ]
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(chunks_data, f, indent=2)
    
    logger.info(f"Saved chunks to {output_path}")
    return all_chunks


def ingest_for_model(model_name: str, embedding_model, chunks, db_dir: Path):
    """Ingest chunks for one embedding model.
    
    Args:
        model_name: Model identifier (e.g., "nv_embed")
        embedding_model: Embedding model instance
        chunks: List of chunks to ingest
        db_dir: Directory for vector databases
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Ingesting for {model_name}")
    logger.info(f"{'='*60}")
    
    # Create vector store
    db_path = db_dir / f"milvus_{model_name}.db"
    store = MilvusLiteStore(
        db_path=str(db_path),
        collection_name=f"ups_{model_name}",
        embedding_dim=embedding_model.embedding_dim
    )
    
    logger.info(f"Embedding {len(chunks)} chunks (dim={embedding_model.embedding_dim})")
    
    # Embed all chunks
    texts = [chunk.text for chunk in chunks]
    embeddings = embedding_model.embed(texts)
    
    logger.info(f"Embeddings shape: {embeddings.shape}")
    
    # Insert into vector store
    store.insert(embeddings, chunks)
    
    # Verify
    count = store.count()
    logger.info(f"Verified: {count} vectors in store")
    
    return count


def main():
    """Main ingestion pipeline."""
    logger.info("Starting UPS document ingestion")
    
    # Paths
    pdf_path = Path("data/raw/AI Enginner Use Case Document.pdf")  # Actual file we have
    chunks_path = Path("data/processed/ups_chunks.json")
    db_dir = Path("data/vector_stores")
    db_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Extract chunks (or load if exists)
    if chunks_path.exists():
        logger.info(f"Loading existing chunks from {chunks_path}")
        with open(chunks_path) as f:
            chunks_data = json.load(f)
        
        # Reconstruct chunks
        from src.core.interfaces import Chunk
        chunks = [Chunk(text=c["text"], metadata=c["metadata"]) 
                  for c in chunks_data]
        logger.info(f"Loaded {len(chunks)} chunks")
    else:
        if not pdf_path.exists():
            logger.error(f"PDF not found: {pdf_path}")
            logger.info("Please place PDF at: data/2024-UPS-GRI-Report.pdf")
            return
        
        chunks = extract_chunks(pdf_path, chunks_path)
    
    # Step 2: Initialize models
    logger.info("\nInitializing embedding models...")
    
    models = {
        "minilm": MiniLM(device="cpu"),
        "bge_m3": BGEM3(device="cpu"),
        "e5_large": E5Large(device="cpu"),
        "gte_large": GTELarge(device="cpu"),
    }
    
    # Step 3: Ingest for each model
    results = {}
    for model_name, model in models.items():
        try:
            count = ingest_for_model(model_name, model, chunks, db_dir)
            results[model_name] = count
        except Exception as e:
            logger.error(f"Failed to ingest {model_name}: {e}")
            results[model_name] = 0
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("INGESTION COMPLETE")
    logger.info("="*60)
    for model_name, count in results.items():
        logger.info(f"  {model_name:15s}: {count:,} vectors")
    logger.info("="*60)


if __name__ == "__main__":
    main()
