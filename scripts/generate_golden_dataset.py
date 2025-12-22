"""CLI script to generate golden dataset from UPS GRI Report.

Usage:
    python scripts/generate_golden_dataset.py --pdf-path data/raw/ups_gri_report.pdf
"""

import argparse
from pathlib import Path
import os

from dotenv import load_dotenv
from loguru import logger

from src.evaluation.golden_dataset import GoldenDataset, QueryType, Difficulty
from src.evaluation.query_generator import SyntheticQueryGenerator
from src.generation.providers.openai_provider import OpenAILLM
from src.generation.providers.claude_provider import ClaudeLLM
from src.generation.providers.ollama_provider import OllamaLLM
from src.ingestion.extractors.pdf_extractor import PDFExtractor
from src.ingestion.extractors.table_extractor import TableExtractor
from src.ingestion.chunking.recursive import RecursiveChunking


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate golden dataset from UPS GRI Report PDF"
    )
    parser.add_argument(
        "--pdf-path",
        type=Path,
        required=True,
        help="Path to UPS GRI Report PDF file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/golden_dataset"),
        help="Output directory for generated datasets",
    )
    parser.add_argument(
        "--tier1-count",
        type=int,
        default=100,
        help="Number of queries for Tier 1 (GPT-4o generated)",
    )
    parser.add_argument(
        "--negative-count",
        type=int,
        default=20,
        help="Number of negative examples",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="openai",
        choices=["openai", "claude", "ollama"],
        help="LLM provider to use",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Model name (e.g., gpt-4o, claude-3-5-sonnet-20241022, qwen3:30b). If not specified, uses provider default.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for diversity",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Maximum chunk size in characters",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Maximum pages to process (for testing, None = all pages)",
    )
    parser.add_argument(
        "--extract-tables",
        action="store_true",
        help="Extract tables with pdfplumber and generate semantic descriptions",
    )
    return parser.parse_args()


def main():
    """Main execution function."""
    load_dotenv()
    args = parse_args()
    
    # Validate PDF exists
    if not args.pdf_path.exists():
        logger.error(f"PDF file not found: {args.pdf_path}")
        logger.info("Please provide a valid PDF path using --pdf-path")
        return
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize LLM provider based on selection
    logger.info(f"Initializing {args.provider} provider...")
    
    if args.provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.error("OPENAI_API_KEY not found in environment")
            logger.info("Please set OPENAI_API_KEY in .env file")
            return
        
        model = args.model_name or "gpt-4o"
        llm = OpenAILLM(
            api_key=api_key,
            model=model,
            default_temperature=args.temperature,
        )
        logger.info(f"Using OpenAI model: {model}")
        
    elif args.provider == "claude":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            logger.error("ANTHROPIC_API_KEY not found in environment")
            logger.info("Please set ANTHROPIC_API_KEY in .env file")
            return
        
        model = args.model_name or "claude-3-5-sonnet-20241022"
        llm = ClaudeLLM(
            api_key=api_key,
            model=model,
            default_temperature=args.temperature,
        )
        logger.info(f"Using Claude model: {model}")
        
    elif args.provider == "ollama":
        model = args.model_name or "qwen3:30b"
        llm = OllamaLLM(
            model=model,
            default_temperature=args.temperature,
        )
        logger.info(f"Using Ollama model: {model}")
    
    logger.info(f"PDF: {args.pdf_path}")
    logger.info(f"Tier 1: {args.tier1_count} queries")
    logger.info(f"Negative examples: {args.negative_count}")
    
    # Extract PDF
    logger.info("Extracting PDF content...")
    extractor = PDFExtractor()
    pdf_data = extractor.extract(args.pdf_path)
    
    total_pages = len(pdf_data["pages"])
    pages_to_process = args.max_pages if args.max_pages else total_pages
    logger.info(f"PDF has {total_pages} pages, processing {pages_to_process}")
    
    # Chunk extracted pages
    logger.info(f"Chunking pages (chunk_size={args.chunk_size})...")
    chunker = RecursiveChunking(max_chunk_size=args.chunk_size, overlap=50)
    
    all_chunks = []
    for page_data in pdf_data["pages"][:pages_to_process]:
        page_num = page_data["page"]
        text = page_data["text"]
        
        if not text.strip():
            continue
        
        # Create chunks from page
        metadata = {
            "source_file": args.pdf_path.name,
            "page": page_num,
        }
        
        page_chunks = chunker.chunk(text, metadata)
        
        # Convert Chunk objects to dict format for generator
        for idx, chunk in enumerate(page_chunks):
            chunk_dict = {
                "text": chunk.text,
                "page": page_num,
                "chunk_id": f"page_{page_num}_chunk_{idx}",
                "chunk_type": "text",
            }
            all_chunks.append(chunk_dict)
    
    logger.info(f"Created {len(all_chunks)} text chunks from {pages_to_process} pages")
    
    # Extract tables if enabled
    table_chunks = []
    if args.extract_tables:
        logger.info("Extracting tables with dual representation...")
        table_extractor = TableExtractor(llm=llm)
        
        try:
            tables = table_extractor.extract(args.pdf_path)
            logger.info(f"Found {len(tables)} tables in PDF")
            
            for idx, table in enumerate(tables):
                # Create chunk with dual representation
                table_chunk = {
                    "text": table.get("semantic_repr", "") or table.get("caption", "Table data"),
                    "page": table["page"],
                    "chunk_id": f"table_{table['page']}_{idx}",
                    "chunk_type": "table",
                    "structured_data": table["structured_repr"],
                    "tables_required": True,
                }
                table_chunks.append(table_chunk)
            
            logger.info(f"Created {len(table_chunks)} table chunks")
        except Exception as e:
            logger.warning(f"Table extraction failed: {e}")
            logger.info("Continuing with text-only chunks")
    
    # Combine text and table chunks
    all_chunks.extend(table_chunks)
    logger.info(f"Total chunks: {len(all_chunks)} ({len(all_chunks) - len(table_chunks)} text + {len(table_chunks)} tables)")
    
    if len(all_chunks) == 0:
        logger.error("No chunks created! PDF may be empty or unreadable")
        return
    
    # Initialize generator
    generator = SyntheticQueryGenerator(llm=llm)
    
    # Generate Tier 1: GPT-4o queries
    logger.info(f"Generating Tier 1 queries from {len(all_chunks)} chunks...")
    tier1_entries = generator.generate_from_chunks(
        chunks=all_chunks,
        max_queries=args.tier1_count,
    )
    
    logger.info(f"Generated {len(tier1_entries)} queries")
    
    tier1_dataset = GoldenDataset(
        name="UPS-GRI-Tier1",
        description="GPT-4o generated queries from UPS GRI Report",
        version="0.1.0",
        entries=tier1_entries,
    )
    
    tier1_path = args.output_dir / "tier1_gpt4o.json"
    tier1_dataset.save(tier1_path)
    logger.success(f"Saved Tier 1 dataset: {tier1_path}")
    
    # Generate Tier 3: Negative examples
    logger.info("Generating negative examples...")
    negative_entries = generator.generate_negative_examples(
        domain="UPS sustainability and GRI report",
        count=args.negative_count,
    )
    
    negative_dataset = GoldenDataset(
        name="UPS-GRI-Negative",
        description="Negative examples (out-of-scope queries)",
        version="0.1.0",
        entries=negative_entries,
    )
    
    negative_path = args.output_dir / "tier3_negative.json"
    negative_dataset.save(negative_path)
    logger.success(f"Saved negative examples: {negative_path}")
    
    # Combine all datasets
    all_entries = tier1_entries + negative_entries
    combined_dataset = GoldenDataset(
        name="UPS-GRI-Combined",
        description="Combined golden dataset for RAG evaluation",
        version="0.1.0",
        entries=all_entries,
    )
    
    combined_path = args.output_dir / "golden_dataset.json"
    combined_dataset.save(combined_path)
    logger.success(f"Saved combined dataset: {combined_path}")
    
    # Print statistics
    stats = combined_dataset.get_statistics()
    logger.info("\n=== Dataset Statistics ===")
    logger.info(f"Total entries: {stats['total_entries']}")
    logger.info(f"Tables required: {stats['tables_required']}")
    logger.info(f"Avg pages per query: {stats['avg_pages_per_query']:.1f}")
    logger.info("\nBy query type:")
    for qtype, count in stats['by_type'].items():
        if count > 0:
            logger.info(f"  {qtype}: {count}")
    logger.info("\nBy difficulty:")
    for diff, count in stats['by_difficulty'].items():
        if count > 0:
            logger.info(f"  {diff}: {count}")
    
    logger.success("Golden dataset generation complete!")
    logger.info(f"Output directory: {args.output_dir.absolute()}")


if __name__ == "__main__":
    main()
