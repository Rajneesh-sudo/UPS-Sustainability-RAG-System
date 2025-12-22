"""PDF extraction using pym

updf.

Extracts text content from PDF files while preserving page structure
and metadata.
"""

from typing import List, Dict, Any
from pathlib import Path

import fitz  # PyMuPDF
from loguru import logger

from src.core.interfaces import DocumentMetadata


class PDFExtractor:
    """Extract text and metadata from PDF files."""
    
    def __init__(self):
        """Initialize PDF extractor."""
        logger.info("Initialized PDFExtractor")
    
    def extract(self, pdf_path: Path) -> Dict[str, Any]:
        """Extract text and metadata from PDF.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dictionary with:
                - metadata: DocumentMetadata
                - pages: List of dicts with page number and text
        """
        try:
            doc = fitz.open(pdf_path)
            
            # Extract document metadata
            metadata = DocumentMetadata(
                title=doc.metadata.get("title", pdf_path.stem),
                filename=pdf_path.name,
                page_count=len(doc),
                created_at=doc.metadata.get("creationDate", ""),
                extra={
                    "author": doc.metadata.get("author", ""),
                    "subject": doc.metadata.get("subject", ""),
                    "producer": doc.metadata.get("producer", ""),
                },
            )
            
            # Extract text from each page
            pages = []
            for page_num, page in enumerate(doc, 1):
                text = page.get_text("text")
                
                pages.append({
                    "page": page_num,
                    "text": text.strip(),
                    "char_count": len(text),
                })
            
            doc.close()
            
            logger.success(f"Extracted {len(pages)} pages from {pdf_path.name}")
            
            return {
                "metadata": metadata,
                "pages": pages,
            }
            
        except Exception as e:
            logger.error(f"PDF extraction error: {e}")
            raise
    
    def extract_page(self, pdf_path: Path, page_num: int) -> str:
        """Extract text from a specific page.
        
        Args:
            pdf_path: Path to PDF file
            page_num: Page number (1-indexed)
            
        Returns:
            Extracted text
        """
        try:
            doc = fitz.open(pdf_path)
            
            if page_num < 1 or page_num > len(doc):
                raise ValueError(f"Page {page_num} out of range (1-{len(doc)})")
            
            page = doc[page_num - 1]  # 0-indexed
            text = page.get_text("text")
            
            doc.close()
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Page extraction error: {e}")
            raise
