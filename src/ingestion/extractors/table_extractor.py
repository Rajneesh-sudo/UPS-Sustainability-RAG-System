"""Table extraction using pdfplumber.

Extracts tables from PDF files with both structured and semantic representations.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path

import pdfplumber
from loguru import logger

from src.core.interfaces import BaseLLM


class Table(Dict):
    """Table data structure."""
    
    def __init__(
        self,
        page: int,
        headers: List[str],
        rows: List[List[str]],
        caption: Optional[str] = None,
        structured_repr: Optional[Dict] = None,
        semantic_repr: Optional[str] = None,
    ):
        """Initialize table.
        
        Args:
            page: Page number where table appears
            headers: Column headers
            rows: Table rows
            caption: Optional table caption
            structured_repr: Structured representation (for SQL/filtering)
            semantic_repr: Semantic representation (for embedding)
        """
        super().__init__(
            page=page,
            headers=headers,
            rows=rows,
            caption=caption,
            structured_repr=structured_repr or self._create_structured(),
            semantic_repr=semantic_repr,
        )
    
    def _create_structured(self) -> Dict[str, Any]:
        """Create structured representation."""
        return {
            "headers": self["headers"],
            "rows": self["rows"],
            "row_count": len(self["rows"]),
            "col_count": len(self["headers"]),
        }


class TableExtractor:
    """Extract tables from PDF with dual representation."""
    
    def __init__(self, llm: Optional[BaseLLM] = None):
        """Initialize table extractor.        
        
        Args:
            llm: Optional LLM for semantic description generation
        """
        self.llm = llm
        logger.info("Initialized TableExtractor")
    
    def extract(self, pdf_path: Path) -> List[Table]:
        """Extract all tables from PDF.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of Table objects
        """
        tables = []
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    page_tables = page.extract_tables()
                    
                    for table_data in page_tables:
                        if not table_data or len(table_data) < 2:
                            continue  # Skip empty or single-row tables
                        
                        # First row as headers
                        headers = table_data[0]
                        rows = table_data[1:]
                        
                        # Create table object
                        table = Table(
                            page=page_num,
                            headers=headers,
                            rows=rows,
                        )
                        
                        # Generate semantic representation if LLM available
                        if self.llm:
                            table["semantic_repr"] = self._generate_semantic_repr(table)
                        
                        tables.append(table)
            
            logger.success(f"Extracted {len(tables)} tables from {pdf_path.name}")
            
            return tables
            
        except Exception as e:
            logger.error(f"Table extraction error: {e}")
            raise
    
    def _generate_semantic_repr(self, table: Table) -> str:
        """Generate semantic description of table using LLM.
        
        Args:
            table: Table object
            
        Returns:
            Natural language description
        """
        if not self.llm:
            return ""
        
        # Format table as text
        table_text = self._format_table_as_text(table)
        
        prompt = f"""Analyze this table and provide a clear, concise description that captures:
1. What the table shows
2. Key data points and trends
3. Important values or patterns

Table:
{table_text}

Provide a 2-3 sentence summary."""
        
        try:
            description = self.llm.generate(
                prompt=prompt,
                temperature=0.3,  # Low temperature for factual description
                max_tokens=200,
            )
            
            return description.strip()
            
        except Exception as e:
            logger.warning(f"Failed to generate semantic description: {e}")
            return ""
    
    def _format_table_as_text(self, table: Table) -> str:
        """Format table as readable text.
        
        Args:
            table: Table object
            
        Returns:
            Formatted text representation
        """
        lines = []
        
        # Headers
        lines.append(" | ".join(table["headers"]))
        lines.append("-" * 60)
        
        # Rows (limit to first 5 for LLM context)
        for row in table["rows"][:5]:
            lines.append(" | ".join(str(cell) for cell in row))
        
        if len(table["rows"]) > 5:
            lines.append(f"... ({len(table['rows']) - 5} more rows)")
        
        return "\n".join(lines)
