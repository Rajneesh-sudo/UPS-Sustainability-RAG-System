# Table Handling in Golden Dataset Generation

## Overview

The dataset generation script now supports **proper table extraction** with dual representation:
- **Structured**: Headers, rows, columns (for filtering/SQL-like queries)
- **Semantic**: LLM-generated natural language description (for embedding/search)

---

## How It Works

### 1. Text Extraction (Always)
```python
pdf_extractor = PDFExtractor()
pages = pdf_extractor.extract(pdf_path)
# Chunks text with RecursiveChunking (512 chars)
```

### 2. Table Extraction (Optional with --extract-tables)
```python
table_extractor = TableExtractor(llm=llm)
tables = table_extractor.extract(pdf_path)
```

**What happens:**
- `pdfplumber` detects tables in PDF
- Extracts structured data (headers, rows, columns)
- LLM generates semantic description:
  - "This table shows UPS emissions from 2020-2024"
  - "Scope 1 decreased 12%, Scope 2 decreased 10%"

### 3. Dual Representation
```python
table_chunk = {
    "text": "Emissions decreased 11% from 2020-2024...",  # For LLM
    "structured_data": {
        "headers": ["Year", "Scope 1", "Scope 2"],
        "rows": [["2020", "12500", "8300"], ...]
    },
    "chunk_type": "table",
    "tables_required": True  # Marks this as table query
}
```

---

## Usage Commands

### Without Tables (Text Only - Faster)
```bash
python scripts/generate_golden_dataset.py \
    --pdf-path "YOUR_PDF.pdf" \
    --tier1-count 100 \
    --model gpt-4o
```

### With Tables (Dual Representation - Better Quality)
```bash
python scripts/generate_golden_dataset.py \
    --pdf-path "YOUR_PDF.pdf" \
    --tier1-count 100 \
    --model gpt-4o \
    --extract-tables  # Enable table extraction
```

---

## Impact on Dataset Quality

### Without `--extract-tables`
```json
{
  "query": "What were the emissions in 2020?",
  "ground_truth_answer": "Unclear from malformed text",
  "query_type": "factual",
  "tables_required": false  // WRONG - actually needs table
}
```

### With `--extract-tables`
```json
{
  "query": "What were UPS's Scope 1 emissions in 2020?",
  "ground_truth_answer": "12,500 MT CO2e based on emissions table",
  "query_type": "table_based",
  "difficulty": "easy",
  "tables_required": true  // CORRECT
}
```

---

## Cost Considerations

**Additional cost for table extraction:**
- Each table → 1 LLM call for semantic description
- Model: Uses same model as query generation (gpt-4o or gpt-4o-mini)
- Typical: 5-10 tables per report = 5-10 extra API calls

**Example cost:**
- Without tables: ~$1-2 for 100 queries
- With tables: ~$1.50-2.50 for 100 queries + 10 tables

**Worth it?** YES - Table queries are critical for sustainability reports!

---

## Testing

### Quick Test (5 pages with tables)
```bash
python scripts/generate_golden_dataset.py \
    --pdf-path "YOUR_PDF.pdf" \
    --tier1-count 10 \
    --max-pages 5 \
    --model gpt-4o-mini \
    --extract-tables \
    --output-dir data/test_with_tables
```

Look for:
```
Found X tables in PDF
Created X table chunks
Total chunks: Y (Z text + X tables)
```

---

## Output Structure

The generated dataset will include queries like:

**Text Queries:**
```json
{
  "query": "What is UPS's carbon neutrality target year?",
  "tables_required": false
}
```

**Table Queries:**
```json
{
  "query": "How much did Scope 1 emissions decrease from 2020 to 2024?",
  "tables_required": true,
  "query_type": "table_based",
  "source_pages": [13],
  "relevant_chunks": ["table_13_0"]
}
```

---

## Recommended Workflow

1. **Test without tables first (fast)**
   ```bash
   # Verify PDF processing works
   --tier1-count 10 --max-pages 5
   ```

2. **Test with tables (verify extraction)**
   ```bash
   # Check if tables are detected
   --extract-tables --max-pages 10
   ```

3. **Production run (full dataset)**
   ```bash
   # Generate complete dataset with tables
   --extract-tables --tier1-count 100
   ```

---

## What You Get

✅ **Better coverage**: Both text and table queries  
✅ **Accurate labeling**: `tables_required` flag works  
✅ **Dual representation**: Can test structured vs semantic search  
✅ **Quality metrics**: Measure table-specific retrieval performance

This is essential for RAG systems on business/sustainability documents!
