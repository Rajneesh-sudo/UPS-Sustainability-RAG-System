#!/usr/bin/env python3
"""Test RAG pipeline with table-based questions."""

from scripts.rag_demo import setup_pipeline

# Table-related questions
table_questions = [
    "What were UPS's scope 1 emissions in 2024?",
    "How much did UPS's renewable electricity usage change from 2023 to 2024?",
    "What percentage of UPS's fleet is alternative fuel vehicles?",
]

print("\n" + "="*80)
print("RAG PIPELINE - TABLE DATA TEST")
print("="*80 + "\n")

# Setup with Gemma (faster)
print("Setting up pipeline with gemma2:2b...")
pipeline = setup_pipeline(model_choice="gemma2:2b")

# Test each question
for i, question in enumerate(table_questions, 1):
    print(f"\n{'='*80}")
    print(f"TABLE QUESTION {i}/3:")
    print(f"{'='*80}")
    print(f"Q: {question}\n")
    
    try:
        response = pipeline.query(question, top_k=5)
        
        print(f"A: {response.answer}\n")
        print(f"Citations: {response.citations}")
        print(f"Time: {response.total_time_ms:.0f}ms (gen: {response.generation_time_ms:.0f}ms)")
        
        # Show which chunks were retrieved
        print(f"\nRetrieved chunks:")
        for j, chunk in enumerate(response.sources[:3], 1):
            chunk_type = chunk.metadata.chunk_type
            print(f"  {j}. [{chunk.metadata.chunk_id}] ({chunk_type})")
            
    except Exception as e:
        print(f"ERROR: {e}")

print(f"\n{'='*80}")
print("TABLE TEST COMPLETE")
print("="*80 + "\n")
