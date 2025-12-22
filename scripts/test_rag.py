#!/usr/bin/env python3
"""Quick test script for RAG pipeline."""

import sys
from scripts.rag_demo import setup_pipeline

# Sample questions
test_questions = [
    "What is UPS's carbon neutrality goal?",
    "What are UPS's main sustainability initiatives?",
    "How does UPS measure environmental performance?"
]

def main():
    print("\n" + "="*80)
    print("RAG PIPELINE - QUICK TEST")
    print("="*80 + "\n")
    
    # Setup
    print("Setting up pipeline...")
    try:
        pipeline = setup_pipeline(model_choice="llama3.1:8b")
    except Exception as e:
        print(f"ERROR: Setup failed: {e}")
        return
    
    # Test each question
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*80}")
        print(f"TEST {i}/3: {question}")
        print("="*80)
        
        try:
            response = pipeline.query(question, top_k=5)
            
            print(f"\nANSWER ({len(response.answer)} chars):")
            print(response.answer[:300] + "..." if len(response.answer) > 300 else response.answer)
            
            print(f"\nSources: {len(response.sources)} chunks retrieved")
            print(f"Citations: {len(response.citations)} - {response.citations[:3]}")
            
            print(f"\nTiming:")
            print(f"   - Retrieval: {response.retrieval_time_ms:.0f}ms")
            print(f"   - Generation: {response.generation_time_ms:.0f}ms")
            print(f"   - Total: {response.total_time_ms:.0f}ms")
            
            # Check if meets target
            if response.total_time_ms < 2000:
                print(f"   PASS: Under 2sec target!")
            else:
                print(f"   WARNING: Over 2sec target")
                
        except Exception as e:
            print(f"ERROR: Query failed: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*80}")
    print("TEST COMPLETE")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
