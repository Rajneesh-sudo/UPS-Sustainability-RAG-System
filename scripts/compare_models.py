#!/usr/bin/env python3
"""Compare Gemma vs Llama responses side-by-side."""

from scripts.rag_demo import setup_pipeline

test_question = "What is UPS's carbon neutrality goal?"

print("\n" + "="*80)
print("MODEL COMPARISON: Gemma2:2b vs Llama3.1:8b")
print("="*80 + "\n")

# Test Gemma
print("Testing Gemma2:2b...")
pipeline_gemma = setup_pipeline(model_choice="gemma2:2b")
response_gemma = pipeline_gemma.query(test_question, top_k=5)

# Test Llama
print("\nTesting Llama3.1:8b...")
pipeline_llama = setup_pipeline(model_choice="llama3.1:8b")
response_llama = pipeline_llama.query(test_question, top_k=5)

# Compare
print("\n" + "="*80)
print("COMPARISON RESULTS")
print("="*80 + "\n")

print("QUESTION:", test_question)
print("\n" + "-"*80)
print("GEMMA2:2B ANSWER:")
print("-"*80)
print(response_gemma.answer)
print(f"\nCitations: {response_gemma.citations}")
print(f"Time: {response_gemma.total_time_ms:.0f}ms (gen: {response_gemma.generation_time_ms:.0f}ms)")

print("\n" + "-"*80)
print("LLAMA3.1:8B ANSWER:")
print("-"*80)
print(response_llama.answer)
print(f"\nCitations: {response_llama.citations}")
print(f"Time: {response_llama.total_time_ms:.0f}ms (gen: {response_llama.generation_time_ms:.0f}ms)")

print("\n" + "-"*80)
print("ANALYSIS:")
print("-"*80)
print(f"Answer similarity: {'SAME' if response_gemma.answer.strip() == response_llama.answer.strip() else 'DIFFERENT'}")
print(f"Citations match: {'YES' if set(response_gemma.citations) == set(response_llama.citations) else 'NO'}")
print(f"Speed winner: {'Gemma' if response_gemma.generation_time_ms < response_llama.generation_time_ms else 'Llama'}")
print(f"Speed difference: {abs(response_gemma.generation_time_ms - response_llama.generation_time_ms):.0f}ms")
print("="*80 + "\n")
