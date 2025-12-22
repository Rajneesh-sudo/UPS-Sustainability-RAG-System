#!/usr/bin/env python3
"""Test script to verify query caching is working."""

import time
from app import query_rag

def test_caching():
    """Test that repeated queries are cached."""
    
    test_question = "What is UPS's carbon neutrality goal?"
    
    print(f"Testing query caching...\n")
    print(f"Question: {test_question}\n")
    
    # First query (cache miss)
    print("=" * 60)
    print("QUERY 1 (Expected: Cache MISS - full execution)")
    print("=" * 60)
    start = time.time()
    result1 = query_rag(test_question)
    time1 = time.time() - start
    print(f"✓ Query 1 completed in {time1:.2f} seconds")
    print(f"✓ Answer length: {len(result1[0])} chars\n")
    
    # Check cache stats
    cache_info = query_rag.cache_info()
    print(f"Cache Statistics after Query 1:")
    print(f"  - Hits: {cache_info.hits}")
    print(f"  - Misses: {cache_info.misses}")
    print(f"  - Current size: {cache_info.currsize}")
    print(f"  - Max size: {cache_info.maxsize}")
    print()
    
    # Second query (cache hit)
    print("=" * 60)
    print("QUERY 2 (Expected: Cache HIT - instant return)")
    print("=" * 60)
    start = time.time()
    result2 = query_rag(test_question)
    time2 = time.time() - start
    print(f"✓ Query 2 completed in {time2:.2f} seconds")
    print(f"✓ Answer length: {len(result2[0])} chars\n")
    
    # Check cache stats again
    cache_info = query_rag.cache_info()
    print(f"Cache Statistics after Query 2:")
    print(f"  - Hits: {cache_info.hits}")
    print(f"  - Misses: {cache_info.misses}")
    print(f"  - Current size: {cache_info.currsize}")
    print(f"  - Max size: {cache_info.maxsize}")
    print()
    
    # Verify results
    print("=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    
    # Check if results are identical
    if result1 == result2:
        print("✓ Results are identical (cache working correctly)")
    else:
        print("✗ Results differ (cache may not be working)")
    
    # Check timing (second should be much faster)
    speedup = time1 / time2 if time2 > 0 else float('inf')
    print(f"\nTiming Analysis:")
    print(f"  - Query 1: {time1:.2f}s (cache miss)")
    print(f"  - Query 2: {time2:.2f}s (cache hit)")
    print(f"  - Speedup: {speedup:.0f}x faster")
    
    if speedup > 100:
        print(f"\n✅ CACHING IS WORKING! Query 2 was {speedup:.0f}x faster!")
    elif speedup > 10:
        print(f"\n⚠️  PARTIAL CACHING: Query 2 was {speedup:.0f}x faster (expected >100x)")
    else:
        print(f"\n❌ CACHING NOT WORKING: Query 2 should be much faster")
    
    # Test with different question
    print("\n" + "=" * 60)
    print("QUERY 3 (Different question - expected cache miss)")
    print("=" * 60)
    different_question = "How many packages does UPS deliver per day?"
    start = time.time()
    result3 = query_rag(different_question)
    time3 = time.time() - start
    print(f"✓ Query 3 completed in {time3:.2f} seconds")
    
    cache_info = query_rag.cache_info()
    print(f"\nFinal Cache Statistics:")
    print(f"  - Hits: {cache_info.hits}")
    print(f"  - Misses: {cache_info.misses}")
    print(f"  - Current size: {cache_info.currsize}")
    print(f"  - Max size: {cache_info.maxsize}")
    print(f"  - Hit rate: {cache_info.hits / (cache_info.hits + cache_info.misses) * 100:.1f}%")

if __name__ == "__main__":
    test_caching()
