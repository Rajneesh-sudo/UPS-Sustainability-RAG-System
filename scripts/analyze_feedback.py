#!/usr/bin/env python3
"""Analyze user feedback to identify improvement opportunities.

Loads feedback from data/feedback/user_feedback.json and generates insights.
"""

import json
from pathlib import Path
from collections import Counter


def analyze_feedback():
    """Analyze collected user feedback."""
    
    feedback_file = Path("data/feedback/user_feedback.json")
    
    if not feedback_file.exists():
        print("No feedback file found. Collect some feedback first!")
        return
    
    with open(feedback_file) as f:
        data = json.load(f)
    
    feedback_entries = data.get("feedback", [])
    
    if not feedback_entries:
        print("No feedback entries yet.")
        return
    
    print("\n" + "="*80)
    print("FEEDBACK ANALYSIS")
    print("="*80)
    print(f"Total feedback entries: {len(feedback_entries)}")
    
    # Rating distribution
    ratings = [e["rating"] for e in feedback_entries]
    avg_rating = sum(ratings) / len(ratings)
    rating_dist = Counter(ratings)
    
    print(f"\nAverage Rating: {avg_rating:.2f}/5.0")
    print("\nRating Distribution:")
    for rating in sorted(rating_dist.keys(), reverse=True):
        count = rating_dist[rating]
        bar = "█" * count
        print(f"  {rating} stars: {bar} ({count})")
    
    # Low-rated queries (1-2 stars)
    low_rated = [e for e in feedback_entries if e["rating"] <= 2]
    if low_rated:
        print(f"\n⚠️  Low-Rated Answers ({len(low_rated)}):")
        for entry in low_rated[:5]:  # Top 5
            print(f"\n  Q: {entry['question'][:70]}...")
            print(f"  Rating: {entry['rating']}/5")
            if entry.get("comments"):
                print(f"  Feedback: {entry['comments'][:100]}...")
    
    # Common feedback themes
    comments = [e["comments"] for e in feedback_entries if e.get("comments")]
    if comments:
        print(f"\nUser Comments ({len(comments)} with feedback):")
        for i, comment in enumerate(comments[:5], 1):
            print(f"\n  {i}. {comment[:150]}...")
    
    # High-rated queries (4-5 stars)
    high_rated = [e for e in feedback_entries if e["rating"] >= 4]
    print(f"\n✓ High-Rated Answers: {len(high_rated)} ({len(high_rated)/len(feedback_entries):.0%})")
    
    print("\n" + "="*80)
    print("\nRECOMMENDATIONS:")
    
    if avg_rating < 3.5:
        print("- Low average rating - review prompts and retrieval quality")
    
    if low_rated:
        print(f"- {len(low_rated)} low-rated queries - analyze for common patterns")
        print("- Check if retrieval is returning relevant chunks")
        print("- Consider improving prompt for better relevance")
    
    if len(high_rated) / len(feedback_entries) > 0.7:
        print("- Strong performance! Consider deploying to production")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    analyze_feedback()
