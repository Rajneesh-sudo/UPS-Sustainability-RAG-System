#!/usr/bin/env python3
"""Select diverse subset of queries from golden dataset for Phase 7 evaluation.

Ensures diversity across:
- Question types (what, how, why, when, table-data)
- Topics (emissions, sustainability, governance, logistics)
- Difficulty (simple factual, complex multi-part, calculations)
"""

import json
from pathlib import Path
from typing import List, Dict

def load_golden_dataset() -> List[Dict]:
    """Load full golden dataset."""
    dataset_path = "data/golden_dataset_phase4/golden_dataset.json"  # Phase 4 golden dataset
    with open(dataset_path) as f:
        data = json.load(f)
    return data.get("entries", data)

def select_diverse_queries(entries: List[Dict], n: int = 20) -> List[Dict]:
    """Select N diverse queries covering different dimensions.
    
    Strategy:
    - Mix of question types (what/how/why/when)
    - Mix of topics (emissions, governance, sustainability, etc.)
    - Mix of difficulty (simple, medium, complex)
    - Include table-data questions (numbers, percentages)
    """
    
    # Strategies for diversity
    selected = []
    used_indices = set()
    
    # 1. Emissions/Climate (5 queries) - Core topic
    climate_keywords = ['emission', 'carbon', 'climate', 'ghg', 'co2', 'scope']
    for i, e in enumerate(entries):
        if len(selected) >= 5:
            break
        if any(kw in e['query'].lower() for kw in climate_keywords):
            selected.append(e)
            used_indices.add(i)
    
    # 2. Sustainability initiatives (3 queries)
    sustainability_keywords = ['sustainability', 'renewable', 'alternative fuel', 'electric']
    for i, e in enumerate(entries):
        if len(selected) >= 8:
            break
        if i in used_indices:
            continue
        if any(kw in e['query'].lower() for kw in sustainability_keywords):
            selected.append(e)
            used_indices.add(i)
    
    # 3. Governance/Strategy (3 queries)
    governance_keywords = ['board', 'governance', 'oversight', 'committee', 'strategy']
    for i, e in enumerate(entries):
        if len(selected) >= 11:
            break
        if i in used_indices:
            continue
        if any(kw in e['query'].lower() for kw in governance_keywords):
            selected.append(e)
            used_indices.add(i)
    
    # 4. Table/Numerical data (4 queries) - Important for data extraction
    number_keywords = ['percentage', 'percent', 'how much', 'how many', 'number of', 'total', 'increase', 'decrease']
    for i, e in enumerate(entries):
        if len(selected) >= 15:
            break
        if i in used_indices:
            continue
        if any(kw in e['query'].lower() for kw in number_keywords):
            selected.append(e)
            used_indices.add(i)
    
    # 5. Fill remaining with diverse questions (5 queries)
    step = max(1, len(entries) // (n - len(selected)))
    for i in range(0, len(entries), step):
        if len(selected) >= n:
            break
        if i not in used_indices:
            selected.append(entries[i])
            used_indices.add(i)
    
    return selected[:n]

def main():
    # Load dataset
    entries = load_golden_dataset()
    print(f"Total queries in golden dataset: {len(entries)}")
    
    # Select diverse subset
    selected = select_diverse_queries(entries, n=20)
    
    # Save to Phase 7 directory
    output_dir = Path("experiments/phase7")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / "evaluation_queries.json"
    with open(output_path, "w") as f:
        json.dump({
            "metadata": {
                "total_golden_dataset": len(entries),
                "selected_count": len(selected),
                "selection_strategy": "diverse_sampling"
            },
            "queries": selected
        }, f, indent=2)
    
    print(f"\nSelected {len(selected)} diverse queries")
    print(f"Saved to: {output_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("SELECTED QUERIES SUMMARY")
    print("="*80)
    for i, q in enumerate(selected, 1):
        query_preview = q['query'][:70] + "..." if len(q['query']) > 70 else q['query']
        print(f"{i:2d}. {query_preview}")
    print("="*80)

if __name__ == "__main__":
    main()
