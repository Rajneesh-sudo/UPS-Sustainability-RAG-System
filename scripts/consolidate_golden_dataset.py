#!/usr/bin/env python3
"""Consolidate production golden dataset for Phase 4 evaluation.

Combines:
- Tier 1: 100 queries (Qwen 3:30b)
- Tier 2: 20 cross-validation (Llama 3.1:8b)  
- Tier 3: 20 negative examples (GPT-4o-mini)

Output: data/golden_dataset_phase4/
"""

from pathlib import Path
from src.evaluation.golden_dataset import GoldenDataset

# Load all tiers
tier1 = GoldenDataset.load(Path("data/production_qwen/tier1_gpt4o.json"))
tier2 = GoldenDataset.load(Path("data/tier2_llama/tier1_gpt4o.json"))
tier3 = GoldenDataset.load(Path("data/tier3_negatives/tier3_negative.json"))

print(f"Tier 1 (Qwen 3:30b): {len(tier1.entries)} queries")
print(f"Tier 2 (Llama 3.1): {len(tier2.entries)} queries")
print(f"Tier 3 (Negatives): {len(tier3.entries)} queries")

# Combine all three tiers
combined_entries = tier1.entries + tier2.entries + tier3.entries

# Create consolidated dataset
golden_dataset = GoldenDataset(
    name="UPS-GRI-Phase4-Golden-Dataset",
    description="Production golden dataset for Phase 4 RAG evaluation. "
                "Includes 100 base queries (Qwen 3:30b), 20 cross-validation queries (Llama 3.1), "
                "and 20 negative examples (GPT-4o-mini).",
    version="1.0.0",
    entries=combined_entries
)

# Save consolidated dataset
output_dir = Path("data/golden_dataset_phase4")
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "golden_dataset.json"
golden_dataset.save(output_path)

print(f"\nSaved consolidated dataset: {output_path}")
print(f"Total entries: {len(golden_dataset.entries)}")

# Print statistics
stats = golden_dataset.get_statistics()
print("\n=== Dataset Statistics ===")
print(f"Total entries: {stats['total_entries']}")
print(f"Tables required: {stats['tables_required']}")
print(f"Avg pages per query: {stats['avg_pages_per_query']:.1f}")

print("\nBy query type:")
for qtype, count in sorted(stats['by_type'].items()):
    if count > 0:
        print(f"  {qtype}: {count}")

print("\nBy difficulty:")
for diff, count in sorted(stats['by_difficulty'].items()):
    if count > 0:
        print(f"  {diff}: {count}")

# Save separate files for different use cases
tier1_only_path = output_dir / "tier1_only.json"
tier1.save(tier1_only_path)
print(f"\nSaved Tier 1 only: {tier1_only_path}")

negatives_only_path = output_dir / "negatives_only.json"
tier3.save(negatives_only_path)
print(f"Saved negatives only: {negatives_only_path}")

print("\nUse cases:")
print(f"  - Full evaluation: {output_path}")
print(f"  - Positive queries only: {tier1_only_path}")
print(f"  - Negative testing: {negatives_only_path}")
