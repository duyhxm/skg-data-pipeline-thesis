#!/usr/bin/env python3
"""
Join sampled record IDs with paper metadata from neurips_arxiv_final.jsonl.

This script:
1. Reads neurips_arxiv_final.jsonl and extracts paper_id, title, abstract
2. Reads sampled_records.csv and gets record_id
3. Joins on record_id = paper_id (intersection)
4. Exports result as CSV with columns: openreview_id, title, abstract
"""

import json
import sys
from pathlib import Path

import pandas as pd


def main():
    # Define paths
    jsonl_path = Path(
        "/home/duyhxm/01-projects/graduation-thesis/skg-data-pipeline/data/01_processed/neurips_arxiv_final.jsonl"
    )
    sampled_csv_path = Path(
        "/home/duyhxm/01-projects/graduation-thesis/skg-data-pipeline/data/07_experiments/labeling_sampling/fixed_100_test_001/artifacts/sampled_records.csv"
    )
    output_dir = Path(
        "/home/duyhxm/01-projects/graduation-thesis/skg-data-pipeline/data/07_experiments/labeling_sampling/fixed_100_test_001/artifacts"
    )
    output_path = output_dir / "joined_papers_with_metadata.csv"

    print(f"Reading JSONL from: {jsonl_path}")
    print(f"Reading sampled records from: {sampled_csv_path}")
    print(f"Will save output to: {output_path}")

    # Step 1: Read sampled records and get record_ids
    print("\n[1/3] Loading sampled record IDs...")
    sampled_df = pd.read_csv(sampled_csv_path)
    sampled_ids = set(sampled_df["record_id"].unique())
    print(f"Loaded {len(sampled_ids)} unique record IDs from sampled records")

    # Step 2: Read JSONL and extract paper metadata
    print("\n[2/3] Loading paper metadata from JSONL...")
    papers = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                record = json.loads(line)
                paper_id = record.get("paper_id")
                if paper_id:
                    papers[paper_id] = {
                        "title": record.get("title", ""),
                        "abstract": record.get("abstract", ""),
                    }
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue

    print(f"Loaded metadata for {len(papers)} papers")

    # Step 3: Join on intersection and create output
    print("\n[3/3] Joining sampled records with paper metadata...")
    matched_records = []
    unmatched_ids = []

    for record_id in sampled_ids:
        if record_id in papers:
            matched_records.append(
                {
                    "openreview_id": record_id,
                    "title": papers[record_id]["title"],
                    "abstract": papers[record_id]["abstract"],
                }
            )
        else:
            unmatched_ids.append(record_id)

    print(f"Matched: {len(matched_records)} records")
    if unmatched_ids:
        print(f"Unmatched: {len(unmatched_ids)} record IDs not found in paper metadata")
        if len(unmatched_ids) <= 10:
            print(f"  Unmatched IDs: {unmatched_ids}")

    # Step 4: Save to CSV
    result_df = pd.DataFrame(matched_records)
    result_df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\n✓ Saved {len(result_df)} records to: {output_path}")

    # Display summary
    print(f"\nOutput CSV columns: {list(result_df.columns)}")
    print(f"Output CSV shape: {result_df.shape}")
    print("\nFirst 3 rows:")
    print(result_df.head(3).to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
        sys.exit(1)
