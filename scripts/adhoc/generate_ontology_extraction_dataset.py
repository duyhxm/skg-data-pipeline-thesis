#!/usr/bin/env python3
"""
Generate ontology extraction dataset with prompts and ground truth structure.

This script:
1. Reads configuration with field mappings (placeholder -> CSV column)
2. Reads a base prompt template with placeholders like {{title}}, {{abstract}}
3. Reads input CSV data
4. For each row:
   - Replaces placeholders with actual data
   - Saves completed prompt to prompts/{openreview_id}.txt
   - Creates empty ground truth JSON to ground_truths/{openreview_id}.json
"""

import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Dict

import yaml


def load_config(config_path: Path) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_base_prompt(prompt_path: Path) -> str:
    """Load base prompt template."""
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


def replace_placeholders(
    template: str, data: Dict[str, str], mappings: Dict[str, str]
) -> str:
    """
    Replace placeholders in template with actual data.

    Args:
        template: Template string with placeholders like {{title}}
        data: Dictionary with actual data
        mappings: Dictionary mapping placeholders to CSV column names
                 e.g., {"{{title}}": "title", "{{abstract}}": "abstract"}
    """
    result = template

    for placeholder, column_name in mappings.items():
        if column_name in data:
            value = str(data[column_name])
            result = result.replace(placeholder, value)
        else:
            print(f"  Warning: Column '{column_name}' not found in data")

    return result


def ensure_clean_directory(dir_path: Path) -> None:
    """Delete and recreate directory (overwrite behavior)."""
    if dir_path.exists():
        print(f"  Removing existing directory: {dir_path}")
        shutil.rmtree(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    print(f"  Created directory: {dir_path}")


def main():
    # Configuration
    base_dir = Path(
        "/home/duyhxm/01-projects/graduation-thesis/skg-data-pipeline/data/07_experiments/ontology_extraction"
    )
    config_path = base_dir / "config.yaml"
    prompt_template_path = base_dir / "audit-prompt.txt"
    input_csv_path = base_dir / "input_data.csv"
    output_dir = base_dir / "output"
    prompts_dir = output_dir / "audit-prompts"
    ground_truths_dir = output_dir / "ground_truths-1"

    print("Configuration:")
    print(f"  Config: {config_path}")
    print(f"  Template: {prompt_template_path}")
    print(f"  Input CSV: {input_csv_path}")
    print(f"  Output: {output_dir}")
    print()

    # Validation
    if not config_path.exists():
        print(f"❌ Error: Config file not found: {config_path}")
        sys.exit(1)
    if not prompt_template_path.exists():
        print(f"❌ Error: Prompt template not found: {prompt_template_path}")
        sys.exit(1)
    if not input_csv_path.exists():
        print(f"❌ Error: Input CSV not found: {input_csv_path}")
        sys.exit(1)

    # Load configuration
    print("[1/4] Loading configuration...")
    config = load_config(config_path)
    field_mappings = config.get("field_mappings", {})
    print(f"  Field mappings: {field_mappings}")

    # Load base prompt
    print("\n[2/4] Loading base prompt template...")
    base_prompt = load_base_prompt(prompt_template_path)
    print(f"  Template length: {len(base_prompt)} characters")
    print(f"  First 200 chars: {base_prompt[:200]}...")

    # Ensure clean output directories (overwrite)
    print("\n[3/4] Preparing output directories (overwrite mode)...")
    ensure_clean_directory(prompts_dir)
    ensure_clean_directory(ground_truths_dir)

    # Process CSV and generate files
    print("\n[4/4] Processing input data and generating files...")
    processed_count = 0
    error_count = 0

    with open(input_csv_path, "r", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)

        for row_idx, row in enumerate(reader, 1):
            try:
                openreview_id = (
                    row.get("openreview_id")
                    or row.get("record_id")
                    or row.get("paper_id")
                )

                if not openreview_id:
                    print(f"  ⚠️  Row {row_idx}: No ID found, skipping")
                    error_count += 1
                    continue

                # Replace placeholders
                completed_prompt = replace_placeholders(
                    base_prompt, row, field_mappings
                )

                # Save prompt
                prompt_file = prompts_dir / f"{openreview_id}.txt"
                with open(prompt_file, "w", encoding="utf-8") as f:
                    f.write(completed_prompt)

                # Create empty ground truth JSON
                ground_truth_file = ground_truths_dir / f"{openreview_id}.json"
                with open(ground_truth_file, "w", encoding="utf-8") as f:
                    json.dump(
                        {"openreview_id": openreview_id, "entities": []}, f, indent=2
                    )

                processed_count += 1

                if processed_count % 10 == 0 or processed_count == 1:
                    print(f"  ✓ Processed {processed_count} records...")

            except Exception as e:
                print(f"  ❌ Row {row_idx} error: {e}")
                error_count += 1
                continue

    # Summary
    print(f"\n{'='*60}")
    print("Processing complete!")
    print(f"  Processed: {processed_count} records")
    print(f"  Errors: {error_count} records")
    print("\nOutput locations:")
    print(f"  Prompts: {prompts_dir}")
    print(f"  Ground truths: {ground_truths_dir}")
    print("\nFiles created:")
    print(f"  Prompt files: {len(list(prompts_dir.glob('*.txt')))}")
    print(f"  Ground truth files: {len(list(ground_truths_dir.glob('*.json')))}")

    # Show sample
    if processed_count > 0:
        print("\nSample output (first prompt file):")
        print(f"{'-'*60}")
        sample_prompt = list(prompts_dir.glob("*.txt"))[0]
        with open(sample_prompt, "r", encoding="utf-8") as f:
            content = f.read()
            print(content[:500])
            if len(content) > 500:
                print(f"\n[... {len(content) - 500} more characters ...]")
        print(f"{'-'*60}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Fatal error: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        sys.exit(1)
        sys.exit(1)
