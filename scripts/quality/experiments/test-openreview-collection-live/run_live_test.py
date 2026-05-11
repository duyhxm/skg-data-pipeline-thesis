import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from skg_pipeline.modules.stage1_primary.openreview_collection.worker import (
    process_venue,
)


def main():
    load_dotenv()
    username = os.environ.get("OPENREVIEW_USERNAME")
    password = os.environ.get("OPENREVIEW_PASSWORD")

    if not username or not password:
        print(
            "Error: Please set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD in your environment"
        )
        sys.exit(1)

    venue_id = "NeurIPS.cc/2021/Conference"
    api_version = "v1"
    fetch_forum_notes = True

    # Mapping rules for NeurIPS 2021 (simulated minimum subset for the test)
    import yaml

    try:
        with open("config/field_mappings/neurips_2021.yaml", "r") as f:
            mapping_rules = yaml.safe_load(f)
    except FileNotFoundError:
        print("Mapping file not found, using an empty config")
        mapping_rules = {}

    venue_context = {
        "name": "Neural Information Processing Systems",
        "type": "conference",
        "year": 2021,
        "venue_label": "NeurIPS",
    }

    print(f"Starting test collection for venue: {venue_id} ...")
    results_iterator = process_venue(
        venue_id=venue_id,
        api_version=api_version,
        fetch_forum_notes=fetch_forum_notes,
        mapping_rules=mapping_rules,
        venue_context=venue_context,
        job_id="test_job_123",
        run_id="test_run_123",
        api_username=username,
        api_password=password,
        batch_size=5,
    )

    try:
        # Lấy mẻ đầu tiên
        batch = next(results_iterator)
        domain_data = batch["domain_data"]
        raw_responses = batch["raw_responses"]

        print(
            f"Success! Fetched {len(domain_data)} valid papers out of "
            f"{len(raw_responses)} raw records in the first batch."
        )

        # Save to output directory (same directory as this script)
        script_dir = Path(__file__).parent

        # Save domain data (parsed PaperDocuments)
        domain_output_file = script_dir / "domain_data.json"
        with open(domain_output_file, "w", encoding="utf-8") as f:
            json.dump(
                [doc.model_dump(mode="json") for doc in domain_data],
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(
            f"\n✓ Saved {len(domain_data)} parsed PaperDocuments to {domain_output_file.name}"
        )

        # Save raw responses
        raw_output_file = script_dir / "raw_responses.json"
        with open(raw_output_file, "w", encoding="utf-8") as f:
            json.dump(
                [doc.model_dump(mode="json") for doc in raw_responses],
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(
            f"✓ Saved {len(raw_responses)} RawResponseDocuments to {raw_output_file.name}"
        )

        # Print summary of first parsed document
        if domain_data:
            first_paper = domain_data[0]
            print("\n=== First Parsed Document Summary ===")
            print(f"Title: {first_paper.core.title[:80]}...")
            print(f"Authors: {len(first_paper.core.authors)} authors")
            print(f"Keywords: {len(first_paper.core.keywords)} keywords")
            print(f"PDF URL: {first_paper.source.openreview.pdf_url}")
            print(f"Status: {first_paper.core.submission_status}")
            print(f"Paper ID: {first_paper.source_id}")

    except StopIteration:
        print("Execution finished, but no papers were yielded.")
    except Exception:
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
