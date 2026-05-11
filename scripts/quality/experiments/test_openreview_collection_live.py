import os
import sys

from skg_pipeline.modules.stage1_primary.openreview_collection.worker import (
    process_venue,
)

# NOTE: Set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD environment variables before running this script
USERNAME = os.environ.get("OPENREVIEW_USERNAME")
PASSWORD = os.environ.get("OPENREVIEW_PASSWORD")

if not USERNAME or not PASSWORD:
    print("Please set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD")
    sys.exit(1)

venue_id = "NeurIPS.cc/2021/Conference"
api_version = "v1"
fetch_forum_notes = True

# Load mapping rules and context for NeurIPS 2021
import yaml

with open("config/field_mappings/neurips_2021.yaml", "r") as f:
    mapping_rules = yaml.safe_load(f)

venue_context = {
    "name": "Neural Information Processing Systems",
    "type": "conference",
    "year": 2021,
    "venue_label": "NeurIPS",
}

# Run process_venue
print(f"Starting test for venue: {venue_id}")
results_iterator = process_venue(
    venue_id=venue_id,
    api_version=api_version,
    fetch_forum_notes=fetch_forum_notes,
    mapping_rules=mapping_rules,
    venue_context=venue_context,
    job_id="test_job",
    run_id="test_run",
    api_username=USERNAME,
    api_password=PASSWORD,
    batch_size=5,
)

# Fetch just the first batch
try:
    batch = next(results_iterator)
    domain_data = batch["domain_data"]

    print(f"Success! Fetched {len(domain_data)} papers in the first batch.")
    if domain_data:
        paper = domain_data[0]

        # Save to file
        import json

        output_file = "test_openreview_output.json"
        with open(output_file, "w") as f:
            json.dump(paper.model_dump(mode="json"), f, indent=2)

        print(f"Saved first paper to {output_file}")
        print(f"Title: {paper.core.title}")
        print(f"Authors: {[a.name for a in paper.core.authors]}")
        print(f"Status: {paper.core.submission_status}")
    else:
        print("Batch loaded but contained 0 valid papers.")

except StopIteration:
    print("No papers found!")
except Exception as e:
    print(f"Error during runtime: {e}")
    print("No papers found!")
except Exception as e:
    print(f"Error during runtime: {e}")
