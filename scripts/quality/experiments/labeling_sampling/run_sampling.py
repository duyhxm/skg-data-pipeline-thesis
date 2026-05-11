"""
Purpose: CLI entrypoint for labeling sample selection workflow.
Lifecycle: PERMANENT

This script orchestrates the labeling sampling pipeline:
1. Load sampling profile from config YAML
2. Load records from configured source (JSONL, MongoDB)
3. Run core deterministic sampling logic
4. Emit artifacts (CSV, JSON, EDA outputs)
5. Report summary to stdout
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from research.labeling_sampling.artifacts import (
    build_config_fingerprint,
    write_packet_one_artifacts,
)
from research.labeling_sampling.contracts import build_sampling_profile
from research.labeling_sampling.eda import EDARequest, generate_eda_artifacts
from research.labeling_sampling.sampler import run_sampling
from research.labeling_sampling.source_adapters import build_source_adapter


def _load_profile_config(profile_path: Path) -> dict[str, Any]:
    """Load profile YAML from path."""
    import yaml

    with profile_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main(args: list[str] | None = None) -> int:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Run deterministic labeling sample selection",
    )
    parser.add_argument(
        "--config-root",
        type=Path,
        required=True,
        help="Root config directory (contains research/labeling_sampling/)",
    )
    parser.add_argument(
        "--profile",
        type=str,
        required=True,
        help="Profile name (without .yaml extension)",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Run identifier for output directory",
    )
    parser.add_argument(
        "--summary-json",
        action="store_true",
        help="Output summary as JSON to stdout",
    )

    parsed = parser.parse_args(args)
    config_root: Path = parsed.config_root
    profile_name: str = parsed.profile
    run_id: str = parsed.run_id
    emit_summary_json: bool = parsed.summary_json

    try:
        # Load profile config from research zone
        profile_path = (
            config_root / "research" / "labeling_sampling" / f"{profile_name}.yaml"
        )
        if not profile_path.exists():
            raise FileNotFoundError(f"Profile not found: {profile_path}")

        profile_payload = _load_profile_config(profile_path)
        profile = build_sampling_profile(profile_payload)

        # Load source records
        adapter = build_source_adapter(profile.source.adapter_id)
        records = list(adapter.load_records(profile.source))

        # Run core sampling logic
        result = run_sampling(records, profile.sampling)

        # Prepare output directory
        output_root = Path(profile_payload["run"]["output_root"])
        output_dir = output_root / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # Compute config fingerprint
        config_fingerprint = build_config_fingerprint(profile_payload)

        # Write core artifacts
        artifact_paths = write_packet_one_artifacts(
            output_dir=output_dir,
            run_id=run_id,
            profile=profile,
            result=result,
            config_fingerprint=config_fingerprint,
        )

        # Generate EDA artifacts
        eda_artifact_paths = generate_eda_artifacts(
            EDARequest(
                output_dir=output_dir,
                result=result,
                emit_visualizations=profile.sampling.eda_config.emit_visualizations,
            )
        )
        artifact_paths.update(eda_artifact_paths)

        # Emit summary if requested
        if emit_summary_json:
            summary = {
                "profile_id": profile.profile_id,
                "run_id": run_id,
                "output_dir": str(output_dir),
                "artifacts": {key: str(path) for key, path in artifact_paths.items()},
                "population_size": result.population_size,
                "sampled_count": len(result.sampled_records),
                "excluded_count": len(result.excluded_records),
                "computed_sample_size": result.sample_size.final_sample_size,
                "emit_visualizations": profile.sampling.eda_config.emit_visualizations,
            }
            print(json.dumps(summary, ensure_ascii=True, sort_keys=True))

        return 0

    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        if not emit_summary_json:
            import traceback

            traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
