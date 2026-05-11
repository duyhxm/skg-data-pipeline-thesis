"""
Purpose: Resolve and print PDF-to-Markdown experiment runtime settings.
Lifecycle: PERMANENT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[4]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve a PDF-to-Markdown experiment profile and linked model.",
    )
    parser.add_argument(
        "--profile",
        default="baseline",
        help="Experiment profile name under config/research/pdf_to_markdown/.",
    )
    parser.add_argument(
        "--config-root",
        default=None,
        help="Optional path to the repository config/ directory.",
    )
    return parser


def _serialize_payload(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True)


def main() -> None:
    _bootstrap_src_path()

    from skg_pipeline.config import (
        ExperimentRegistry,
        ModelRegistry,
        load_runtime_config,
    )

    args = _build_parser().parse_args()

    runtime_config = load_runtime_config(config_root=args.config_root)
    experiment_registry = ExperimentRegistry.from_runtime_config(runtime_config)
    model_registry = ModelRegistry.from_runtime_config(runtime_config)

    experiment_profile = experiment_registry.get_experiment(
        task_name="pdf_to_markdown",
        profile_name=args.profile,
    )
    model_profile = model_registry.resolve_model_for_task(
        task_name="pdf_to_markdown",
        model_id=experiment_profile.model_id,
    )

    resolved_payload = {
        "experiment": experiment_profile.model_dump(mode="json"),
        "model": model_profile.model_dump(mode="json"),
        "config_root": str(
            Path(args.config_root).resolve()
            if args.config_root is not None
            else Path("config").resolve()
        ),
    }

    print(_serialize_payload(resolved_payload))


if __name__ == "__main__":
    main()
