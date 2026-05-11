"""
Purpose: CLI scaffold for deterministic PDF benchmark dry-runs.
Lifecycle: PERMANENT
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from scripts.quality.experiments.pdf_benchmark.config_loader import (  # noqa: E402
    ConfigValidationError,
    load_raw_config,
    load_runtime_config,
)
from scripts.quality.experiments.pdf_benchmark.data_provisioner import (  # noqa: E402
    materialize_dataset,
    save_manifest,
)
from scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness import (  # noqa: E402
    run_olmocr_evaluation,
)
from scripts.quality.experiments.pdf_benchmark.types import (  # noqa: E402
    BenchmarkSummary,
)
from scripts.quality.experiments.pdf_benchmark.wrappers import get_wrapper  # noqa: E402

DEFAULT_CONFIG_PATH = Path("config/runtime/experiments/benchmark_config.yaml")
SUMMARY_REPORT_PATH = Path("docs/reports/pdfmd-benchmark-summary.json")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PDF benchmark runner scaffold (packet A, dry-run ready)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to benchmark runtime config YAML.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="local_debug",
        help="Profile name under profiles.<name>.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap for planned file count.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print plan and exit without model execution.",
    )
    parser.add_argument(
        "--prepare-data",
        action="store_true",
        help="Materialize benchmark dataset assets before execution.",
    )
    parser.add_argument(
        "--prepare-data-only",
        action="store_true",
        help="Materialize dataset assets and exit before model execution.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model name override. Defaults to profile models[0].",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run olmOCR benchmark evaluation adapter after sequential execution.",
    )
    return parser.parse_args(argv)


def _resolve_model_name(
    raw_config: dict[str, object],
    profile_name: str,
    model_override: str | None,
) -> str:
    if model_override is not None:
        chosen = model_override.strip()
        if not chosen:
            raise ValueError("--model cannot be empty when provided.")
        return chosen

    profiles = raw_config.get("profiles")
    if not isinstance(profiles, dict):
        raise ValueError("Configuration error: profiles must be a mapping.")

    profile_value = profiles.get(profile_name)
    if not isinstance(profile_value, dict):
        raise ValueError(f"Configuration error: missing profiles.{profile_name} block.")

    models = profile_value.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError(
            f"Configuration error: profiles.{profile_name}.models must be a non-empty list."
        )

    first_model = models[0]
    if not isinstance(first_model, str) or not first_model.strip():
        raise ValueError(
            f"Configuration error: profiles.{profile_name}.models[0] must be a non-empty string."
        )

    return first_model.strip()


def _resolve_model_options(
    raw_config: dict[str, object],
    profile_name: str,
    model_name: str,
) -> dict[str, object]:
    profiles = raw_config.get("profiles")
    if not isinstance(profiles, dict):
        return {}

    profile_value = profiles.get(profile_name)
    if not isinstance(profile_value, dict):
        return {}

    model_options = profile_value.get("model_options")
    if not isinstance(model_options, dict):
        return {}

    options = model_options.get(model_name)
    if isinstance(options, dict):
        return options
    return {}


def _run_sequential_benchmark(
    runtime_config,
    raw_config: dict[str, object],
    profile_name: str,
    limit_override: int | None,
    model_override: str | None,
) -> BenchmarkSummary:
    planned = runtime_config.selected_profile.max_files
    if limit_override is not None:
        planned = min(planned, limit_override)

    model_name = _resolve_model_name(raw_config, profile_name, model_override)
    model_options = _resolve_model_options(raw_config, profile_name, model_name)
    wrapper = get_wrapper(
        model_name,
        markdown_dir=runtime_config.dataset_markdown_dir,
        device=runtime_config.selected_profile.device,
        wrapper_options=model_options,
    )

    pdf_dir = runtime_config.dataset_pdf_dir
    if not pdf_dir.exists() or not pdf_dir.is_dir():
        raise RuntimeError(
            "No benchmark PDFs available. "
            f"Expected directory with *.pdf files at: {pdf_dir}. "
            "Run with --prepare-data first."
        )

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    selected_files = pdf_files[:planned]
    if not selected_files:
        raise RuntimeError(
            "No benchmark PDFs available for execution. "
            f"Place *.pdf files in {pdf_dir} or run with --prepare-data first."
        )

    failed = 0
    loop_started = perf_counter()
    for index, pdf_path in enumerate(selected_files, start=1):
        result = wrapper.process_pdf(pdf_path)
        if result.status != "ok":
            failed += 1

        # Build status line with optional memory metrics
        status_line = (
            f"[{index}/{len(selected_files)}] "
            f"status={result.status} "
            f"file={pdf_path.name} "
            f"elapsed={result.elapsed_seconds:.3f}s"
        )

        # Add memory metrics if available
        if result.peak_ram_mb is not None:
            status_line += f" ram={result.peak_ram_mb:.1f}MB"
        if result.peak_vram_mb is not None:
            status_line += f" vram={result.peak_vram_mb:.1f}MB"

        print(status_line)

    total_seconds = perf_counter() - loop_started
    return BenchmarkSummary(
        profile=runtime_config.selected_profile.name,
        model=wrapper.model_name,
        planned=planned,
        processed=len(selected_files),
        failed=failed,
        total_seconds=total_seconds,
    )


def _summary_payload(summary: BenchmarkSummary) -> dict[str, object]:
    return {
        "profile": summary.profile,
        "model": summary.model,
        "planned": summary.planned,
        "processed": summary.processed,
        "failed": summary.failed,
        "total_seconds": round(summary.total_seconds, 6),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _write_summary_report(payload: dict[str, object]) -> Path:
    SUMMARY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_REPORT_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return SUMMARY_REPORT_PATH


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.limit is not None and args.limit <= 0:
        print(
            "Error: --limit must be a positive integer when provided.", file=sys.stderr
        )
        return 2

    try:
        runtime_config = load_runtime_config(args.config, args.profile)
        raw_config = load_raw_config(args.config)
    except (ConfigValidationError, OSError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    if not isinstance(raw_config, dict):
        print(
            "Configuration error: raw config root must be a mapping.", file=sys.stderr
        )
        return 1

    print("Execution plan:")
    print(f"  config={runtime_config.config_path}")
    print(f"  profile={runtime_config.selected_profile.name}")
    print(f"  device={runtime_config.selected_profile.device}")
    print(f"  execution.strategy={runtime_config.execution_strategy}")
    print(f"  max_files={runtime_config.selected_profile.max_files}")

    if args.prepare_data or args.prepare_data_only:
        try:
            manifest = materialize_dataset(
                dataset_name=runtime_config.dataset_name,
                requested_splits=runtime_config.dataset_splits,
                total_quota=args.limit or runtime_config.selected_profile.max_files,
                cache_dir=runtime_config.dataset_cache_dir,
                pdf_output_dir=runtime_config.dataset_pdf_dir,
                jsonl_output_dir=runtime_config.dataset_bench_data_dir,
            )
            provisioning_summary = {
                "selected_count": manifest.selected_count,
                "manifest_path": str(
                    runtime_config.dataset_bench_data_dir / "manifest.json"
                ),
                "output_dirs": {
                    "cache_dir": str(runtime_config.dataset_cache_dir),
                    "pdf_dir": str(runtime_config.dataset_pdf_dir),
                    "markdown_dir": str(runtime_config.dataset_markdown_dir),
                    "manifest_dir": str(runtime_config.dataset_bench_data_dir),
                },
            }
            save_manifest(manifest, Path(provisioning_summary["manifest_path"]))
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Data provisioning error: {exc}", file=sys.stderr)
            return 1

        print("Data provisioning summary:")
        print(f"  selected_count={provisioning_summary['selected_count']}")
        print(f"  manifest_path={provisioning_summary['manifest_path']}")
        output_dirs = provisioning_summary["output_dirs"]
        print(
            "  output_dirs="
            f"cache={output_dirs['cache_dir']}, "
            f"pdf={output_dirs['pdf_dir']}, "
            f"markdown={output_dirs['markdown_dir']}, "
            f"manifest={output_dirs['manifest_dir']}"
        )

    if args.dry_run:
        print("Dry-run enabled: skipping model execution.")
        return 0

    if args.prepare_data_only:
        print("Prepare-data-only enabled: skipping model execution.")
        return 0

    try:
        summary = _run_sequential_benchmark(
            runtime_config=runtime_config,
            raw_config=raw_config,
            profile_name=args.profile,
            limit_override=args.limit,
            model_override=args.model,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"Benchmark execution error: {exc}", file=sys.stderr)
        return 1

    print("Benchmark summary:")
    print(f"  processed={summary.processed}")
    print(f"  failed={summary.failed}")
    print(f"  total_seconds={summary.total_seconds:.3f}")

    summary_payload = _summary_payload(summary)

    if args.evaluate:
        try:
            evaluation_result = run_olmocr_evaluation(
                markdown_dir=runtime_config.dataset_markdown_dir,
                pdf_dir=runtime_config.dataset_pdf_dir,
                profile=summary.profile,
                model=summary.model,
                output_dir=runtime_config.dataset_markdown_dir / "evaluation",
            )
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            evaluation_result = {
                "status": "error",
                "message": f"Unexpected evaluation adapter failure: {exc}",
            }
        summary_payload["evaluation"] = evaluation_result

    summary_report_path = _write_summary_report(summary_payload)

    print("Benchmark summary payload:")
    print(json.dumps(summary_payload, indent=2, sort_keys=True))
    print(f"Summary report written: {summary_report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
