"""CLI entrypoint for benchmark workflows.

Command boundaries:
- ``run``: execute inference against a dataset and write run artifacts.
- ``evaluate``: score predictions against ground truths and write evaluation artifacts.
- ``report``: render markdown report from an evaluation artifact.
- ``tune``: execute parameter search and write tuning artifacts.

The benchmark CLI is intentionally independent from pipeline execution modes
(``run/continue/reprocess``) used by stage orchestrators.
"""

from __future__ import annotations

import os
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from collections.abc import Sequence
from dataclasses import is_dataclass, replace
from pathlib import Path
from typing import Any

from skg_pipeline.infrastructure.logging import get_logger

logger = get_logger(__name__)

COMMAND_ARTIFACT_COMPATIBILITY: dict[str, tuple[str, ...]] = {
    "run": (
        "output/predictions/predictions-<run_id>.jsonl",
        "output/performance/sample-perf-<run_id>.jsonl",
        "output/performance/system-usage-<run_id>.jsonl",
        "output/performance/summary-<run_id>.json",
    ),
    "evaluate": ("output/evaluation/evaluation-<run_id>.json",),
    "report": ("<user-provided-report-path>.md",),
    "tune": (
        "output/tuning/leaderboard.json",
        "output/tuning/best-config.json",
        "output/tuning/summary.json",
        "output/tuning/trials/trial-<index>.json",
    ),
}


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise ArgumentTypeError("value must be a positive integer")
    return parsed


def build_parser() -> ArgumentParser:
    """Build and return the experiment CLI parser."""
    parser = ArgumentParser(prog="skg_pipeline.research.experiments.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run an experiment workflow.")
    run_parser.add_argument("--task", required=True, help="Task namespace (kebab-case).")
    run_parser.add_argument("--model", required=True, help="Model identifier for experiment run.")
    run_parser.add_argument(
        "--benchmarks-root",
        type=Path,
        default=Path("data/experiments/benchmarks/"),
        help=(
            "Benchmark data root directory (default: data/experiments/benchmarks/). "
            "Overridden by --dataset if provided."
        ),
    )
    run_parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Dataset root directory path (overrides --benchmarks-root and SKG_BENCHMARKS_ROOT).",
    )
    run_parser.add_argument(
        "--concurrency",
        type=_positive_int,
        default=1,
        help="Optional concurrent worker count for this run.",
    )
    run_parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="Optional sample limit for quick smoke/debug runs.",
    )

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate predictions against ground truths.",
    )
    evaluate_parser.add_argument("--task", required=True, help="Task namespace (kebab-case).")
    evaluate_parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Predictions artifact path.",
    )
    evaluate_parser.add_argument(
        "--ground-truths",
        type=Path,
        required=True,
        help="Ground truths artifact path.",
    )

    report_parser = subparsers.add_parser(
        "report",
        help="Generate a markdown report from evaluation output.",
    )
    report_parser.add_argument("--task", required=True, help="Task namespace (kebab-case).")
    report_parser.add_argument(
        "--evaluation",
        type=Path,
        required=True,
        help="Evaluation artifact path.",
    )
    report_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output markdown report path.",
    )
    report_parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Optional summary JSON path for operational metrics.",
    )

    tune_parser = subparsers.add_parser("tune", help="Run experiment parameter tuning.")
    tune_parser.add_argument("--task", required=True, help="Task namespace (kebab-case).")
    tune_parser.add_argument("--model", required=True, help="Model identifier for tuning.")
    tune_parser.add_argument(
        "--benchmarks-root",
        type=Path,
        default=Path("data/experiments/benchmarks/"),
        help=(
            "Benchmark data root directory (default: data/experiments/benchmarks/). "
            "Overridden by --dataset if provided."
        ),
    )
    tune_parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Dataset root directory path (overrides --benchmarks-root and SKG_BENCHMARKS_ROOT).",
    )
    tune_parser.add_argument("--trials", type=int, required=True, help="Number of tuning trials.")
    tune_parser.add_argument("--limit", type=int, default=None, help="Optional sample limit per trial.")
    tune_parser.add_argument(
        "--sampler-seed",
        type=int,
        default=42,
        help="Deterministic seed for the trial sampler.",
    )
    tune_parser.add_argument(
        "--search-space",
        type=Path,
        default=None,
        help="Optional search-space override JSON path.",
    )
    tune_parser.add_argument("--study-name", default=None, help="Optional persisted study name.")
    tune_parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume existing study when --study-name is provided.",
    )

    return parser


def _load_experiment_contracts() -> tuple[type[Any], type[Any], type[Any], type[Any]]:
    """Load experiment framework contracts lazily.

    The concrete experiment framework is expected to provide:
    - ``ExperimentDataset.load(task: str, dataset_path: Path)``
    - ``ExperimentRunner.run(task: str, model: str, dataset: Any)``
    - ``ExperimentEvaluator.evaluate(...)`` and ``ExperimentEvaluator.report(...)``
    - ``ExperimentTuner.tune(...)``
    """
    from skg_pipeline.research.experiments.framework import (
        ExperimentDataset,
        ExperimentEvaluator,
        ExperimentRunner,
        ExperimentTuner,
    )

    return ExperimentDataset, ExperimentRunner, ExperimentEvaluator, ExperimentTuner


def _resolve_dataset_path(args: Namespace) -> Path:
    """Resolve dataset path using the benchmark data root convention.

    Resolution order:
    1. ``--dataset`` CLI argument (per-run override, highest priority)
    2. ``SKG_BENCHMARKS_ROOT`` environment variable (global default)
    3. ``--benchmarks-root`` CLI argument (falls back to
       ``data/experiments/benchmarks/``)

    When using the default path, a diagnostic log is emitted.
    """
    if args.dataset is not None:
        logger.info("Using explicit dataset path: %s", args.dataset)
        return args.dataset

    benchmarks_root_env = os.environ.get("SKG_BENCHMARKS_ROOT")
    if benchmarks_root_env:
        root = Path(benchmarks_root_env)
        logger.info("Using SKG_BENCHMARKS_ROOT env var: %s", root)
    else:
        root = args.benchmarks_root
        logger.info("Using default benchmark data root: %s", root)

    dataset_path = root / args.task
    logger.info("Resolved dataset path: %s", dataset_path)
    return dataset_path


def run(args: Namespace) -> int:
    """Execute a CLI command using framework contracts."""
    dataset_cls, runner_cls, evaluator_cls, tuner_cls = _load_experiment_contracts()

    if args.command == "run":
        dataset_path = _resolve_dataset_path(args)
        dataset = dataset_cls.load(task=args.task, dataset_path=dataset_path)
        if args.limit is not None:
            dataset = _limit_dataset_samples(dataset, args.limit)
        runner = runner_cls()
        runner.run(
            task=args.task,
            model=args.model,
            dataset=dataset,
            concurrency=args.concurrency,
        )
        return 0

    if args.command == "evaluate":
        evaluator = evaluator_cls()
        evaluator.evaluate(
            task=args.task,
            predictions_path=args.predictions,
            ground_truths_path=args.ground_truths,
        )
        return 0

    if args.command == "report":
        evaluator = evaluator_cls()
        evaluator.report(
            task=args.task,
            evaluation_path=args.evaluation,
            output_path=args.output,
            summary_path=args.summary,
        )
        return 0

    if args.command == "tune":
        dataset_path = _resolve_dataset_path(args)
        tuner = tuner_cls()
        tuner.tune(
            task=args.task,
            model=args.model,
            dataset_path=dataset_path,
            trials=args.trials,
            limit=args.limit,
            sampler_seed=args.sampler_seed,
            search_space_path=args.search_space,
            study_name=args.study_name,
            resume=args.resume,
        )
        return 0

    raise ValueError(f"Unsupported command: {args.command}")


def _limit_dataset_samples(dataset: Any, limit: int) -> Any:
    if not hasattr(dataset, "samples"):
        return dataset
    samples = getattr(dataset, "samples")
    if isinstance(samples, tuple):
        limited_samples: tuple[Any, ...] = samples[:limit]
    elif isinstance(samples, list):
        limited_samples = tuple(samples[:limit])
    else:
        return dataset
    if is_dataclass(dataset):
        return replace(dataset, samples=limited_samples)
    return dataset


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

