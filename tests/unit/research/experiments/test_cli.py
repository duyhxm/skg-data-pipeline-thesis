from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from skg_pipeline.research.experiments.cli import COMMAND_ARTIFACT_COMPATIBILITY, build_parser, main, run


def test_run_parser_requires_expected_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--task",
            "affiliation-extraction",
            "--model",
            "qwen3.6-27b",
            "--dataset",
            "data/experiments/affiliation-extraction",
            "--concurrency",
            "3",
            "--limit",
            "12",
        ]
    )

    assert args.command == "run"
    assert args.task == "affiliation-extraction"
    assert args.model == "qwen3.6-27b"
    assert args.dataset == Path("data/experiments/affiliation-extraction")
    assert args.concurrency == 3
    assert args.limit == 12


def test_evaluate_parser_requires_expected_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "evaluate",
            "--task",
            "affiliation-extraction",
            "--predictions",
            "data/experiments/affiliation-extraction/output/predictions",
            "--ground-truths",
            "data/experiments/affiliation-extraction/output/ground-truths",
        ]
    )

    assert args.command == "evaluate"
    assert args.task == "affiliation-extraction"
    assert args.predictions == Path(
        "data/experiments/affiliation-extraction/output/predictions"
    )
    assert args.ground_truths == Path(
        "data/experiments/affiliation-extraction/output/ground-truths"
    )


def test_report_parser_requires_expected_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "report",
            "--task",
            "affiliation-extraction",
            "--evaluation",
            "data/experiments/affiliation-extraction/output/reports/metrics.json",
            "--output",
            "docs/reports/affiliation-extraction.md",
        ]
    )

    assert args.command == "report"
    assert args.task == "affiliation-extraction"
    assert args.evaluation == Path(
        "data/experiments/affiliation-extraction/output/reports/metrics.json"
    )
    assert args.output == Path("docs/reports/affiliation-extraction.md")


def test_tune_parser_requires_expected_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "tune",
            "--task",
            "ontology-extraction",
            "--model",
            "qwen3.6-27b",
            "--dataset",
            "data/experiments/ontology-extraction/dataset",
            "--trials",
            "3",
            "--limit",
            "5",
            "--sampler-seed",
            "9",
            "--search-space",
            "configs/ontology-search-space.json",
            "--study-name",
            "unit-study",
            "--resume",
        ]
    )

    assert args.command == "tune"
    assert args.task == "ontology-extraction"
    assert args.model == "qwen3.6-27b"
    assert args.dataset == Path("data/experiments/ontology-extraction/dataset")
    assert args.trials == 3
    assert args.limit == 5
    assert args.sampler_seed == 9
    assert args.search_space == Path("configs/ontology-search-space.json")
    assert args.study_name == "unit-study"
    assert args.resume is True


@pytest.mark.parametrize(
    ("argv", "expected_command", "partial_argv"),
    [
        (
            [
                "run",
                "--task",
                "affiliation-extraction",
                "--model",
                "qwen3.6-27b",
                "--dataset",
                "data/experiments/affiliation-extraction",
            ],
            "run",
            [
                "run",
                "--task",
                "affiliation-extraction",
                "--dataset",
                "data/experiments/affiliation-extraction",
            ],
        ),
        (
            [
                "evaluate",
                "--task",
                "affiliation-extraction",
                "--predictions",
                "data/experiments/affiliation-extraction/output/predictions",
                "--ground-truths",
                "data/experiments/affiliation-extraction/output/ground-truths",
            ],
            "evaluate",
            [
                "evaluate",
                "--task",
                "affiliation-extraction",
                "--ground-truths",
                "data/experiments/affiliation-extraction/output/ground-truths",
            ],
        ),
        (
            [
                "report",
                "--task",
                "affiliation-extraction",
                "--evaluation",
                "data/experiments/affiliation-extraction/output/reports/metrics.json",
                "--output",
                "docs/reports/affiliation-extraction.md",
            ],
            "report",
            [
                "report",
                "--task",
                "affiliation-extraction",
                "--output",
                "docs/reports/affiliation-extraction.md",
            ],
        ),
        (
            [
                "tune",
                "--task",
                "ontology-extraction",
                "--model",
                "qwen3.6-27b",
                "--dataset",
                "data/experiments/ontology-extraction/dataset",
                "--trials",
                "3",
            ],
            "tune",
            [
                "tune",
                "--task",
                "ontology-extraction",
                "--model",
                "qwen3.6-27b",
                "--dataset",
                "data/experiments/ontology-extraction/dataset",
            ],
        ),
    ],
)
def test_parser_enforces_required_flags(
    argv: list[str], expected_command: str, partial_argv: list[str]
) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([expected_command])
    with pytest.raises(SystemExit):
        parser.parse_args(partial_argv)


@pytest.mark.parametrize(
    "argv",
    [
        [
            "run",
            "--task",
            "affiliation-extraction",
            "--model",
            "qwen3.6-27b",
            "--dataset",
            "data/experiments/affiliation-extraction",
            "--execution-mode",
            "continue",
        ],
        [
            "evaluate",
            "--task",
            "affiliation-extraction",
            "--predictions",
            "data/experiments/affiliation-extraction/output/predictions",
            "--ground-truths",
            "data/experiments/affiliation-extraction/output/ground-truths",
            "--execution-mode",
            "reprocess",
        ],
        [
            "report",
            "--task",
            "affiliation-extraction",
            "--evaluation",
            "data/experiments/affiliation-extraction/output/reports/metrics.json",
            "--output",
            "docs/reports/affiliation-extraction.md",
            "--execution-mode",
            "run",
        ],
        [
            "tune",
            "--task",
            "ontology-extraction",
            "--model",
            "qwen3.6-27b",
            "--dataset",
            "data/experiments/ontology-extraction/dataset",
            "--trials",
            "3",
            "--execution-mode",
            "continue",
        ],
    ],
)
def test_parser_rejects_pipeline_execution_mode_flags(argv: list[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(argv)


def test_run_dispatches_to_framework_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--task",
            "affiliation-extraction",
            "--model",
            "qwen3.6-27b",
            "--dataset",
            "data/experiments/affiliation-extraction",
            "--concurrency",
            "2",
            "--limit",
            "1",
        ]
    )

    calls: list[tuple[str, dict[str, object]]] = []
    loaded_dataset = _Dataset(samples=("s1", "s2"))

    class _FakeDataset:
        @classmethod
        def load(cls, **kwargs):
            calls.append(("dataset.load", kwargs))
            return loaded_dataset

    class _FakeRunner:
        def run(self, **kwargs):
            calls.append(("runner.run", kwargs))
            return {"ok": True}

    class _FakeEvaluator:
        def evaluate(self, **kwargs):
            del kwargs
            raise AssertionError("evaluate should not be called")

        def report(self, **kwargs):
            del kwargs
            raise AssertionError("report should not be called")

    class _FakeTuner:
        def tune(self, **kwargs):
            del kwargs
            raise AssertionError("tune should not be called")

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.cli._load_experiment_contracts",
        lambda: (_FakeDataset, _FakeRunner, _FakeEvaluator, _FakeTuner),
    )

    assert run(args) == 0
    assert calls == [
        (
            "dataset.load",
            {
                "task": "affiliation-extraction",
                "dataset_path": Path("data/experiments/affiliation-extraction"),
            },
        ),
        (
            "runner.run",
            {
                "task": "affiliation-extraction",
                "model": "qwen3.6-27b",
                "dataset": _Dataset(samples=("s1",)),
                "concurrency": 2,
            },
        ),
    ]


def test_run_parser_rejects_non_positive_limit_and_concurrency() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "run",
                "--task",
                "affiliation-extraction",
                "--model",
                "qwen3.6-27b",
                "--dataset",
                "data/experiments/affiliation-extraction",
                "--concurrency",
                "0",
            ]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "run",
                "--task",
                "affiliation-extraction",
                "--model",
                "qwen3.6-27b",
                "--dataset",
                "data/experiments/affiliation-extraction",
                "--limit",
                "-1",
            ]
        )


def test_evaluate_dispatches_to_framework_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "evaluate",
            "--task",
            "affiliation-extraction",
            "--predictions",
            "data/experiments/affiliation-extraction/output/predictions",
            "--ground-truths",
            "data/experiments/affiliation-extraction/output/ground-truths",
        ]
    )

    calls: list[tuple[str, dict[str, object]]] = []

    class _FakeDataset:
        @classmethod
        def load(cls, **kwargs):
            del kwargs
            raise AssertionError("dataset.load should not be called")

    class _FakeRunner:
        def run(self, **kwargs):
            del kwargs
            raise AssertionError("runner.run should not be called")

    class _FakeEvaluator:
        def evaluate(self, **kwargs):
            calls.append(("evaluator.evaluate", kwargs))
            return {"metric": 1.0}

        def report(self, **kwargs):
            del kwargs
            raise AssertionError("report should not be called")

    class _FakeTuner:
        def tune(self, **kwargs):
            del kwargs
            raise AssertionError("tune should not be called")

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.cli._load_experiment_contracts",
        lambda: (_FakeDataset, _FakeRunner, _FakeEvaluator, _FakeTuner),
    )

    assert run(args) == 0
    assert calls == [
        (
            "evaluator.evaluate",
            {
                "task": "affiliation-extraction",
                "predictions_path": Path(
                    "data/experiments/affiliation-extraction/output/predictions"
                ),
                "ground_truths_path": Path(
                    "data/experiments/affiliation-extraction/output/ground-truths"
                ),
            },
        )
    ]


def test_report_dispatches_to_framework_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "report",
            "--task",
            "affiliation-extraction",
            "--evaluation",
            "data/experiments/affiliation-extraction/output/reports/metrics.json",
            "--output",
            "docs/reports/affiliation-extraction.md",
        ]
    )

    calls: list[tuple[str, dict[str, object]]] = []

    class _FakeDataset:
        @classmethod
        def load(cls, **kwargs):
            del kwargs
            raise AssertionError("dataset.load should not be called")

    class _FakeRunner:
        def run(self, **kwargs):
            del kwargs
            raise AssertionError("runner.run should not be called")

    class _FakeEvaluator:
        def evaluate(self, **kwargs):
            del kwargs
            raise AssertionError("evaluate should not be called")

        def report(self, **kwargs):
            calls.append(("evaluator.report", kwargs))
            return {"report_path": "docs/reports/affiliation-extraction.md"}

    class _FakeTuner:
        def tune(self, **kwargs):
            del kwargs
            raise AssertionError("tune should not be called")

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.cli._load_experiment_contracts",
        lambda: (_FakeDataset, _FakeRunner, _FakeEvaluator, _FakeTuner),
    )

    assert run(args) == 0
    assert calls == [
        (
            "evaluator.report",
            {
                "task": "affiliation-extraction",
                "evaluation_path": Path(
                    "data/experiments/affiliation-extraction/output/reports/metrics.json"
                ),
                "output_path": Path("docs/reports/affiliation-extraction.md"),
                "summary_path": None,
            },
        )
    ]


def test_tune_dispatches_to_framework_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "tune",
            "--task",
            "ontology-extraction",
            "--model",
            "qwen3.6-27b",
            "--dataset",
            "data/experiments/ontology-extraction/dataset",
            "--trials",
            "3",
            "--limit",
            "5",
            "--sampler-seed",
            "9",
            "--search-space",
            "configs/ontology-search-space.json",
            "--study-name",
            "unit-study",
            "--resume",
        ]
    )

    calls: list[tuple[str, dict[str, object]]] = []

    class _FakeDataset:
        @classmethod
        def load(cls, **kwargs):
            del kwargs
            raise AssertionError("dataset.load should not be called")

    class _FakeRunner:
        def run(self, **kwargs):
            del kwargs
            raise AssertionError("runner.run should not be called")

    class _FakeEvaluator:
        def evaluate(self, **kwargs):
            del kwargs
            raise AssertionError("evaluate should not be called")

        def report(self, **kwargs):
            del kwargs
            raise AssertionError("report should not be called")

    class _FakeTuner:
        def tune(self, **kwargs):
            calls.append(("tuner.tune", kwargs))
            return {"ok": True}

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.cli._load_experiment_contracts",
        lambda: (_FakeDataset, _FakeRunner, _FakeEvaluator, _FakeTuner),
    )

    assert run(args) == 0
    assert calls == [
        (
            "tuner.tune",
            {
                "task": "ontology-extraction",
                "model": "qwen3.6-27b",
                "dataset_path": Path("data/experiments/ontology-extraction/dataset"),
                "trials": 3,
                "limit": 5,
                "sampler_seed": 9,
                "search_space_path": Path("configs/ontology-search-space.json"),
                "study_name": "unit-study",
                "resume": True,
            },
        )
    ]


def test_command_artifact_compatibility_contract_is_stable() -> None:
    assert tuple(COMMAND_ARTIFACT_COMPATIBILITY.keys()) == ("run", "evaluate", "report", "tune")
    assert COMMAND_ARTIFACT_COMPATIBILITY["run"] == (
        "output/predictions/predictions-<run_id>.jsonl",
        "output/performance/sample-perf-<run_id>.jsonl",
        "output/performance/system-usage-<run_id>.jsonl",
        "output/performance/summary-<run_id>.json",
    )
    assert COMMAND_ARTIFACT_COMPATIBILITY["evaluate"] == ("output/evaluation/evaluation-<run_id>.json",)
    assert COMMAND_ARTIFACT_COMPATIBILITY["report"] == ("<user-provided-report-path>.md",)
    assert COMMAND_ARTIFACT_COMPATIBILITY["tune"] == (
        "output/tuning/leaderboard.json",
        "output/tuning/best-config.json",
        "output/tuning/summary.json",
        "output/tuning/trials/trial-<index>.json",
    )


@pytest.mark.parametrize(
    "argv",
    [
        [
            "run",
            "--task",
            "affiliation-extraction",
            "--model",
            "qwen3.6-27b",
            "--dataset",
            "data/experiments/affiliation-extraction",
        ],
        [
            "evaluate",
            "--task",
            "affiliation-extraction",
            "--predictions",
            "data/experiments/affiliation-extraction/output/predictions",
            "--ground-truths",
            "data/experiments/affiliation-extraction/output/ground-truths",
        ],
        [
            "report",
            "--task",
            "affiliation-extraction",
            "--evaluation",
            "data/experiments/affiliation-extraction/output/reports/metrics.json",
            "--output",
            "docs/reports/affiliation-extraction.md",
        ],
        [
            "tune",
            "--task",
            "ontology-extraction",
            "--model",
            "qwen3.6-27b",
            "--dataset",
            "data/experiments/ontology-extraction/dataset",
            "--trials",
            "3",
        ],
    ],
)
def test_cli_main_smoke_returns_zero_for_all_commands(
    argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeDataset:
        @classmethod
        def load(cls, **kwargs):
            del kwargs
            return {"samples": 1}

    class _FakeRunner:
        def run(self, **kwargs):
            del kwargs
            return {"ok": True}

    class _FakeEvaluator:
        def evaluate(self, **kwargs):
            del kwargs
            return {"metric": 1.0}

        def report(self, **kwargs):
            del kwargs
            return {"report_path": "docs/reports/affiliation-extraction.md"}

    class _FakeTuner:
        def tune(self, **kwargs):
            del kwargs
            return {"ok": True}

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.cli._load_experiment_contracts",
        lambda: (_FakeDataset, _FakeRunner, _FakeEvaluator, _FakeTuner),
    )

    assert main(argv) == 0


@dataclass(frozen=True)
class _Dataset:
    samples: tuple[str, ...]

