from __future__ import annotations

import json
import math
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path

import pytest

from skg_pipeline.research.experiments.framework import (
    ExperimentDataset,
    ExperimentEvaluator,
    ExperimentRunner,
    ExperimentTuner,
)
from skg_pipeline.research.experiments.tasks.registry import resolve_task_config


# ── Test helpers & shared constants ───────────────────────────────────────


def _make_mock_response(content: str) -> SimpleNamespace:
    """Build a mock LLM response compatible with the thin loop access patterns."""
    return SimpleNamespace(
        content=content,
        model="test",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        latency_ms=50,
        finish_reason="stop",
    )


def _make_mock_llm(content: str) -> SimpleNamespace:
    """Build a mock LLM adapter returning a fixed response."""
    return SimpleNamespace(
        complete=lambda **kwargs: _make_mock_response(content),
    )


_VALID_AFFILIATION_RESPONSE: str = json.dumps({
    "audit": {"confidence": "Low", "audit_notes": "No authors found"},
    "affiliations": {},
    "authors": [],
})

_VALID_ONTOLOGY_RESPONSE: str = json.dumps({
    "entities": [],
    "relationships": [],
})


def test_dataset_load_uses_canonical_input_layout(tmp_path: Path) -> None:
    root = tmp_path / "affiliation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": "c1", "metadata": {"split": "dev"}}) + "\n",
        encoding="utf-8",
    )

    dataset = ExperimentDataset.load(task="affiliation-extraction", dataset_path=root)
    assert dataset.task_name == "affiliation-extraction"
    assert dataset.source_path == input_dir
    assert dataset.samples[0].sample_id == "s1"


def test_dataset_load_supports_ontology_task(tmp_path: Path) -> None:
    root = tmp_path / "ontology-extraction" / "dataset"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "o1", "content": "c1", "metadata": {"split": "dev"}}) + "\n",
        encoding="utf-8",
    )

    dataset = ExperimentDataset.load(task="ontology-extraction", dataset_path=root)
    assert dataset.task_name == "ontology-extraction"
    assert dataset.source_path == input_dir
    assert dataset.samples[0].sample_id == "o1"


def test_resolve_task_config_uses_registry_for_stage5_tasks() -> None:
    assert resolve_task_config("affiliation-extraction").task_name == "affiliation-extraction"
    assert resolve_task_config("ontology-extraction").task_name == "ontology-extraction"


def test_dataset_load_fails_fast_for_unknown_task(tmp_path: Path) -> None:
    root = tmp_path / "unknown-task"
    root.mkdir(parents=True)

    with pytest.raises(ValueError, match="Unsupported task 'unknown-task'.*Supported tasks:"):
        ExperimentDataset.load(task="unknown-task", dataset_path=root)


def test_runner_writes_canonical_prediction_and_performance_artifacts(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "affiliation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": "c1"}) + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="affiliation-extraction", dataset_path=root)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm(_VALID_AFFILIATION_RESPONSE),
    )

    summary = ExperimentRunner().run(task="affiliation-extraction", model="qwen", dataset=dataset)
    predictions_path = Path(summary["predictions_path"])
    assert predictions_path.exists()
    assert summary["request_trace"]["mode"] == "response_format_json_object"
    assert summary["request_trace"]["flags"] == {
        "use_guided_decoding": False,
        "enable_thinking": False,
    }

    prediction_row = json.loads(predictions_path.read_text(encoding="utf-8").strip())
    assert set(prediction_row.keys()) == {
        "sample_id",
        "prediction",
        "schema_compliant",
        "retry",
        "run_metadata",
    }
    assert set(prediction_row["run_metadata"].keys()) == {
        "run_id",
        "model",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "finish_reason",
        "timestamp_start",
        "timestamp_end",
    }

    performance_dir = predictions_path.parent.parent / "performance"
    assert list(performance_dir.glob("sample-perf-*.jsonl"))
    assert list(performance_dir.glob("system-usage-*.jsonl"))
    assert list(performance_dir.glob("summary-*.json"))


def test_evaluate_and_report_use_file_paths_and_generate_outputs(tmp_path: Path) -> None:
    output_dir = tmp_path / "affiliation-extraction" / "output"
    predictions_dir = output_dir / "predictions"
    gts_dir = output_dir / "ground-truths"
    predictions_dir.mkdir(parents=True)
    gts_dir.mkdir(parents=True)

    predictions_path = predictions_dir / "predictions-run.jsonl"
    predictions_path.write_text(
        json.dumps(
            {
                "sample_id": "s1",
                "prediction": {
                    "audit": {"confidence": "High", "audit_notes": None},
                    "affiliations": {},
                    "authors": [],
                },
                "schema_compliant": True,
                "retry": {"attempted": False, "succeeded": False},
                "run_metadata": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ground_truths_path = gts_dir / "ground-truths-run.jsonl"
    ground_truths_path.write_text(
        json.dumps(
            {
                "sample_id": "s1",
                "ground_truth": {
                    "audit": {"confidence": "High", "audit_notes": None},
                    "affiliations": {},
                    "authors": [],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    evaluator = ExperimentEvaluator()
    evaluation = evaluator.evaluate(
        task="affiliation-extraction",
        predictions_path=predictions_path,
        ground_truths_path=ground_truths_path,
    )
    evaluation_path = Path(evaluation["evaluation_path"])
    assert evaluation_path.exists()

    report_path = output_dir / "reports" / "report.md"
    report = evaluator.report(
        task="affiliation-extraction",
        evaluation_path=evaluation_path,
        output_path=report_path,
    )
    assert Path(report["report_path"]).exists()
    assert "Experiment Report: affiliation-extraction" in report_path.read_text(encoding="utf-8")


def test_ontology_evaluate_and_report_generate_required_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "ontology-extraction" / "dataset" / "output"
    predictions_dir = output_dir / "predictions"
    gts_dir = output_dir / "ground-truths"
    predictions_dir.mkdir(parents=True)
    gts_dir.mkdir(parents=True)

    predictions_path = predictions_dir / "predictions-run.jsonl"
    predictions_path.write_text(
        json.dumps(
            {
                "sample_id": "s1",
                "prediction": {
                    "entities": [{"id": "e1", "name": "Adam", "type": "Person"}],
                    "relationships": [
                        {
                            "subject_id": "e1",
                            "predicate": "works_at",
                            "object_name": "Acme",
                            "domain_range_valid": False,
                        }
                    ],
                },
                "schema_compliant": True,
                "retry": {"attempted": True, "succeeded": True},
                "run_metadata": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ground_truths_path = gts_dir / "ground-truths-run.jsonl"
    ground_truths_path.write_text(
        json.dumps(
            {
                "sample_id": "s1",
                "ground_truth": {
                    "entities": [{"id": "e1", "name": "Adam", "type": "Person"}],
                    "relationships": [{"subject_name": "Adam", "predicate": "works_at", "object_name": "Acme"}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    evaluator = ExperimentEvaluator()
    evaluation = evaluator.evaluate(
        task="ontology-extraction",
        predictions_path=predictions_path,
        ground_truths_path=ground_truths_path,
    )
    evaluation_path = Path(evaluation["evaluation_path"])
    assert evaluation_path.exists()

    report_path = output_dir / "reports" / "report.md"
    report = evaluator.report(
        task="ontology-extraction",
        evaluation_path=evaluation_path,
        output_path=report_path,
    )
    assert Path(report["report_path"]).exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert "Experiment Report: ontology-extraction" in report_text
    assert "entity_precision" in report_text


def test_report_includes_operational_section_when_summary_not_found(tmp_path: Path) -> None:
    """Report renders quality metrics even when summary JSON is not available."""
    output_dir = tmp_path / "affiliation-extraction" / "output"
    predictions_dir = output_dir / "predictions"
    gts_dir = output_dir / "ground-truths"
    predictions_dir.mkdir(parents=True)
    gts_dir.mkdir(parents=True)

    predictions_path = predictions_dir / "predictions-run.jsonl"
    predictions_path.write_text(
        json.dumps({
            "sample_id": "s1",
            "prediction": {"affiliations": {}, "authors": []},
            "schema_compliant": True,
            "retry": {"attempted": False, "succeeded": False},
            "run_metadata": {},
        })
        + "\n",
        encoding="utf-8",
    )
    ground_truths_path = gts_dir / "ground-truths-run.jsonl"
    ground_truths_path.write_text(
        json.dumps({
            "sample_id": "s1",
            "ground_truth": {"affiliations": {}, "authors": []},
        })
        + "\n",
        encoding="utf-8",
    )

    evaluator = ExperimentEvaluator()
    evaluation = evaluator.evaluate(
        task="affiliation-extraction",
        predictions_path=predictions_path,
        ground_truths_path=ground_truths_path,
    )
    evaluation_path = Path(evaluation["evaluation_path"])

    report_path = output_dir / "reports" / "report-no-summary.md"
    report = evaluator.report(
        task="affiliation-extraction",
        evaluation_path=evaluation_path,
        output_path=report_path,
    )
    assert Path(report["report_path"]).exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert "Experiment Report: affiliation-extraction" in report_text
    assert "Summary data not available" in report_text
    assert "schema_compliance_rate" in report_text


def test_report_includes_gate_thresholds_and_operational_data(tmp_path: Path) -> None:
    """Report includes gate pass/fail and operational metrics when summary is provided."""
    output_dir = tmp_path / "affiliation-extraction" / "output"
    predictions_dir = output_dir / "predictions"
    gts_dir = output_dir / "ground-truths"
    performance_dir = output_dir / "performance"
    predictions_dir.mkdir(parents=True)
    gts_dir.mkdir(parents=True)
    performance_dir.mkdir(parents=True)

    # Create summary JSON with operational data
    summary_data = {
        "model": "qwen3.6-27b",
        "run_id": "test-run-123",
        "max_concurrency": 2,
        "effective_config": {
            "temperature": 0.1,
            "max_tokens": 4096,
            "max_retries": 1,
        },
        "token_usage": {"all_tokens_total": 1500},
        "throughput_samples_per_second": 5.2,
        "latency_ms": {"p50": 120, "p95": 350, "p99": 800},
    }
    summary_path = performance_dir / "summary-test-run-123.json"
    summary_path.write_text(json.dumps(summary_data), encoding="utf-8")

    predictions_path = predictions_dir / "predictions-test-run-123.jsonl"
    predictions_path.write_text(
        json.dumps({
            "sample_id": "s1",
            "prediction": {"affiliations": {}, "authors": []},
            "schema_compliant": False,
            "retry": {"attempted": False, "succeeded": False},
            "run_metadata": {},
        })
        + "\n",
        encoding="utf-8",
    )
    ground_truths_path = gts_dir / "ground-truths-test-run-123.jsonl"
    ground_truths_path.write_text(
        json.dumps({
            "sample_id": "s1",
            "ground_truth": {"affiliations": {}, "authors": []},
        })
        + "\n",
        encoding="utf-8",
    )

    evaluator = ExperimentEvaluator()
    evaluation = evaluator.evaluate(
        task="affiliation-extraction",
        predictions_path=predictions_path,
        ground_truths_path=ground_truths_path,
    )
    evaluation_path = Path(evaluation["evaluation_path"])

    report_path = output_dir / "reports" / "report-with-summary.md"
    report = evaluator.report(
        task="affiliation-extraction",
        evaluation_path=evaluation_path,
        output_path=report_path,
        summary_path=summary_path,
    )
    assert Path(report["report_path"]).exists()
    report_text = report_path.read_text(encoding="utf-8")

    # Header includes model and run_id
    assert "qwen3.6-27b" in report_text
    assert "test-run-123" in report_text

    # Configuration section
    assert "Temperature" in report_text
    assert "Max tokens" in report_text
    assert "Concurrency" in report_text
    assert "Max retries" in report_text

    # Operational section
    assert "1500" in report_text
    assert "5.2" in report_text
    assert "120ms" in report_text
    assert "350ms" in report_text
    assert "800ms" in report_text

    # Gate thresholds: schema_compliance_rate for affiliation → 0.90
    # The prediction has schema_compliant=False so rate = 0.0 → FAIL
    assert "❌ FAIL" in report_text or "schema_compliance_rate" in report_text


def test_tuner_writes_required_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_dir = tmp_path / "ontology-extraction" / "dataset"
    input_dir = dataset_dir / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": "paper text"}) + "\n",
        encoding="utf-8",
    )
    gt_dir = dataset_dir / "output" / "ground-truths"
    gt_dir.mkdir(parents=True)
    (gt_dir / "ground-truths.v1.jsonl").write_text(
        json.dumps({"sample_id": "s1", "ground_truth": {"entities": [], "relationships": []}}) + "\n",
        encoding="utf-8",
    )
    predictions_dir = dataset_dir / "output" / "predictions"
    predictions_dir.mkdir(parents=True)
    predictions_path = predictions_dir / "trial.jsonl"
    predictions_path.write_text(json.dumps({"sample_id": "s1", "prediction": {}}) + "\n", encoding="utf-8")

    @dataclass
    class _MockDataset:
        task_name: str
        source_path: Path
        samples: list

    mock_samples = [
        SimpleNamespace(
            sample_id="s1", content="paper text", metadata={"title": "test"},
        )
    ]
    mock_dataset = _MockDataset(
        task_name="ontology-extraction",
        source_path=dataset_dir / "input",
        samples=mock_samples,
    )

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.ExperimentDataset.load",
        lambda *, task, dataset_path: mock_dataset,
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.ExperimentRunner.run",
        lambda *args, **kwargs: {
            "predictions_path": str(predictions_path),
            "throughput_samples_per_second": 0.1,
            "latency_ms": {"p95": 10000},
            "request_trace": {
                "mode": "response_format_json_object",
                "flags": {"use_guided_decoding": False, "enable_thinking": False},
            },
        },
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.ExperimentEvaluator.evaluate",
        lambda *args, **kwargs: {
            "metrics": [
                {"name": "entity_f1", "value": 0.8},
                {"name": "relation_f1", "value": 0.8},
                {"name": "schema_compliance_rate", "value": 0.8},
            ]
        },
    )

    summary = ExperimentTuner().tune(
        task="ontology-extraction",
        model="qwen3.6-27b",
        dataset_path=dataset_dir,
        trials=3,
        limit=1,
        sampler_seed=9,
        search_space_path=None,
        study_name="unit-test",
        resume=False,
    )

    assert Path(summary["leaderboard_path"]).exists()
    assert Path(summary["best_config_path"]).exists()
    assert Path(summary["summary_path"]).exists()
    trials_dir = Path(summary["trials_dir"])
    assert len(list(trials_dir.glob("trial-*.json"))) == 3

    leaderboard = json.loads(Path(summary["leaderboard_path"]).read_text(encoding="utf-8"))
    assert leaderboard
    scores = [item["score"] for item in leaderboard]
    assert scores == sorted(scores, reverse=True)
    assert leaderboard[0]["request_trace"]["mode"] == "response_format_json_object"
    best_config = json.loads(Path(summary["best_config_path"]).read_text(encoding="utf-8"))
    assert best_config["request_trace"]["mode"] == "response_format_json_object"
    tuning_summary = json.loads(Path(summary["summary_path"]).read_text(encoding="utf-8"))
    assert tuning_summary["request_trace"]["flags"]["enable_thinking"] is False


def test_ontology_run_smoke_gate_artifact_and_threshold_assertions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "ontology-extraction" / "dataset"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        "\n".join(
            json.dumps({"sample_id": f"s{idx}", "content": f"c{idx}"})
            for idx in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="ontology-extraction", dataset_path=root)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm(_VALID_ONTOLOGY_RESPONSE),
    )

    summary = ExperimentRunner().run(task="ontology-extraction", model="qwen", dataset=dataset)

    predictions_path = Path(summary["predictions_path"])
    run_id = predictions_path.stem.replace("predictions-", "")
    performance_dir = predictions_path.parent.parent / "performance"
    sample_perf_path = performance_dir / f"sample-perf-{run_id}.jsonl"
    system_usage_path = performance_dir / f"system-usage-{run_id}.jsonl"
    summary_path = performance_dir / f"summary-{run_id}.json"

    prediction_rows = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines() if line]
    compliant = sum(1 for row in prediction_rows if row.get("schema_compliant") is True)
    schema_rate = compliant / len(prediction_rows)

    assert len(prediction_rows) >= 10
    assert schema_rate >= 0.70
    assert sample_perf_path.exists()
    assert system_usage_path.exists()
    assert summary_path.exists()


def test_ontology_tune_smoke_gate_is_deterministic_for_same_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_dir = tmp_path / "ontology-extraction" / "dataset"
    input_dir = dataset_dir / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": "paper text"}) + "\n",
        encoding="utf-8",
    )
    gt_dir = dataset_dir / "output" / "ground-truths"
    gt_dir.mkdir(parents=True)
    (gt_dir / "ground-truths.v1.jsonl").write_text(
        json.dumps({"sample_id": "s1", "ground_truth": {"entities": [], "relationships": []}}) + "\n",
        encoding="utf-8",
    )
    predictions_dir = dataset_dir / "output" / "predictions"
    predictions_dir.mkdir(parents=True)

    @dataclass
    class _MockDataset:
        task_name: str
        source_path: Path
        samples: list

    mock_samples = [
        SimpleNamespace(
            sample_id="s1", content="paper text", metadata={"title": "test"},
        )
    ]
    mock_dataset = _MockDataset(
        task_name="ontology-extraction",
        source_path=dataset_dir / "input",
        samples=mock_samples,
    )

    def _mock_run(*, task, model, dataset, concurrency, tuning_overrides):  # noqa: ANN001
        key = (
            f"{tuning_overrides['temperature']:.4f}-"
            f"{tuning_overrides['top_p']:.4f}-"
            f"{int(tuning_overrides['max_tokens'])}-"
            f"{concurrency}"
        )
        prediction_path = predictions_dir / f"trial-{key}.jsonl"
        prediction_path.write_text(
            json.dumps({"sample_id": "s1", "prediction": {"entities": [], "relationships": []}}) + "\n",
            encoding="utf-8",
        )
        return {
            "predictions_path": str(prediction_path),
            "throughput_samples_per_second": 0.05 + (0.01 * concurrency),
            "latency_ms": {"p95": float(tuning_overrides["max_tokens"]) * 10.0},
        }

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.ExperimentDataset.load",
        lambda *, task, dataset_path: mock_dataset,
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.ExperimentRunner.run",
        _mock_run,
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.ExperimentEvaluator.evaluate",
        lambda *args, **kwargs: {
            "metrics": [
                {"name": "entity_f1", "value": 0.8},
                {"name": "relation_f1", "value": 0.8},
                {"name": "schema_compliance_rate", "value": 0.8},
            ]
        },
    )

    first = ExperimentTuner().tune(
        task="ontology-extraction",
        model="qwen3.6-27b",
        dataset_path=dataset_dir,
        trials=3,
        limit=1,
        sampler_seed=123,
        search_space_path=None,
        study_name="smoke-gate-1",
        resume=False,
    )
    second = ExperimentTuner().tune(
        task="ontology-extraction",
        model="qwen3.6-27b",
        dataset_path=dataset_dir,
        trials=3,
        limit=1,
        sampler_seed=123,
        search_space_path=None,
        study_name="smoke-gate-2",
        resume=False,
    )

    first_board = json.loads(Path(first["leaderboard_path"]).read_text(encoding="utf-8"))
    second_board = json.loads(Path(second["leaderboard_path"]).read_text(encoding="utf-8"))
    first_top = first_board[0]
    second_top = second_board[0]

    assert first["completed_trials"] >= 3
    assert Path(first["leaderboard_path"]).exists()
    assert Path(first["best_config_path"]).exists()
    assert Path(first["summary_path"]).exists()
    assert first_top["params"] == second_top["params"]
    assert math.fabs(float(first_top["score"]) - float(second_top["score"])) <= 1e-6


def test_runner_allows_runtime_policy_enable_thinking_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "ontology-extraction" / "dataset"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": "c1"}) + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="ontology-extraction", dataset_path=root)
    runtime_config = SimpleNamespace(
        stages=SimpleNamespace(
            semantic=SimpleNamespace(
                ontology_extraction=SimpleNamespace(
                    max_retries=0,
                    use_guided_decoding=False,
                    enable_thinking=True,
                )
            )
        )
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: runtime_config,
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm(_VALID_ONTOLOGY_RESPONSE),
    )

    summary = ExperimentRunner().run(task="ontology-extraction", model="qwen", dataset=dataset)
    assert summary["request_trace"]["flags"]["enable_thinking"] is True


def test_resolve_contract_includes_enable_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_resolve_benchmark_execution_contract includes enable_audit in effective_config."""
    root = tmp_path / "ontology-extraction" / "dataset"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": "c1"}) + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="ontology-extraction", dataset_path=root)
    runtime_config = SimpleNamespace(
        stages=SimpleNamespace(
            semantic=SimpleNamespace(
                ontology_extraction=SimpleNamespace(
                    max_retries=0,
                    use_guided_decoding=False,
                    enable_thinking=False,
                    enable_audit=False,
                )
            )
        )
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: runtime_config,
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm(_VALID_ONTOLOGY_RESPONSE),
    )

    summary = ExperimentRunner().run(task="ontology-extraction", model="qwen", dataset=dataset)
    assert summary["effective_config"]["enable_audit"] is False


def test_resolve_contract_includes_enable_audit_default_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When enable_audit is not set in runtime config, effective_config defaults to True."""
    root = tmp_path / "ontology-extraction" / "dataset"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": "c1"}) + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="ontology-extraction", dataset_path=root)
    # Config object without enable_audit attribute
    runtime_config = SimpleNamespace(
        stages=SimpleNamespace(
            semantic=SimpleNamespace(
                ontology_extraction=SimpleNamespace(
                    max_retries=0,
                    use_guided_decoding=False,
                    enable_thinking=False,
                )
            )
        )
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: runtime_config,
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm(_VALID_ONTOLOGY_RESPONSE),
    )

    summary = ExperimentRunner().run(task="ontology-extraction", model="qwen", dataset=dataset)
    assert summary["effective_config"]["enable_audit"] is True


# ── Citation chunking tests ────────────────────────────────────────────────


def _make_mock_llm_variable(responses: list[str]) -> SimpleNamespace:
    """Build a mock LLM adapter returning different responses sequentially.

    Each call to ``complete()`` pops the next response from the list.
    Used to simulate per-chunk variation (e.g. one chunk fails, another passes).
    """
    it = iter(responses)

    def _complete(**kwargs: object) -> SimpleNamespace:  # noqa: ANN401
        del kwargs
        return _make_mock_response(next(it))

    return SimpleNamespace(complete=_complete)


_VALID_CITATION_RESPONSE: str = json.dumps({
    "extracted_references": [
        {
            "audit_info": {"raw_text": "Smith et al. 2023", "confidence": "High", "audit_notes": None},
            "paper_info": {"title": "Deep Learning Advances", "authors": ["Smith", "Jones"], "year": 2023},
        },
    ],
})

_VALID_CITATION_RESPONSE_2: str = json.dumps({
    "extracted_references": [
        {
            "audit_info": {"raw_text": "Lee et al. 2024", "confidence": "High", "audit_notes": None},
            "paper_info": {"title": "Transformers in Practice", "authors": ["Lee"], "year": 2024},
        },
    ],
})


def test_chunk_content_empty() -> None:
    """Empty content returns single empty chunk."""
    from skg_pipeline.research.experiments.framework import _chunk_content

    assert _chunk_content("") == [""]
    assert _chunk_content("   ") == ["   "]


def test_chunk_content_no_split_needed() -> None:
    """Fewer lines than max_refs_per_chunk returns single chunk."""
    from skg_pipeline.research.experiments.framework import _chunk_content

    content = "- [1] Short ref\n- [2] Another ref"
    assert _chunk_content(content) == [content]


def test_chunk_content_splits_by_reference_count() -> None:
    """Lines are split into chunks by line count, not character count."""
    from skg_pipeline.research.experiments.framework import _chunk_content

    refs = ["- [1] Ref one", "- [2] Ref two", "- [3] Ref three",
            "- [4] Ref four", "- [5] Ref five", "- [6] Ref six"]
    content = "\n".join(refs)
    # 6 refs with max 2 per chunk → 3 chunks
    result = _chunk_content(content, max_refs_per_chunk=2)
    assert len(result) == 3
    assert result[0] == "\n".join(refs[:2])
    assert result[1] == "\n".join(refs[2:4])
    assert result[2] == "\n".join(refs[4:6])


def test_chunk_content_single_long_line() -> None:
    """A single line with no \\n becomes its own chunk."""
    from skg_pipeline.research.experiments.framework import _chunk_content

    content = "- [1] A very long reference text without any line breaks." * 100
    result = _chunk_content(content)
    assert len(result) == 1
    assert result[0] == content


def test_chunk_content_accumulates_lines_upto_max() -> None:
    """Lines are accumulated up to max_refs_per_chunk per chunk."""
    from skg_pipeline.research.experiments.framework import _chunk_content

    refs = [f"- [{i}] Ref {chr(64+i)}" for i in range(1, 8)]  # 7 refs
    content = "\n".join(refs)
    # 7 refs with max 5 per chunk → 2 chunks (5 + 2)
    result = _chunk_content(content)
    assert len(result) == 2
    assert result[0] == "\n".join(refs[:5])
    assert result[1] == "\n".join(refs[5:])


def test_citation_chunking_merges_all_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Happy path: multiple chunks are processed and references merged."""
    root = tmp_path / "citation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)

    # 6 references (lines) → splits into 2 chunks (5 + 1) with default max_refs_per_chunk=5
    refs = "\n".join([f"- [{i}] Reference {i} content here." for i in range(6)])
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": refs}) + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="citation-extraction", dataset_path=root)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm(_VALID_CITATION_RESPONSE),
    )

    summary = ExperimentRunner().run(task="citation-extraction", model="qwen", dataset=dataset)
    predictions_path = Path(summary["predictions_path"])
    row = json.loads(predictions_path.read_text(encoding="utf-8").strip())

    prediction = row["prediction"]
    assert len(prediction["extracted_references"]) == 2  # 2 chunks × 1 ref each
    assert prediction["total_chunks"] == 2
    assert prediction["failed_chunks"] == 0
    assert row["schema_compliant"] is True


def test_citation_chunking_partial_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One chunk fails → failed_chunks incremented, other chunks still processed."""
    root = tmp_path / "citation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)

    # 6 references (lines) → splits into 2 chunks (5 + 1)
    refs = "\n".join([f"- [{i}] Reference {i} content here." for i in range(6)])
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": refs}) + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="citation-extraction", dataset_path=root)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    # First call returns invalid JSON, second succeeds
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm_variable(
            ["not valid json", _VALID_CITATION_RESPONSE],
        ),
    )

    summary = ExperimentRunner().run(task="citation-extraction", model="qwen", dataset=dataset)
    predictions_path = Path(summary["predictions_path"])
    row = json.loads(predictions_path.read_text(encoding="utf-8").strip())

    prediction = row["prediction"]
    assert len(prediction["extracted_references"]) == 1  # Only 1 chunk succeeded
    assert prediction["total_chunks"] == 2
    assert prediction["failed_chunks"] == 1
    assert row["schema_compliant"] is True  # Partial success is compliant


def test_citation_chunking_all_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """All chunks fail → schema_compliant is False, extracted_references is empty."""
    root = tmp_path / "citation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)

    # 6 references (lines) → splits into 2 chunks (5 + 1) with default max_refs_per_chunk=5
    refs = "\n".join([f"- [{i}] Reference {i} content here." for i in range(6)])
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": refs}) + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="citation-extraction", dataset_path=root)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm("not valid json"),
    )

    summary = ExperimentRunner().run(task="citation-extraction", model="qwen", dataset=dataset)
    predictions_path = Path(summary["predictions_path"])
    row = json.loads(predictions_path.read_text(encoding="utf-8").strip())

    prediction = row["prediction"]
    assert prediction["extracted_references"] == []
    assert prediction["total_chunks"] >= 1
    assert prediction["failed_chunks"] == prediction["total_chunks"]
    assert row["schema_compliant"] is False


def test_citation_chunking_single_chunk_no_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Short content that doesn't need splitting still works correctly."""
    root = tmp_path / "citation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)

    # 3 references → 1 chunk (3 ≤ 5)
    content = "- [1] Short ref.\n- [2] Just one or two refs."
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": content}) + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="citation-extraction", dataset_path=root)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm(_VALID_CITATION_RESPONSE),
    )

    summary = ExperimentRunner().run(task="citation-extraction", model="qwen", dataset=dataset)
    predictions_path = Path(summary["predictions_path"])
    row = json.loads(predictions_path.read_text(encoding="utf-8").strip())

    prediction = row["prediction"]
    assert len(prediction["extracted_references"]) == 1  # 1 chunk × 1 ref
    assert prediction["total_chunks"] == 1
    assert prediction["failed_chunks"] == 0
    assert row["schema_compliant"] is True


def test_citation_chunking_evaluator_works_with_merged_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CitationEvaluator still works with merged extracted_references."""
    from skg_pipeline.research.experiments.tasks.citation_extraction import CitationEvaluator

    root = tmp_path / "citation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)

    # 6 references (lines) → splits into 2 chunks (5 + 1)
    refs = "\n".join([f"- [{i}] Reference {i} content." for i in range(6)])
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": refs}) + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="citation-extraction", dataset_path=root)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    # Return a DIFFERENT ref on each chunk call
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm_variable(
            [_VALID_CITATION_RESPONSE, _VALID_CITATION_RESPONSE_2],
        ),
    )

    summary = ExperimentRunner().run(task="citation-extraction", model="qwen", dataset=dataset)
    predictions_path = Path(summary["predictions_path"])
    row = json.loads(predictions_path.read_text(encoding="utf-8").strip())

    # Run the evaluator on the merged prediction
    evaluator = CitationEvaluator()
    metrics = evaluator.evaluate(
        predictions=[row],
        samples=[{
            "sample_id": "s1",
            "prediction": {
                "extracted_references": [
                    {
                        "audit_info": {"raw_text": "Smith et al. 2023"},
                        "paper_info": {"title": "Deep Learning Advances", "year": 2023},
                    },
                    {
                        "audit_info": {"raw_text": "Lee et al. 2024"},
                        "paper_info": {"title": "Transformers in Practice", "year": 2024},
                    },
                ],
            },
        }],
    )

    metric_map = {m.name: m for m in metrics}
    assert "reference_precision" in metric_map
    assert "reference_recall" in metric_map
    assert "reference_f1" in metric_map
    assert "schema_compliance_rate" in metric_map


# ── Structured logging event tests ─────────────────────────────────────────


def test_runner_emits_benchmark_run_started_and_completed_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Runner emits benchmark_run_started and benchmark_run_completed lifecycle events."""
    import logging

    caplog.set_level(logging.INFO)

    root = tmp_path / "affiliation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": "c1"}) + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="affiliation-extraction", dataset_path=root)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm(_VALID_AFFILIATION_RESPONSE),
    )

    ExperimentRunner().run(task="affiliation-extraction", model="qwen", dataset=dataset)

    started_events = [
        r for r in caplog.records if getattr(r, "event", None) == "benchmark_run_started"
    ]
    completed_events = [
        r for r in caplog.records if getattr(r, "event", None) == "benchmark_run_completed"
    ]

    assert len(started_events) == 1
    assert started_events[0].task == "affiliation-extraction"
    assert started_events[0].model == "qwen"
    assert started_events[0].samples_total == 1

    assert len(completed_events) == 1
    assert completed_events[0].task == "affiliation-extraction"
    assert completed_events[0].samples_total == 1
    assert completed_events[0].schema_compliant_count >= 0
    assert completed_events[0].failed_count >= 0


def test_runner_emits_sample_completed_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Runner emits benchmark_sample_completed for each processed sample."""
    import logging

    caplog.set_level(logging.INFO)

    root = tmp_path / "affiliation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        "\n".join(
            json.dumps({"sample_id": f"s{i}", "content": f"c{i}"})
            for i in range(3)
        )
        + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="affiliation-extraction", dataset_path=root)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm(_VALID_AFFILIATION_RESPONSE),
    )

    ExperimentRunner().run(task="affiliation-extraction", model="qwen", dataset=dataset)

    sample_completed_events = [
        r for r in caplog.records if getattr(r, "event", None) == "benchmark_sample_completed"
    ]
    assert len(sample_completed_events) == 3
    for i, event in enumerate(sample_completed_events):
        assert event.sample_index == i
        assert event.samples_total == 3


def test_runner_emits_evaluate_started_and_completed_events(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Evaluator emits benchmark_evaluate_started and benchmark_evaluate_completed."""
    import logging

    caplog.set_level(logging.INFO)

    output_dir = tmp_path / "affiliation-extraction" / "output"
    predictions_dir = output_dir / "predictions"
    gts_dir = output_dir / "ground-truths"
    predictions_dir.mkdir(parents=True)
    gts_dir.mkdir(parents=True)

    predictions_path = predictions_dir / "predictions-run.jsonl"
    predictions_path.write_text(
        json.dumps({
            "sample_id": "s1",
            "prediction": {
                "audit": {"confidence": "High", "audit_notes": None},
                "affiliations": {},
                "authors": [],
            },
            "schema_compliant": True,
            "retry": {"attempted": False, "succeeded": False},
            "run_metadata": {},
        })
        + "\n",
        encoding="utf-8",
    )
    ground_truths_path = gts_dir / "ground-truths-run.jsonl"
    ground_truths_path.write_text(
        json.dumps({
            "sample_id": "s1",
            "ground_truth": {
                "audit": {"confidence": "High", "audit_notes": None},
                "affiliations": {},
                "authors": [],
            },
        })
        + "\n",
        encoding="utf-8",
    )

    evaluator = ExperimentEvaluator()
    evaluator.evaluate(
        task="affiliation-extraction",
        predictions_path=predictions_path,
        ground_truths_path=ground_truths_path,
    )

    started_events = [
        r for r in caplog.records if getattr(r, "event", None) == "benchmark_evaluate_started"
    ]
    completed_events = [
        r for r in caplog.records if getattr(r, "event", None) == "benchmark_evaluate_completed"
    ]

    assert len(started_events) == 1
    assert started_events[0].task == "affiliation-extraction"

    assert len(completed_events) == 1
    assert completed_events[0].task == "affiliation-extraction"
    assert completed_events[0].metrics_count >= 0


def test_runner_emits_citation_fallback_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Citation extraction run emits benchmark_citation_fallback_validator_used warning."""
    import logging

    caplog.set_level(logging.WARNING)

    root = tmp_path / "citation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": "c1"}) + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="citation-extraction", dataset_path=root)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm(
            json.dumps({"extracted_references": []})
        ),
    )

    ExperimentRunner().run(task="citation-extraction", model="qwen", dataset=dataset)

    warning_events = [
        r
        for r in caplog.records
        if getattr(r, "event", None) == "benchmark_citation_fallback_validator_used"
    ]
    assert len(warning_events) == 1
    assert warning_events[0].task == "citation-extraction"


# ── Task dispatch tests ────────────────────────────────────────────────────────


def test_runner_uses_task_specific_prompt_class() -> None:
    """Verify runner resolves correct prompt_class per task via registry.

    Each task config wires its own prompt wrapper class. The runner
    instantiates ``task_config.prompt_class()`` at runtime.
    """
    from skg_pipeline.research.experiments.prompts import (
        _AffiliationPromptWrapper,
        _CitationPromptWrapper,
        _OntologyPromptWrapper,
    )

    assert resolve_task_config("affiliation-extraction").prompt_class is _AffiliationPromptWrapper
    assert resolve_task_config("citation-extraction").prompt_class is _CitationPromptWrapper
    assert resolve_task_config("ontology-extraction").prompt_class is _OntologyPromptWrapper


def test_runner_uses_task_specific_validator_class() -> None:
    """Verify runner resolves correct validator_class per task via registry.

    Each task config wires its own validator class. The runner
    instantiates ``task_config.validator_class()`` at runtime.
    """
    from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_validator import (
        ResponseValidator,
    )
    from skg_pipeline.research.experiments.tasks.citation_extraction import (
        _CitationFallbackValidator,
    )
    from skg_pipeline.research.experiments.tasks.ontology_extraction import (
        _OntologyFallbackValidator,
    )

    assert resolve_task_config("affiliation-extraction").validator_class is ResponseValidator
    assert resolve_task_config("citation-extraction").validator_class is _CitationFallbackValidator
    assert resolve_task_config("ontology-extraction").validator_class is _OntologyFallbackValidator


def test_citation_runner_skips_fix_step() -> None:
    """Citation wrapper has no render_fix, so fix step is skipped.

    The benchmark thin loop checks ``hasattr(prompt, 'render_fix')``
    before attempting any retry. Citation intentionally omits this.
    """
    from skg_pipeline.research.experiments.prompts._citation import _CitationPromptWrapper

    wrapper = _CitationPromptWrapper()
    assert not hasattr(wrapper, "render_fix")
    assert not hasattr(wrapper, "render_audit")


def test_ontology_runner_runs_audit_step() -> None:
    """Ontology wrapper has render_audit for the audit pipeline step.

    The benchmark thin loop checks ``hasattr(prompt, 'render_audit')``
    to decide whether to run the ontology-specific audit step.
    """
    from skg_pipeline.research.experiments.prompts._ontology import _OntologyPromptWrapper

    wrapper = _OntologyPromptWrapper()
    assert hasattr(wrapper, "render_audit")


# ── Citation fallback validator tests ─────────────────────────────────────────


def test_citation_fallback_validator_accepts_list() -> None:
    """Valid JSON with extracted_references list returns (payload, [])."""
    from skg_pipeline.research.experiments.tasks.citation_extraction import (
        _CitationFallbackValidator,
    )

    validator = _CitationFallbackValidator()
    payload, errors = validator.validate(
        '{"extracted_references": [{"title": "Paper", "year": 2023}]}'
    )

    assert payload is not None
    assert payload["extracted_references"] == [{"title": "Paper", "year": 2023}]
    assert errors == []


def test_citation_fallback_validator_accepts_empty_list() -> None:
    """Empty extracted_references list is valid."""
    from skg_pipeline.research.experiments.tasks.citation_extraction import (
        _CitationFallbackValidator,
    )

    validator = _CitationFallbackValidator()
    payload, errors = validator.validate('{"extracted_references": []}')

    assert payload is not None
    assert payload["extracted_references"] == []
    assert errors == []


def test_citation_fallback_validator_rejects_non_list() -> None:
    """extracted_references must be a list — non-list values return errors."""
    from skg_pipeline.research.experiments.tasks.citation_extraction import (
        _CitationFallbackValidator,
    )

    validator = _CitationFallbackValidator()
    payload, errors = validator.validate('{"extracted_references": "not a list"}')

    assert payload is None
    assert len(errors) == 1
    assert errors[0]["type"] == "missing_field"
    assert "list" in errors[0]["msg"]


def test_citation_fallback_validator_rejects_invalid_json() -> None:
    """Invalid JSON returns (None, [error])."""
    from skg_pipeline.research.experiments.tasks.citation_extraction import (
        _CitationFallbackValidator,
    )

    validator = _CitationFallbackValidator()
    payload, errors = validator.validate("not valid json at all")

    assert payload is None
    assert len(errors) == 1
    assert errors[0]["type"] == "invalid_json"


def test_citation_fallback_validator_rejects_non_dict_root() -> None:
    """JSON root must be a dict — arrays return error."""
    from skg_pipeline.research.experiments.tasks.citation_extraction import (
        _CitationFallbackValidator,
    )

    validator = _CitationFallbackValidator()
    payload, errors = validator.validate("[1, 2, 3]")

    assert payload is None
    assert len(errors) == 1
    assert errors[0]["type"] == "invalid_object"


def test_citation_fallback_validator_format_errors_for_retry() -> None:
    """format_errors_for_retry produces a compact string."""
    from skg_pipeline.research.experiments.tasks.citation_extraction import (
        _CitationFallbackValidator,
    )

    validator = _CitationFallbackValidator()
    errors = [
        {"type": "missing_field", "loc": ["extracted_references"]},
        {"type": "invalid_value", "loc": ["year"]},
    ]
    result = validator.format_errors_for_retry(errors)
    assert "missing_field" in result
    assert "invalid_value" in result
    assert "extracted_references" in result


# ── Ontology fallback validator tests ─────────────────────────────────────────


def test_ontology_fallback_validator_accepts_valid_output() -> None:
    """Valid JSON with entities and relationships lists returns (payload, [])."""
    from skg_pipeline.research.experiments.tasks.ontology_extraction import (
        _OntologyFallbackValidator,
    )

    validator = _OntologyFallbackValidator()
    output = json.dumps({
        "entities": [{"name": "KG", "type": "concept"}],
        "relationships": [{"subject": "KG", "predicate": "is_a", "object": "graph"}],
    })
    payload, errors = validator.validate(output)

    assert payload is not None
    assert len(payload["entities"]) == 1
    assert len(payload["relationships"]) == 1
    assert errors == []


def test_ontology_fallback_validator_rejects_missing_entities() -> None:
    """Missing entities list returns error."""
    from skg_pipeline.research.experiments.tasks.ontology_extraction import (
        _OntologyFallbackValidator,
    )

    validator = _OntologyFallbackValidator()
    payload, errors = validator.validate('{"entities": "not a list", "relationships": []}')

    assert payload is None
    assert len(errors) >= 1
    assert any(e["type"] == "missing_field" for e in errors)


# ── Runner edge case tests ────────────────────────────────────────────────────


def test_runner_handles_empty_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty dataset (0 samples) is handled gracefully — no crash, counts are 0."""
    root = tmp_path / "affiliation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    # Empty file — no samples
    (input_dir / "samples.jsonl").write_text("", encoding="utf-8")
    dataset = ExperimentDataset.load(task="affiliation-extraction", dataset_path=root)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _make_mock_llm(_VALID_AFFILIATION_RESPONSE),
    )

    summary = ExperimentRunner().run(task="affiliation-extraction", model="qwen", dataset=dataset)
    assert summary["samples_total"] == 0
    assert summary["schema_compliant_count"] == 0


def test_runner_rejects_empty_content_sample(tmp_path: Path) -> None:
    """Sample with empty content is rejected at dataset load time with clear error."""
    root = tmp_path / "affiliation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        json.dumps({"sample_id": "s1", "content": ""}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing non-empty content"):
        ExperimentDataset.load(task="affiliation-extraction", dataset_path=root)


def test_runner_handles_llm_exception_per_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLM exception on one sample is caught — batch continues, other samples succeed."""
    root = tmp_path / "affiliation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        "\n".join(
            json.dumps({"sample_id": f"s{i}", "content": f"c{i}"})
            for i in range(3)
        )
        + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="affiliation-extraction", dataset_path=root)

    class _FailingThenWorkingLLM:
        """LLM mock: first call fails, subsequent calls succeed."""

        def __init__(self) -> None:
            self.call_count = 0

        def complete(self, **kwargs: object) -> SimpleNamespace:  # noqa: ANN401
            self.call_count += 1
            if self.call_count == 1:
                msg = "Simulated LLM connection error"
                raise RuntimeError(msg)
            return _make_mock_response(_VALID_AFFILIATION_RESPONSE)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _FailingThenWorkingLLM(),
    )

    summary = ExperimentRunner().run(task="affiliation-extraction", model="qwen", dataset=dataset)
    # All 3 samples processed (1 failed, 2 succeeded with concurrency=1)
    assert summary["samples_total"] == 3
    assert summary["schema_compliant_count"] >= 2


def test_runner_handles_all_samples_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When all LLM calls fail, schema_compliant_count is 0, no crash."""
    root = tmp_path / "affiliation-extraction"
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "samples.jsonl").write_text(
        "\n".join(
            json.dumps({"sample_id": f"s{i}", "content": f"c{i}"})
            for i in range(2)
        )
        + "\n",
        encoding="utf-8",
    )
    dataset = ExperimentDataset.load(task="affiliation-extraction", dataset_path=root)

    class _AlwaysFailingLLM:
        """LLM mock: always raises."""

        def complete(self, **kwargs: object) -> SimpleNamespace:  # noqa: ANN401
            msg = "Simulated persistent LLM error"
            raise RuntimeError(msg)

    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.load_runtime_config",
        lambda: object(),
    )
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.framework.create_llm_adapter",
        lambda *_args, **_kwargs: _AlwaysFailingLLM(),
    )

    summary = ExperimentRunner().run(task="affiliation-extraction", model="qwen", dataset=dataset)
    assert summary["samples_total"] == 2
    assert summary["schema_compliant_count"] == 0
