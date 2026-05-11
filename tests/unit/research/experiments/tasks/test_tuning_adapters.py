from __future__ import annotations

from pathlib import Path

import pytest

from skg_pipeline.research.experiments.tasks.tuning_adapters import (
    AffiliationTuningAdapterStub,
    CitationTuningAdapterStub,
    OntologyTrialObjective,
    build_tuning_adapter,
)


def test_ontology_trial_objective_computes_balanced_score(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(parents=True)
    predictions_path = predictions_dir / "trial.jsonl"
    predictions_path.write_text('{"sample_id":"s1","prediction":{}}\n', encoding="utf-8")
    gt_path = output_dir / "ground-truths" / "ground-truths.v1.jsonl"
    gt_path.parent.mkdir(parents=True)
    gt_path.write_text('{"sample_id":"s1","ground_truth":{}}\n', encoding="utf-8")

    objective = OntologyTrialObjective(
        run_trial=lambda _params, _model, _dataset_path, _limit: {
            "predictions_path": str(predictions_path),
            "throughput_samples_per_second": 0.08,
            "latency_ms": {"p95": 20000},
        },
        evaluate_predictions=lambda _predictions_path, _gt_subset_path: {
            "metrics": [
                {"name": "entity_f1", "value": 0.8},
                {"name": "relation_f1", "value": 0.7},
                {"name": "schema_compliance_rate", "value": 0.9},
            ]
        },
    )
    result = objective.evaluate(
        params={"temperature": 0.1, "max_tokens": 512, "top_p": 0.9, "concurrency": 1},
        model="qwen",
        dataset_path=tmp_path,
        limit=1,
    )
    assert result.quality_score == pytest.approx(0.765)
    assert result.speed_score == pytest.approx(0.81)
    assert result.balanced_score == pytest.approx(0.78075)
    assert result.guard_violations == ()


def test_build_tuning_adapter_supports_current_and_stub_tasks() -> None:
    ontology_adapter = build_tuning_adapter("ontology-extraction")
    assert ontology_adapter.task_name == "ontology-extraction"
    assert ontology_adapter.supports_tuning is True
    assert isinstance(build_tuning_adapter("affiliation-extraction"), AffiliationTuningAdapterStub)
    assert isinstance(build_tuning_adapter("citation-extraction"), CitationTuningAdapterStub)


def test_stub_adapters_fail_fast() -> None:
    with pytest.raises(NotImplementedError):
        build_tuning_adapter("affiliation-extraction").trial_objective()
    with pytest.raises(NotImplementedError):
        build_tuning_adapter("citation-extraction").trial_objective()


def test_ontology_adapter_requires_objective() -> None:
    objective = build_tuning_adapter("ontology-extraction").trial_objective()
    assert isinstance(objective, OntologyTrialObjective)

