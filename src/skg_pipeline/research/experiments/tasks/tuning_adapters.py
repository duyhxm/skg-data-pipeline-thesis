"""Task-specific tuning adapters for the shared Optuna tuner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import optuna

from skg_pipeline.research.experiments.core.tuning import TrialObjective, TuningAdapter, TuningTrialResult


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if payload:
                rows.append(json.loads(payload))
    return rows


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True, slots=True)
class OntologyTrialObjective(TrialObjective):
    """Ontology-specific trial objective and scoring logic."""

    run_trial: Callable[[dict[str, Any], str, Path, int | None], dict[str, Any]] | None = None
    evaluate_predictions: Callable[[Path, Path], dict[str, Any]] | None = None

    def evaluate(
        self,
        *,
        params: dict[str, Any],
        model: str,
        dataset_path: Path,
        limit: int | None,
    ) -> TuningTrialResult:
        run_summary = self._run_trial(params=params, model=model, dataset_path=dataset_path, limit=limit)
        predictions_path = Path(run_summary["predictions_path"])
        prediction_rows = _jsonl_rows(predictions_path)
        prediction_ids = {str(row.get("sample_id", "")).strip() for row in prediction_rows}
        prediction_ids.discard("")
        ground_truth_path = dataset_path / "output" / "ground-truths" / "ground-truths.v1.jsonl"
        if not ground_truth_path.exists():
            raise FileNotFoundError(f"Missing ontology ground truths: {ground_truth_path}")
        subset_rows = [
            row for row in _jsonl_rows(ground_truth_path) if str(row.get("sample_id", "")).strip() in prediction_ids
        ]
        if not subset_rows:
            raise RuntimeError("No matching ground truths found for trial predictions.")
        subset_path = predictions_path.parent.parent / "tuning" / f"gt-subset-{predictions_path.stem}.jsonl"
        subset_path.parent.mkdir(parents=True, exist_ok=True)
        with subset_path.open("w", encoding="utf-8") as handle:
            for row in subset_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        evaluation = self._evaluate_predictions(predictions_path=predictions_path, ground_truths_path=subset_path)
        metrics_by_name = {
            str(metric.get("name")): float(metric.get("value", 0.0))
            for metric in evaluation.get("metrics", [])
            if isinstance(metric, dict)
        }
        entity_f1 = metrics_by_name.get("entity_f1", 0.0)
        relation_f1 = metrics_by_name.get("relation_f1", 0.0)
        schema_rate = metrics_by_name.get("schema_compliance_rate", 0.0)
        throughput = _safe_float(run_summary.get("throughput_samples_per_second"))
        p95_latency = _safe_float((run_summary.get("latency_ms") or {}).get("p95"))
        normalized_throughput = max(0.0, min(1.0, throughput / 0.1))
        normalized_p95 = max(0.0, min(1.0, p95_latency / 120000.0))
        quality = (0.45 * entity_f1) + (0.45 * relation_f1) + (0.10 * schema_rate)
        speed = (0.7 * normalized_throughput) + (0.3 * (1.0 - normalized_p95))
        guard_violations: list[str] = []
        if schema_rate < 0.7:
            guard_violations.append("schema_guard")
        score = (0.65 * quality) + (0.35 * speed)
        if guard_violations:
            score = 0.0
        return TuningTrialResult(
            quality_score=quality,
            speed_score=speed,
            balanced_score=score,
            metrics={
                "entity_f1": entity_f1,
                "relation_f1": relation_f1,
                "schema_compliance_rate": schema_rate,
                "throughput_samples_per_second": throughput,
                "p95_latency_ms": p95_latency,
            },
            guard_violations=tuple(guard_violations),
            request_trace=dict(run_summary.get("request_trace") or {}),
        )

    def _run_trial(
        self,
        *,
        params: dict[str, Any],
        model: str,
        dataset_path: Path,
        limit: int | None,
    ) -> dict[str, Any]:
        if self.run_trial is None:
            raise RuntimeError("Ontology trial run callback is not configured.")
        return self.run_trial(params, model, dataset_path, limit)

    def _evaluate_predictions(
        self,
        *,
        predictions_path: Path,
        ground_truths_path: Path,
    ) -> dict[str, Any]:
        if self.evaluate_predictions is None:
            raise RuntimeError("Ontology trial evaluator callback is not configured.")
        return self.evaluate_predictions(predictions_path, ground_truths_path)


@dataclass(frozen=True, slots=True)
class OntologyTuningAdapter(TuningAdapter):
    """Ontology benchmark tuning adapter with deterministic balanced scoring."""

    task_name: str = "ontology-extraction"
    profile_name: str = "ontology-balanced-v1"
    supports_tuning: bool = True
    objective: TrialObjective | None = None

    def default_search_space(self) -> dict[str, dict[str, Any]]:
        return {
            "temperature": {"type": "float", "low": 0.0, "high": 0.7},
            "top_p": {"type": "float", "low": 0.65, "high": 1.0},
            "max_tokens": {"type": "int", "low": 256, "high": 2048, "step": 64},
            "concurrency": {"type": "int", "low": 1, "high": 4},
        }

    def suggest_params(
        self,
        *,
        trial: optuna.trial.Trial,
        search_space: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for name, spec in search_space.items():
            kind = str(spec.get("type", "")).lower()
            if kind == "int":
                step = int(spec.get("step", 1))
                params[name] = trial.suggest_int(
                    name,
                    int(spec["low"]),
                    int(spec["high"]),
                    step=step,
                )
                continue
            if kind == "float":
                params[name] = trial.suggest_float(
                    name,
                    float(spec["low"]),
                    float(spec["high"]),
                )
                continue
            raise ValueError(f"Unsupported search-space type for '{name}': {kind}")
        return params

    def trial_objective(self) -> TrialObjective:
        if self.objective is None:
            return OntologyTrialObjective()
        return self.objective


@dataclass(frozen=True, slots=True)
class AffiliationTuningAdapterStub(TuningAdapter):
    """Reusable placeholder adapter for affiliation task tuning."""

    task_name: str = "affiliation-extraction"
    profile_name: str = "affiliation-stub-v1"
    supports_tuning: bool = False

    def default_search_space(self) -> dict[str, dict[str, Any]]:
        return {
            "temperature": {"type": "float", "low": 0.0, "high": 0.5},
            "max_tokens": {"type": "int", "low": 512, "high": 2048, "step": 128},
        }

    def suggest_params(
        self,
        *,
        trial: optuna.trial.Trial,
        search_space: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        del search_space
        return {
            "temperature": trial.suggest_float("temperature", 0.0, 0.5),
            "max_tokens": trial.suggest_int("max_tokens", 512, 2048, step=128),
            "profile": self.profile_name,
        }

    def trial_objective(self) -> TrialObjective:
        raise NotImplementedError("Affiliation tuning adapter is not implemented yet.")


@dataclass(frozen=True, slots=True)
class CitationTuningAdapterStub(TuningAdapter):
    """Reusable placeholder adapter for citation task tuning."""

    task_name: str = "citation-extraction"
    profile_name: str = "citation-stub-v1"
    supports_tuning: bool = False

    def default_search_space(self) -> dict[str, dict[str, Any]]:
        return {
            "temperature": {"type": "float", "low": 0.0, "high": 0.5},
            "top_p": {"type": "float", "low": 0.7, "high": 1.0},
        }

    def suggest_params(
        self,
        *,
        trial: optuna.trial.Trial,
        search_space: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        del search_space
        return {
            "temperature": trial.suggest_float("temperature", 0.0, 0.5),
            "top_p": trial.suggest_float("top_p", 0.7, 1.0),
            "profile": self.profile_name,
        }

    def trial_objective(self) -> TrialObjective:
        raise NotImplementedError("Citation tuning adapter is not implemented yet.")


def build_tuning_adapter(task: str) -> TuningAdapter:
    """Resolve tuning adapter for task name."""
    mapping: dict[str, TuningAdapter] = {
        "ontology-extraction": OntologyTuningAdapter(),
        "affiliation-extraction": AffiliationTuningAdapterStub(),
        "citation-extraction": CitationTuningAdapterStub(),
    }
    try:
        return mapping[task]
    except KeyError as exc:
        raise ValueError(f"Unsupported tuning task: {task}") from exc


