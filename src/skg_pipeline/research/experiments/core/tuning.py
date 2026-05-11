"""Task-agnostic Optuna tuning framework for experiment benchmarks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import optuna
import yaml


@dataclass(frozen=True, slots=True)
class TuningTrialResult:
    """Adapter return payload for one tuning trial."""

    quality_score: float
    speed_score: float
    balanced_score: float
    metrics: dict[str, float] = field(default_factory=dict)
    guard_violations: tuple[str, ...] = ()
    status: str = "ok"
    failure_reason: str | None = None
    request_trace: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TuningSummary:
    """Summary of tuning output artifacts."""

    output_dir: Path
    leaderboard_path: Path
    best_config_path: Path
    summary_path: Path
    trials_dir: Path
    best_score: float
    best_trial_number: int
    completed_trials: int


class TrialObjective(Protocol):
    """Task-level objective contract for evaluating one trial."""

    def evaluate(
        self,
        *,
        params: dict[str, Any],
        model: str,
        dataset_path: Path,
        limit: int | None,
    ) -> TuningTrialResult: ...


class TuningAdapter(Protocol):
    """Task-specific adapter contract consumed by the task-agnostic tuner."""

    task_name: str
    profile_name: str
    supports_tuning: bool

    def default_search_space(self) -> dict[str, dict[str, Any]]: ...

    def suggest_params(
        self,
        *,
        trial: optuna.trial.Trial,
        search_space: dict[str, dict[str, Any]],
    ) -> dict[str, Any]: ...

    def trial_objective(self) -> TrialObjective: ...


class OptunaTuner:
    """Coordinate Optuna trials and persist deterministic tuning artifacts."""

    def __init__(self, *, adapter: TuningAdapter) -> None:
        self._adapter = adapter

    def tune(
        self,
        *,
        model: str,
        dataset_path: Path,
        output_dir: Path,
        trials: int,
        sampler_seed: int,
        limit: int | None,
        search_space_overrides: dict[str, dict[str, Any]] | None = None,
        study_name: str | None = None,
        resume: bool = False,
    ) -> TuningSummary:
        if trials <= 0:
            raise ValueError("trials must be positive")
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

        tuning_dir = output_dir / "tuning"
        trials_dir = tuning_dir / "trials"
        trials_dir.mkdir(parents=True, exist_ok=True)

        search_space = dict(self._adapter.default_search_space())
        if search_space_overrides:
            search_space.update(search_space_overrides)

        sampler = optuna.samplers.TPESampler(seed=sampler_seed)
        storage: str | None = None
        if resume:
            storage = f"sqlite:///{(tuning_dir / 'study.sqlite3').resolve()}"
        study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
            study_name=study_name or f"{self._adapter.task_name}-tuning",
            storage=storage,
            load_if_exists=resume,
        )
        results_by_number: dict[int, TuningTrialResult] = {}
        params_by_number: dict[int, dict[str, Any]] = {}
        objective = self._adapter.trial_objective()

        def _objective(trial: optuna.trial.Trial) -> float:
            params = self._adapter.suggest_params(trial=trial, search_space=search_space)
            try:
                result = objective.evaluate(
                    params=params,
                    model=model,
                    dataset_path=dataset_path,
                    limit=limit,
                )
            except Exception as exc:
                result = TuningTrialResult(
                    quality_score=0.0,
                    speed_score=0.0,
                    balanced_score=0.0,
                    metrics={},
                    guard_violations=("runtime_error",),
                    status="runtime_error",
                    failure_reason=f"{type(exc).__name__}: {exc}",
                )
            results_by_number[trial.number] = result
            params_by_number[trial.number] = params
            self._write_trial_artifact(
                path=trials_dir / f"trial-{trial.number:04d}.json",
                trial_number=trial.number,
                params=params,
                result=result,
            )
            return result.balanced_score

        study.optimize(_objective, n_trials=trials)

        records = self._build_leaderboard_records(
            study=study,
            results_by_number=results_by_number,
            trials_dir=trials_dir,
        )
        leaderboard_path = tuning_dir / "leaderboard.json"
        leaderboard_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

        if not records:
            raise RuntimeError("No trials were completed")
        best = records[0]
        best_trial_number = int(best["trial_number"])
        best_config = {
            "task": self._adapter.task_name,
            "profile": self._adapter.profile_name,
            "model": model,
            "sampler_seed": sampler_seed,
            "trial_number": best_trial_number,
            "params": dict(best.get("params", {})),
            "score": best["score"],
            "quality_score": best["quality_score"],
            "speed_score": best["speed_score"],
            "guard_violations": best["guard_violations"],
            "request_trace": dict(best.get("request_trace") or {}),
        }
        best_config_path = tuning_dir / "best-config.json"
        best_config_path.write_text(
            json.dumps(best_config, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        summary_payload = {
            "task": self._adapter.task_name,
            "profile": self._adapter.profile_name,
            "model": model,
            "dataset_path": str(dataset_path),
            "trials_requested": trials,
            "trials_completed": len(records),
            "sampler_seed": sampler_seed,
            "limit": limit,
            "study_name": study.study_name,
            "best_trial_number": best_trial_number,
            "best_score": best["score"],
            "best_quality_score": best["quality_score"],
            "best_speed_score": best["speed_score"],
            "request_trace": dict(best.get("request_trace") or {}),
            "output_paths": {
                "leaderboard": str(leaderboard_path),
                "best_config": str(best_config_path),
                "trials_dir": str(trials_dir),
            },
        }
        summary_path = tuning_dir / "summary.json"
        summary_path.write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return TuningSummary(
            output_dir=tuning_dir,
            leaderboard_path=leaderboard_path,
            best_config_path=best_config_path,
            summary_path=summary_path,
            trials_dir=trials_dir,
            best_score=float(best["score"]),
            best_trial_number=best_trial_number,
            completed_trials=len(records),
        )

    @staticmethod
    def _write_trial_artifact(
        *,
        path: Path,
        trial_number: int,
        params: dict[str, Any],
        result: TuningTrialResult,
    ) -> None:
        payload = {
            "trial_number": trial_number,
            "params": params,
            "quality_score": result.quality_score,
            "speed_score": result.speed_score,
            "balanced_score": result.balanced_score,
            "metrics": result.metrics,
            "guard_violations": list(result.guard_violations),
            "status": result.status,
            "failure_reason": result.failure_reason,
            "request_trace": result.request_trace,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _build_leaderboard_records(
        *,
        study: optuna.study.Study,
        results_by_number: dict[int, TuningTrialResult],
        trials_dir: Path,
    ) -> list[dict[str, Any]]:
        def _load_trial_result_from_artifact(trial_number: int) -> TuningTrialResult | None:
            artifact = trials_dir / f"trial-{trial_number:04d}.json"
            if not artifact.exists():
                return None
            payload = json.loads(artifact.read_text(encoding="utf-8"))
            return TuningTrialResult(
                quality_score=float(payload.get("quality_score", 0.0)),
                speed_score=float(payload.get("speed_score", 0.0)),
                balanced_score=float(payload.get("balanced_score", 0.0)),
                metrics={
                    str(key): float(value)
                    for key, value in (payload.get("metrics") or {}).items()
                    if isinstance(value, (int, float))
                },
                guard_violations=tuple(str(item) for item in (payload.get("guard_violations") or [])),
                status=str(payload.get("status", "ok")),
                failure_reason=(
                    None
                    if payload.get("failure_reason") is None
                    else str(payload.get("failure_reason"))
                ),
                request_trace=(
                    dict(payload.get("request_trace"))
                    if isinstance(payload.get("request_trace"), dict)
                    else {}
                ),
            )

        rows: list[dict[str, Any]] = []
        for trial in study.trials:
            if trial.value is None:
                continue
            result = results_by_number.get(trial.number)
            if result is None:
                result = _load_trial_result_from_artifact(trial.number)
            if result is None:
                continue
            rows.append(
                {
                    "trial_number": trial.number,
                    "score": trial.value,
                    "quality_score": result.quality_score,
                    "speed_score": result.speed_score,
                    "guard_violations": list(result.guard_violations),
                    "params": trial.params,
                    "metrics": result.metrics,
                    "status": result.status,
                    "failure_reason": result.failure_reason,
                    "request_trace": result.request_trace,
                }
            )
        rows.sort(
            key=lambda row: (
                -float(row["score"]),
                int(row["trial_number"]),
                json.dumps(row["params"], sort_keys=True),
            )
        )
        return rows


def parse_search_space(path: Path | None) -> dict[str, dict[str, Any]] | None:
    """Parse optional JSON/YAML search-space file for tuning overrides."""
    if path is None:
        return None
    suffix = path.suffix.lower()
    raw = path.read_text(encoding="utf-8")
    if suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(raw)
    else:
        payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("search-space payload must be an object")
    return {str(key): dict(value) for key, value in payload.items() if isinstance(value, dict)}
