from __future__ import annotations

import json
from pathlib import Path

import optuna

from skg_pipeline.research.experiments.core.tuning import (
    OptunaTuner,
    TrialObjective,
    TuningTrialResult,
    parse_search_space,
)


class _FakeObjective(TrialObjective):
    def evaluate(self, *, params, model, dataset_path, limit):  # noqa: ANN001, ANN201
        del model, dataset_path, limit
        x = float(params["x"])
        score = max(0.0, 1.0 - abs(x - 0.37))
        return TuningTrialResult(
            quality_score=score,
            speed_score=score,
            balanced_score=score,
            metrics={"x": x},
        )


class _FakeAdapter:
    task_name = "fake-task"
    profile_name = "fake-v1"
    supports_tuning = True

    def default_search_space(self):  # noqa: ANN201
        return {"x": {"type": "float", "low": 0.0, "high": 1.0}}

    def suggest_params(self, *, trial: optuna.trial.Trial, search_space):  # noqa: ANN001, ANN201
        spec = search_space["x"]
        return {"x": trial.suggest_float("x", float(spec["low"]), float(spec["high"]))}

    def trial_objective(self):  # noqa: ANN201
        return _FakeObjective()


def test_optuna_tuner_is_deterministic_with_seed(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir(parents=True)

    first = OptunaTuner(adapter=_FakeAdapter()).tune(
        model="qwen",
        dataset_path=dataset,
        output_dir=tmp_path / "first-output",
        trials=6,
        sampler_seed=77,
        limit=3,
        search_space_overrides=None,
        study_name="deterministic-1",
        resume=False,
    )
    second = OptunaTuner(adapter=_FakeAdapter()).tune(
        model="qwen",
        dataset_path=dataset,
        output_dir=tmp_path / "second-output",
        trials=6,
        sampler_seed=77,
        limit=3,
        search_space_overrides=None,
        study_name="deterministic-2",
        resume=False,
    )

    first_board = json.loads(first.leaderboard_path.read_text(encoding="utf-8"))
    second_board = json.loads(second.leaderboard_path.read_text(encoding="utf-8"))

    assert first.best_trial_number == second.best_trial_number
    assert first.best_score == second.best_score
    assert [item["trial_number"] for item in first_board] == [
        item["trial_number"] for item in second_board
    ]


def test_parse_search_space_supports_yaml(tmp_path: Path) -> None:
    payload_path = tmp_path / "space.yaml"
    payload_path.write_text(
        "temperature:\n  type: float\n  low: 0.0\n  high: 0.2\n",
        encoding="utf-8",
    )
    parsed = parse_search_space(payload_path)
    assert parsed is not None
    assert parsed["temperature"]["type"] == "float"
