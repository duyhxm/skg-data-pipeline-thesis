from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from skg_pipeline.research.experiments.contracts.ports import (
    IArtifactWriter,
    IConfigResolver,
    IExperimentStep,
    IInferencePolicyResolver,
    IStepEngine,
    ITaskExecutionPipeline,
    ITaskSpec,
    ITelemetryCollector,
    ITrialObjective,
    assert_contract,
    is_contract_instance,
)


class _StubStep:
    name = "extract"
    step_type = "llm_call"

    def when(self, context: dict[str, Any]) -> bool:
        return bool(context.get("enabled", True))

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        return {"done": True, **context}


class _StubTaskSpec:
    task_name = "stub-task"

    def build_config_schema(self) -> dict[str, Any]:
        return {"type": "object"}

    def build_pipeline(self, config: dict[str, Any]) -> "_StubPipeline":
        del config
        return _StubPipeline()

    def build_evaluator(self) -> Any:
        return object()

    def build_tuning_adapter(self) -> Any:
        return object()

    def artifact_policy(self) -> dict[str, Any]:
        return {"version": "v1"}


class _StubPipeline:
    steps = [_StubStep()]


class _StubStepEngine:
    def run_pipeline(self, pipeline: ITaskExecutionPipeline, context: dict[str, Any]) -> dict[str, Any]:
        out = dict(context)
        for step in pipeline.steps:
            if step.when(out):
                out.update(step.execute(out))
        return out


class _StubConfigResolver:
    def resolve(self, *, layers: list[dict[str, Any]]) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for layer in layers:
            merged.update(layer)
        return merged

    def validate(self, *, config: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
        del schema
        return config


class _StubPolicyResolver:
    def resolve(self, *, task_name: str, config: dict[str, Any]) -> dict[str, Any]:
        return {"task": task_name, **config}


class _StubTrialObjective:
    def score(self, *, metrics: dict[str, float], metadata: dict[str, Any] | None = None) -> float:
        del metadata
        return float(metrics.get("score", 0.0))


class _StubArtifactWriter:
    def write(self, *, output_dir: Path, payload: dict[str, Any]) -> dict[str, str]:
        del payload
        return {"output_dir": str(output_dir)}


class _StubTelemetryCollector:
    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    def collect(self, *, sample_data: dict[str, Any]) -> None:
        self._rows.append(sample_data)

    def summary(self) -> dict[str, Any]:
        return {"count": len(self._rows)}


def test_contract_helpers_accept_valid_structural_implementations(tmp_path: Path) -> None:
    step = _StubStep()
    spec = _StubTaskSpec()
    engine = _StubStepEngine()
    resolver = _StubConfigResolver()
    policy = _StubPolicyResolver()
    objective = _StubTrialObjective()
    writer = _StubArtifactWriter()
    telemetry = _StubTelemetryCollector()

    assert is_contract_instance(step, IExperimentStep)
    assert is_contract_instance(spec, ITaskSpec)
    assert is_contract_instance(spec.build_pipeline({}), ITaskExecutionPipeline)
    assert is_contract_instance(engine, IStepEngine)
    assert is_contract_instance(resolver, IConfigResolver)
    assert is_contract_instance(policy, IInferencePolicyResolver)
    assert is_contract_instance(objective, ITrialObjective)
    assert is_contract_instance(writer, IArtifactWriter)
    assert is_contract_instance(telemetry, ITelemetryCollector)

    assert_contract(spec, ITaskSpec, name="task_spec")
    assert writer.write(output_dir=tmp_path, payload={})["output_dir"] == str(tmp_path)


def test_assert_contract_raises_for_non_conforming_object() -> None:
    with pytest.raises(TypeError, match="must implement ITaskSpec"):
        assert_contract(object(), ITaskSpec, name="task_spec")
