"""Interface-first contracts for stage 5 benchmark orchestration.

This module is intentionally structural-only for T-01. It does not change
runtime orchestration behavior and can be introduced incrementally.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class IExperimentStep(Protocol):
    """Single pipeline step contract."""

    name: str
    step_type: str

    def when(self, context: dict[str, Any]) -> bool: ...

    def execute(self, context: dict[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class IStepEngine(Protocol):
    """Pipeline execution engine contract."""

    def run_pipeline(
        self,
        pipeline: "ITaskExecutionPipeline",
        context: dict[str, Any],
    ) -> dict[str, Any]: ...


@runtime_checkable
class ITaskExecutionPipeline(Protocol):
    """Ordered collection of experiment steps for one task."""

    steps: list[IExperimentStep]


@runtime_checkable
class ITaskSpec(Protocol):
    """Task plugin contract consumed by orchestrator layers."""

    task_name: str

    def build_config_schema(self) -> dict[str, Any]: ...

    def build_pipeline(self, config: dict[str, Any]) -> ITaskExecutionPipeline: ...

    def build_evaluator(self) -> Any: ...

    def build_tuning_adapter(self) -> Any: ...

    def artifact_policy(self) -> dict[str, Any]: ...


@runtime_checkable
class IConfigResolver(Protocol):
    """Resolve layered benchmark configuration."""

    def resolve(self, *, layers: list[dict[str, Any]]) -> dict[str, Any]: ...

    def validate(self, *, config: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class IInferencePolicyResolver(Protocol):
    """Resolve benchmark-local inference policy settings."""

    def resolve(self, *, task_name: str, config: dict[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class ITrialObjective(Protocol):
    """Normalize trial outputs into one optimization score."""

    def score(self, *, metrics: dict[str, float], metadata: dict[str, Any] | None = None) -> float: ...


@runtime_checkable
class IArtifactWriter(Protocol):
    """Persist benchmark artifacts and return output paths."""

    def write(self, *, output_dir: Path, payload: dict[str, Any]) -> dict[str, str]: ...


@runtime_checkable
class ITelemetryCollector(Protocol):
    """Collect and aggregate benchmark telemetry."""

    def collect(self, *, sample_data: dict[str, Any]) -> None: ...

    def summary(self) -> dict[str, Any]: ...


def is_contract_instance(value: object, contract: type[Any]) -> bool:
    """Best-effort runtime structural check for a protocol contract."""

    return isinstance(value, contract)


def assert_contract(value: object, contract: type[Any], *, name: str) -> None:
    """Raise a helpful error when value does not satisfy a contract."""

    if not is_contract_instance(value, contract):
        raise TypeError(f"{name} must implement {contract.__name__}")
