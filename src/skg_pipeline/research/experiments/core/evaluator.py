"""Task-agnostic evaluation contracts for experiment tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class MetricResult:
    """Single metric output from an experiment evaluator."""

    name: str
    value: float
    details: dict[str, Any] = field(default_factory=dict)


class ExperimentEvaluator(Protocol):
    """Protocol for task-specific evaluator implementations."""

    def evaluate(
        self,
        *,
        predictions: list[dict[str, Any]],
        samples: list[dict[str, Any]],
    ) -> list[MetricResult]: ...
