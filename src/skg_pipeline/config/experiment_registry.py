"""Experiment registry for task-scoped experiment profile resolution."""

from __future__ import annotations

from typing import Mapping

from skg_pipeline.config.model_registry import ModelRegistry
from skg_pipeline.config.models import ExperimentProfileConfig, RuntimeConfig


class ExperimentRegistry:
    """Resolve experiment profiles and validate linked model definitions."""

    def __init__(
        self,
        *,
        experiments: Mapping[str, Mapping[str, ExperimentProfileConfig]],
        model_registry: ModelRegistry,
    ) -> None:
        self._experiments = {
            task: dict(task_profiles) for task, task_profiles in experiments.items()
        }
        self._model_registry = model_registry

    @classmethod
    def from_runtime_config(cls, runtime_config: RuntimeConfig) -> "ExperimentRegistry":
        return cls(
            experiments=runtime_config.experiments,
            model_registry=ModelRegistry.from_runtime_config(runtime_config),
        )

    def get_experiment(
        self,
        *,
        task_name: str,
        profile_name: str,
    ) -> ExperimentProfileConfig:
        """Return a validated experiment profile by task/profile name."""

        task_profiles = self._experiments.get(task_name)
        if task_profiles is None:
            raise ValueError(f"Unknown experiment task namespace: {task_name}")

        profile = task_profiles.get(profile_name)
        if profile is None:
            raise ValueError(
                f"Unknown experiment profile '{profile_name}' for task '{task_name}'."
            )

        if profile.task != task_name:
            raise ValueError(
                f"Experiment profile task mismatch for {task_name}/{profile_name}: "
                f"found '{profile.task}'."
            )

        # Ensure referenced model exists and is allowed for the task.
        self._model_registry.resolve_model_for_task(
            task_name=task_name,
            model_id=profile.model_id,
        )

        return profile

    def list_profiles(self, task_name: str) -> list[str]:
        """List available profile names for a task namespace."""

        task_profiles = self._experiments.get(task_name)
        if task_profiles is None:
            return []
        return sorted(task_profiles.keys())
