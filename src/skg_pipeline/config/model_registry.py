"""Model registry for task-scoped model resolution."""

from __future__ import annotations

from typing import Mapping

from skg_pipeline.config.models import (
    ModelProfileConfig,
    RuntimeConfig,
    TaskModelProfileConfig,
)


class ModelRegistry:
    """Lookup and resolve model profiles from runtime configuration."""

    def __init__(
        self,
        *,
        models: Mapping[str, ModelProfileConfig],
        task_models: Mapping[str, TaskModelProfileConfig],
    ) -> None:
        self._models = dict(models)
        self._task_models = dict(task_models)

    @classmethod
    def from_runtime_config(cls, runtime_config: RuntimeConfig) -> "ModelRegistry":
        models = {
            profile.id: profile for profile in runtime_config.model_catalog.models
        }
        return cls(models=models, task_models=runtime_config.task_models)

    def get_model(self, model_id: str) -> ModelProfileConfig:
        """Return model profile by id or raise for unknown ids."""

        model = self._models.get(model_id)
        if model is None:
            raise ValueError(f"Unknown model id: {model_id}")
        return model

    def get_task_profile(self, task_name: str) -> TaskModelProfileConfig:
        """Return task-level model selection profile."""

        profile = self._task_models.get(task_name)
        if profile is None:
            raise ValueError(f"Unknown task model profile: {task_name}")
        return profile

    def resolve_model_for_task(
        self,
        *,
        task_name: str,
        model_id: str | None = None,
    ) -> ModelProfileConfig:
        """Resolve explicit or default model profile for a task."""

        task_profile = self.get_task_profile(task_name)
        resolved_model_id = model_id or task_profile.default_model_id

        if resolved_model_id not in task_profile.candidate_model_ids:
            raise ValueError(
                f"Model '{resolved_model_id}' is not in candidate model ids "
                f"for task '{task_name}'."
            )

        return self.get_model(resolved_model_id)

    def list_candidate_models(self, task_name: str) -> list[ModelProfileConfig]:
        """Return all candidate model profiles for a task."""

        task_profile = self.get_task_profile(task_name)
        return [
            self.get_model(model_id) for model_id in task_profile.candidate_model_ids
        ]
