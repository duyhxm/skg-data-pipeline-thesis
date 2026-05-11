"""Task-specific production policies for LLM completion parameters.

This module defines fixed inference profiles for Stage 5 extraction tasks.
Policies are keyed by task name and are intentionally immutable at runtime.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class LlmInferencePolicy(BaseModel):
    """Immutable set of inference parameters for one usage profile.

    The class stores both standard completion arguments (for example
    ``temperature`` and ``max_tokens``) and optional provider-specific values
    that are packed into ``extra_body``.

    Notes:
    - Model instances are frozen, so they cannot be mutated after creation.
    - Unknown fields are forbidden to keep policy definitions explicit.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float = 0.0
    max_tokens: int = 2048
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    seed: int | None = None
    extra_body: dict[str, Any] | None = None

    def to_complete_kwargs(self) -> dict[str, Any]:
        """Build kwargs for ``LlmPort.complete`` from this policy.

        Returned structure intentionally mirrors the original implementation:
        - always includes ``temperature`` and ``max_tokens``,
        - conditionally includes ``extra_body`` when non-empty.

        Provider-specific controls (``top_p``, ``top_k``, ``min_p``,
        ``repetition_penalty``, ``seed``) are merged into ``extra_body``.
        """
        kwargs: dict[str, Any] = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        # Start from caller-provided extra payload, if any.
        extra: dict[str, Any] = dict(self.extra_body or {})

        # Add optional sampling/provider parameters exactly when present.
        if self.top_p is not None:
            extra["top_p"] = self.top_p
        if self.top_k is not None:
            extra["top_k"] = self.top_k
        if self.min_p is not None:
            extra["min_p"] = self.min_p
        if self.repetition_penalty is not None:
            extra["repetition_penalty"] = self.repetition_penalty
        if self.seed is not None:
            extra["seed"] = self.seed

        if extra:
            kwargs["extra_body"] = extra

        return kwargs

    def with_overrides(self, **overrides: Any) -> "LlmInferencePolicy":
        """Return a copied policy with selected fields overridden.

        Uses Pydantic's ``model_copy(update=...)`` so validation and frozen
        behavior remain consistent with the base model.
        """
        return self.model_copy(update=overrides)


INFERENCE_POLICIES: dict[str, LlmInferencePolicy] = {
    "affiliation_extraction": LlmInferencePolicy(
        temperature=0.0,
        max_tokens=5000,
        seed=42,
    ),
    "ontology_extraction": LlmInferencePolicy(
        temperature=0.3,
        max_tokens=4096,
        top_p=0.95,
    ),
    "citation_extraction": LlmInferencePolicy(
        temperature=0.0,
        max_tokens=5000,
        seed=42,
    ),
}


def resolve_inference_policy(policy_name: str, **overrides: Any) -> LlmInferencePolicy:
    """Return a task-specific production policy.

    Runtime overrides are intentionally blocked so every task always runs with
    its approved production configuration.
    """
    if overrides:
        raise ValueError(
            "Runtime overrides are disabled for task production policies. "
            "Update INFERENCE_POLICIES directly in policy.py instead."
        )
    return INFERENCE_POLICIES[policy_name]



