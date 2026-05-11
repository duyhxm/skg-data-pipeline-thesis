"""Provider-agnostic LLM port and response models."""

from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class LlmMessage(BaseModel):
    """Single chat message for completion requests."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str


class LlmUsage(BaseModel):
    """Token usage metadata reported by an LLM provider."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class LlmResponse(BaseModel):
    """Normalized LLM response payload returned by adapters."""

    model_config = ConfigDict(extra="forbid")

    content: str
    model: str
    usage: LlmUsage
    latency_ms: int
    finish_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class LlmPort(Protocol):
    """Port interface for synchronous LLM inference operations.

    Parameter contract:
    - ``response_format`` is intended for OpenAI-style output constraints
      (for example, ``{"type": "json_object"}``).
    - ``extra_body`` is used for provider-specific options (for example,
      vLLM ``structured_outputs`` and ``chat_template_kwargs``).
    - Callers should avoid setting overlapping JSON constraints in both
      ``response_format`` and ``extra_body`` for the same request.
    """

    def complete(
        self,
        *,
        model: str,
        messages: list[LlmMessage],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> LlmResponse: ...

    def health_check(self) -> bool: ...
