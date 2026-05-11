"""Tests for provider-agnostic LLM port data models and protocol."""

from __future__ import annotations

from typing import Any

from skg_pipeline.infrastructure.base_clients.llm import (
    LlmMessage,
    LlmPort,
    LlmResponse,
    LlmUsage,
)


def test_llm_message_serialization_roundtrip() -> None:
    message = LlmMessage(role="user", content="Hello")

    payload = message.model_dump()
    restored = LlmMessage.model_validate(payload)

    assert restored == message


def test_llm_usage_serialization_roundtrip() -> None:
    usage = LlmUsage(prompt_tokens=11, completion_tokens=22, total_tokens=33)

    payload = usage.model_dump()
    restored = LlmUsage.model_validate(payload)

    assert restored == usage


def test_llm_response_serialization_roundtrip() -> None:
    response = LlmResponse(
        content='{"ok": true}',
        model="llm.vllm.qwen3.6-27b",
        usage=LlmUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        latency_ms=1234,
        finish_reason="stop",
        metadata={"response_id": "resp_123"},
    )

    payload = response.model_dump()
    restored = LlmResponse.model_validate(payload)

    assert restored == response


class _LlmPortStub:
    def complete(
        self,
        *,
        model: str,
        messages: list[LlmMessage],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> LlmResponse:
        _ = (model, messages, temperature, max_tokens, response_format, extra_body)
        return LlmResponse(
            content="ok",
            model="stub",
            usage=LlmUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            latency_ms=1,
            finish_reason="stop",
        )

    def health_check(self) -> bool:
        return True


def test_llm_port_structural_subtype_check() -> None:
    adapter = _LlmPortStub()

    assert isinstance(adapter, LlmPort)
