"""Integration smoke tests for LiteLLM adapter against a real server."""

from __future__ import annotations

import json
import os

import pytest

from skg_pipeline.infrastructure.base_clients.llm import (
    LiteLlmAdapter,
    LlmMessage,
    LlmModelNotFoundError,
    LlmResponse,
)

_API_BASE = os.environ.get("SKG_LLM_API_BASE")
_API_KEY = os.environ.get("SKG_LLM_API_KEY", "dummy")
_MODEL = os.environ.get("SKG_LLM_SMOKE_MODEL", "llm.vllm.qwen3.6-27b")


pytestmark = pytest.mark.skipif(
    not _API_BASE,
    reason="SKG_LLM_API_BASE is not set; skipping LLM integration smoke tests.",
)


@pytest.fixture
def adapter() -> LiteLlmAdapter:
    return LiteLlmAdapter(
        api_base=_API_BASE or "",
        api_key=_API_KEY,
        timeout_seconds=30.0,
        max_retries=1,
    )


def test_health_check_reachable(adapter: LiteLlmAdapter) -> None:
    assert adapter.health_check() is True


def test_simple_completion_returns_non_empty_content(adapter: LiteLlmAdapter) -> None:
    response = adapter.complete(
        model=_MODEL,
        messages=[
            LlmMessage(
                role="user",
                content="Reply with exactly: smoke-ok",
            )
        ],
        temperature=0.0,
        max_tokens=16,
    )

    assert response.content.strip()
    _assert_llm_response_shape(response)


def test_json_mode_returns_parseable_json(adapter: LiteLlmAdapter) -> None:
    response = adapter.complete(
        model=_MODEL,
        messages=[
            LlmMessage(
                role="system",
                content="You are a JSON-only assistant.",
            ),
            LlmMessage(
                role="user",
                content=(
                    "Return a JSON object with keys "
                    '"status" and "value". Set status to "ok" and value to 1.'
                ),
            ),
        ],
        temperature=0.0,
        max_tokens=64,
        response_format={"type": "json_object"},
    )

    payload = json.loads(response.content)
    assert isinstance(payload, dict)
    assert payload.get("status") == "ok"
    assert "value" in payload
    _assert_llm_response_shape(response)


def test_invalid_model_raises_model_not_found(adapter: LiteLlmAdapter) -> None:
    with pytest.raises(LlmModelNotFoundError):
        adapter.complete(
            model="this-model-should-not-exist-smoke-test",
            messages=[LlmMessage(role="user", content="hello")],
            temperature=0.0,
            max_tokens=8,
        )


def _assert_llm_response_shape(response: LlmResponse) -> None:
    assert isinstance(response.content, str)
    assert isinstance(response.model, str)
    assert response.model.strip()
    assert isinstance(response.latency_ms, int)
    assert response.latency_ms >= 0
    assert response.finish_reason is None or isinstance(response.finish_reason, str)
    assert isinstance(response.usage.prompt_tokens, int)
    assert isinstance(response.usage.completion_tokens, int)
    assert isinstance(response.usage.total_tokens, int)
    assert response.usage.prompt_tokens >= 0
    assert response.usage.completion_tokens >= 0
    assert response.usage.total_tokens >= 0
