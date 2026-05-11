"""Tests for LiteLLM OpenAI-SDK adapter behavior."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import httpx
import openai
import pytest

import skg_pipeline.infrastructure.base_clients.llm.litellm_adapter as adapter_module
from skg_pipeline.infrastructure.base_clients.llm import (
    LiteLlmAdapter,
    LlmApiError,
    LlmConnectionError,
    LlmMessage,
    LlmModelNotFoundError,
    LlmParameterConflictError,
    LlmPort,
    LlmRateLimitError,
    LlmResponseParseError,
    LlmTimeoutError,
)


def _build_openai_response(
    *,
    content: str | None = "hello",
    model: str = "llm.vllm.qwen3.6-27b",
    finish_reason: str | None = "stop",
    prompt_tokens: int = 11,
    completion_tokens: int = 7,
    total_tokens: int = 18,
) -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        model=model,
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
    )


def _request() -> httpx.Request:
    return httpx.Request("POST", "http://localhost:4000/v1/chat/completions")


def _status_error(status_code: int) -> openai.APIStatusError:
    response = httpx.Response(status_code=status_code, request=_request())
    return openai.APIStatusError("status failure", response=response, body={"detail": "x"})


def _parameter_conflict_status_error() -> openai.APIStatusError:
    response = httpx.Response(
        status_code=400,
        request=_request(),
        text=(
            "response_format and structured_outputs cannot be set together "
            "in a single request"
        ),
    )
    return openai.APIStatusError(
        "bad request",
        response=response,
        body={
            "detail": (
                "response_format and structured_outputs are mutually exclusive"
            )
        },
    )


@pytest.fixture
def client_factory(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {}

    def _factory(**kwargs: Any) -> Any:
        create_mock: Mock = Mock()
        state["kwargs"] = kwargs
        state["create_mock"] = create_mock
        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock))
        )

    monkeypatch.setattr(adapter_module.openai, "OpenAI", _factory)
    return state


def test_complete_success_maps_response_and_request_fields(
    client_factory: dict[str, Any],
) -> None:
    adapter = LiteLlmAdapter(
        api_base="http://localhost:4000/",
        api_key="secret",
        timeout_seconds=30.0,
        max_retries=5,
    )
    client_factory["create_mock"].return_value = _build_openai_response()

    result = adapter.complete(
        model="llm.vllm.qwen3.6-27b",
        messages=[LlmMessage(role="user", content="Summarize this.")],
        temperature=0.1,
        max_tokens=256,
        response_format={"type": "json_object"},
        extra_body={"structured_outputs": {"json": {"type": "object"}}},
    )

    assert client_factory["kwargs"]["base_url"] == "http://localhost:4000/v1"
    assert client_factory["kwargs"]["api_key"] == "secret"
    assert client_factory["kwargs"]["timeout"] == 30.0
    assert client_factory["kwargs"]["max_retries"] == 5

    client_factory["create_mock"].assert_called_once_with(
        model="llm.vllm.qwen3.6-27b",
        messages=[{"role": "user", "content": "Summarize this."}],
        temperature=0.1,
        max_tokens=256,
        response_format={"type": "json_object"},
        extra_body={"structured_outputs": {"json": {"type": "object"}}},
    )
    assert result.content == "hello"
    assert result.model == "llm.vllm.qwen3.6-27b"
    assert result.usage.prompt_tokens == 11
    assert result.usage.completion_tokens == 7
    assert result.usage.total_tokens == 18
    assert result.finish_reason == "stop"
    assert result.latency_ms >= 0
    assert isinstance(adapter, LlmPort)


def test_complete_maps_api_connection_error(client_factory: dict[str, Any]) -> None:
    adapter = LiteLlmAdapter(api_base="http://localhost:4000")
    client_factory["create_mock"].side_effect = openai.APIConnectionError(
        message="conn failed",
        request=_request(),
    )

    with pytest.raises(LlmConnectionError):
        adapter.complete(model="m", messages=[LlmMessage(role="user", content="x")])


def test_complete_maps_timeout_error(client_factory: dict[str, Any]) -> None:
    adapter = LiteLlmAdapter(api_base="http://localhost:4000", timeout_seconds=3.0)
    client_factory["create_mock"].side_effect = openai.APITimeoutError(request=_request())

    with pytest.raises(LlmTimeoutError):
        adapter.complete(model="m", messages=[LlmMessage(role="user", content="x")])


def test_complete_maps_rate_limit_error(client_factory: dict[str, Any]) -> None:
    adapter = LiteLlmAdapter(api_base="http://localhost:4000")
    response = httpx.Response(status_code=429, request=_request())
    client_factory["create_mock"].side_effect = openai.RateLimitError(
        "rate limited",
        response=response,
        body={"error": "rate_limited"},
    )

    with pytest.raises(LlmRateLimitError):
        adapter.complete(model="m", messages=[LlmMessage(role="user", content="x")])


def test_complete_maps_model_not_found_error(client_factory: dict[str, Any]) -> None:
    adapter = LiteLlmAdapter(api_base="http://localhost:4000")
    response = httpx.Response(status_code=404, request=_request())
    client_factory["create_mock"].side_effect = openai.NotFoundError(
        "model not found",
        response=response,
        body={"error": "not_found"},
    )

    with pytest.raises(LlmModelNotFoundError):
        adapter.complete(model="missing-model", messages=[LlmMessage(role="user", content="x")])


@pytest.mark.parametrize("status_code", [401, 403])
def test_complete_maps_api_status_error_with_auth_hint(
    client_factory: dict[str, Any],
    status_code: int,
) -> None:
    adapter = LiteLlmAdapter(api_base="http://localhost:4000")
    client_factory["create_mock"].side_effect = _status_error(status_code)

    with pytest.raises(LlmApiError) as exc_info:
        adapter.complete(model="m", messages=[LlmMessage(role="user", content="x")])

    message = str(exc_info.value)
    assert exc_info.value.status_code == status_code
    assert "SKG_LLM_API_KEY" in message
    assert "LITELLM_MASTER_KEY" in message


def test_complete_invalid_response_shape_raises_parse_error(
    client_factory: dict[str, Any],
) -> None:
    adapter = LiteLlmAdapter(api_base="http://localhost:4000")
    client_factory["create_mock"].return_value = SimpleNamespace(
        choices=[],
        model="x",
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )

    with pytest.raises(LlmResponseParseError):
        adapter.complete(model="m", messages=[LlmMessage(role="user", content="x")])


def test_complete_maps_parameter_conflict_to_domain_error(
    client_factory: dict[str, Any],
) -> None:
    adapter = LiteLlmAdapter(api_base="http://localhost:4000")
    client_factory["create_mock"].side_effect = _parameter_conflict_status_error()

    with pytest.raises(LlmParameterConflictError):
        adapter.complete(model="m", messages=[LlmMessage(role="user", content="x")])


def test_health_check_returns_true_on_200(
    monkeypatch: pytest.MonkeyPatch,
    client_factory: dict[str, Any],
) -> None:
    _ = client_factory
    adapter = LiteLlmAdapter(api_base="http://localhost:4000")
    get_mock = Mock(return_value=SimpleNamespace(status_code=200))
    monkeypatch.setattr(adapter_module.httpx, "get", get_mock)

    assert adapter.health_check() is True
    get_mock.assert_called_once_with(
        "http://localhost:4000/health",
        headers={"Authorization": "Bearer dummy"},
        timeout=5.0,
    )


def test_health_check_returns_false_on_non_200(
    monkeypatch: pytest.MonkeyPatch,
    client_factory: dict[str, Any],
) -> None:
    _ = client_factory
    adapter = LiteLlmAdapter(api_base="http://localhost:4000")
    monkeypatch.setattr(
        adapter_module.httpx,
        "get",
        Mock(return_value=SimpleNamespace(status_code=503)),
    )

    assert adapter.health_check() is False


def test_health_check_returns_false_on_http_exception(
    monkeypatch: pytest.MonkeyPatch,
    client_factory: dict[str, Any],
) -> None:
    _ = client_factory
    adapter = LiteLlmAdapter(api_base="http://localhost:4000")
    monkeypatch.setattr(
        adapter_module.httpx,
        "get",
        Mock(side_effect=httpx.HTTPError("boom")),
    )

    assert adapter.health_check() is False
