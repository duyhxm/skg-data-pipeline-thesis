"""Tests for LLM adapter factory construction rules."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

import skg_pipeline.infrastructure.base_clients.llm.factory as factory_module
from skg_pipeline.infrastructure.base_clients.llm import (
    LlmConfigError,
    LlmConnectionError,
    LlmMessage,
    LlmPort,
    create_llm_adapter,
)


def _runtime_config(
    *,
    enabled: bool = True,
    api_base: str = "http://localhost:4000",
    api_key_env: str = "SKG_LLM_API_KEY",
    timeout_seconds: float = 120.0,
    max_retries: int = 3,
) -> Any:
    return SimpleNamespace(
        llm=SimpleNamespace(
            enabled=enabled,
            api_base=api_base,
            api_key_env=api_key_env,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
    )


class _AdapterStub:
    def __init__(
        self,
        *,
        api_base: str,
        api_key: str,
        timeout_seconds: float,
        max_retries: int,
    ) -> None:
        self.api_base = api_base
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.health_check_calls = 0
        self.should_be_healthy = True

    def complete(
        self,
        *,
        model: str,
        messages: list[LlmMessage],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> Any:
        _ = (model, messages, temperature, max_tokens, response_format, extra_body)
        return SimpleNamespace()

    def health_check(self) -> bool:
        self.health_check_calls += 1
        return self.should_be_healthy


def test_create_llm_adapter_happy_path_returns_llm_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter_instances: list[_AdapterStub] = []
    logger_mock = Mock()
    monkeypatch.setenv("SKG_LLM_API_KEY", "secret")

    def _adapter_factory(**kwargs: Any) -> _AdapterStub:
        instance = _AdapterStub(**kwargs)
        adapter_instances.append(instance)
        return instance

    monkeypatch.setattr(factory_module, "LiteLlmAdapter", _adapter_factory)
    monkeypatch.setattr(factory_module, "logger", logger_mock)

    adapter = create_llm_adapter(_runtime_config())

    assert isinstance(adapter, LlmPort)
    assert adapter_instances[0].api_key == "secret"
    assert adapter_instances[0].health_check_calls == 1
    logger_mock.info.assert_called_once()
    log_args = logger_mock.info.call_args
    assert log_args.args[0] == "llm_factory_adapter_created"
    assert log_args.kwargs["extra"]["event"] == "llm_factory_adapter_created"


def test_create_llm_adapter_when_disabled_raises_config_error() -> None:
    with pytest.raises(LlmConfigError) as exc_info:
        create_llm_adapter(_runtime_config(enabled=False))

    assert "disabled" in str(exc_info.value).lower()


@pytest.mark.parametrize("api_base", ["", "localhost:4000", "ftp://localhost"])
def test_create_llm_adapter_invalid_api_base_raises_config_error(api_base: str) -> None:
    with pytest.raises(LlmConfigError):
        create_llm_adapter(_runtime_config(api_base=api_base))


def test_create_llm_adapter_health_check_fail_raises_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _adapter_factory(**kwargs: Any) -> _AdapterStub:
        instance = _AdapterStub(**kwargs)
        instance.should_be_healthy = False
        return instance

    monkeypatch.setattr(factory_module, "LiteLlmAdapter", _adapter_factory)

    with pytest.raises(LlmConnectionError):
        create_llm_adapter(_runtime_config())


def test_create_llm_adapter_skip_health_check_does_not_call_health_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter_instances: list[_AdapterStub] = []

    def _adapter_factory(**kwargs: Any) -> _AdapterStub:
        instance = _AdapterStub(**kwargs)
        instance.should_be_healthy = False
        adapter_instances.append(instance)
        return instance

    monkeypatch.setattr(factory_module, "LiteLlmAdapter", _adapter_factory)

    adapter = create_llm_adapter(_runtime_config(), skip_health_check=True)

    assert isinstance(adapter, LlmPort)
    assert adapter_instances[0].health_check_calls == 0
