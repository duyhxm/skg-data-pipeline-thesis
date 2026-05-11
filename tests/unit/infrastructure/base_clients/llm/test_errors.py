"""Tests for provider-agnostic LLM error taxonomy."""

from __future__ import annotations

from skg_pipeline.infrastructure.base_clients.llm import (
    LlmApiError,
    LlmConfigError,
    LlmConnectionError,
    LlmError,
    LlmModelNotFoundError,
    LlmParameterConflictError,
    LlmRateLimitError,
    LlmResponseParseError,
    LlmTimeoutError,
)


def test_llm_error_base_sets_structured_attributes() -> None:
    error = LlmError("base failure")

    assert error.error_class == "LlmError"
    assert error.error_message == "base failure"
    assert str(error) == "base failure"


def test_llm_connection_error_default_includes_remediation_hint() -> None:
    error = LlmConnectionError()

    assert error.error_class == "LlmConnectionError"
    assert "Check that the server is running" in error.error_message
    assert "SKG_LLM_API_KEY" in error.error_message


def test_llm_connection_error_with_api_base_mentions_endpoint() -> None:
    error = LlmConnectionError(api_base="http://localhost:4000")

    assert "http://localhost:4000" in error.error_message


def test_llm_timeout_error_has_default_and_customized_message() -> None:
    default_error = LlmTimeoutError()
    timed_error = LlmTimeoutError(timeout_seconds=120.0)

    assert default_error.error_message == "LLM request timed out."
    assert timed_error.error_message == "LLM request timed out after 120.0 seconds."


def test_llm_rate_limit_error_has_default_message() -> None:
    error = LlmRateLimitError()

    assert error.error_class == "LlmRateLimitError"
    assert error.error_message == "LLM API rate limit exceeded."


def test_llm_api_error_exposes_status_code_and_default_message() -> None:
    error = LlmApiError(status_code=422)

    assert error.status_code == 422
    assert error.error_class == "LlmApiError"
    assert error.error_message == "LLM API request failed with status code 422."


def test_llm_parameter_conflict_error_has_clear_default_message() -> None:
    error = LlmParameterConflictError()

    assert error.error_class == "LlmParameterConflictError"
    assert "response_format json mode" in error.error_message
    assert "structured_outputs guided decoding" in error.error_message


def test_llm_config_error_has_clear_default_message() -> None:
    error = LlmConfigError()

    assert error.error_class == "LlmConfigError"
    assert error.error_message == "LLM configuration is invalid."


def test_llm_response_parse_error_has_default_message() -> None:
    error = LlmResponseParseError()

    assert error.error_class == "LlmResponseParseError"
    assert error.error_message == "Failed to parse LLM response."


def test_llm_model_not_found_error_exposes_model_and_default_message() -> None:
    error = LlmModelNotFoundError(model="qwen3.6-27b")

    assert error.model == "qwen3.6-27b"
    assert error.error_class == "LlmModelNotFoundError"
    assert "qwen3.6-27b" in error.error_message
