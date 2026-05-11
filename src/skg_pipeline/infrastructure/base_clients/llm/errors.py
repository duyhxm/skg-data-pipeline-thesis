"""Provider-agnostic LLM error taxonomy."""

from __future__ import annotations


class LlmError(Exception):
    """Base class for all LLM client errors."""

    error_code: str = "LLM_ERROR"

    def __init__(self, message: str = "LLM operation failed.") -> None:
        super().__init__(message)
        self.error_class = self.__class__.__name__
        self.error_message = message


class LlmConnectionError(LlmError):
    """Raised when the LLM API server cannot be reached."""
    error_code: str = "LLM_CONNECTION_REFUSED"

    def __init__(self, api_base: str | None = None, message: str | None = None) -> None:
        default_message = (
            "Cannot reach the LLM API server. "
            "Check that the server is running and verify llm.api_base plus "
            "SKG_LLM_API_KEY environment configuration."
        )
        if api_base:
            default_message = (
                f"Cannot reach the LLM API server at {api_base}. "
                "Check that the server is running and verify llm.api_base plus "
                "SKG_LLM_API_KEY environment configuration."
            )
        super().__init__(message or default_message)


class LlmTimeoutError(LlmError):
    """Raised when an LLM request exceeds timeout limits."""
    error_code: str = "LLM_TIMEOUT"

    def __init__(self, timeout_seconds: float | None = None, message: str | None = None) -> None:
        default_message = "LLM request timed out."
        if timeout_seconds is not None:
            default_message = f"LLM request timed out after {timeout_seconds} seconds."
        super().__init__(message or default_message)


class LlmRateLimitError(LlmError):
    """Raised when the LLM API applies rate limiting."""
    error_code: str = "LLM_RATE_LIMITED"

    def __init__(self, message: str = "LLM API rate limit exceeded.") -> None:
        super().__init__(message)


class LlmApiError(LlmError):
    """Raised for non-connectivity API failures returned by the LLM service."""
    error_code: str = "LLM_API_ERROR"

    def __init__(self, status_code: int, message: str | None = None) -> None:
        self.status_code = status_code
        default_message = f"LLM API request failed with status code {status_code}."
        super().__init__(message or default_message)


class LlmParameterConflictError(LlmError):
    """Raised when request parameters are mutually incompatible."""
    error_code: str = "LLM_PARAM_CONFLICT"

    def __init__(
        self,
        message: str = (
            "LLM request contains conflicting parameters. "
            "Use either response_format json mode or structured_outputs "
            "guided decoding, not both in the same request."
        ),
    ) -> None:
        super().__init__(message)


class LlmConfigError(LlmError):
    """Raised when LLM configuration is invalid or incomplete."""
    error_code: str = "LLM_CONFIG_ERROR"

    def __init__(self, message: str = "LLM configuration is invalid.") -> None:
        super().__init__(message)


class LlmResponseParseError(LlmError):
    """Raised when the LLM response cannot be parsed as expected."""
    error_code: str = "LLM_RESPONSE_CORRUPTED"

    def __init__(self, message: str = "Failed to parse LLM response.") -> None:
        super().__init__(message)


class LlmModelNotFoundError(LlmError):
    """Raised when a requested model is unavailable on the LLM server."""
    error_code: str = "LLM_MODEL_NOT_FOUND"

    def __init__(self, model: str, message: str | None = None) -> None:
        self.model = model
        default_message = (
            f"LLM model '{model}' was not found on the server. "
            "Verify model configuration and server deployment."
        )
        super().__init__(message or default_message)


class LlmContextExceededError(LlmError):
    """Raised when the input exceeds the model's context window limit.

    This is a TERMINAL error per PESSM-02 — the content is too long for the model
    and cannot be recovered by retry. The operator must either:
    - Chunk the input into smaller segments, or
    - Use a model with a larger context window, or
    - Mark the paper as TERMINAL and move on.
    """

    error_code: str = "CONTEXT_EXCEEDED"

    def __init__(self, model: str, token_count: int | None = None,
                 max_tokens: int | None = None, message: str | None = None) -> None:
        self.model = model
        self.token_count = token_count
        self.max_tokens = max_tokens
        default_message = (
            f"Input exceeds context window for model '{model}'."
        )
        if token_count is not None and max_tokens is not None:
            default_message = (
                f"Input token count ({token_count}) exceeds model '{model}' "
                f"context window ({max_tokens})."
            )
        super().__init__(message or default_message)
