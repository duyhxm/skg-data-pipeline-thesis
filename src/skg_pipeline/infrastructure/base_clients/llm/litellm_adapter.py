"""OpenAI-SDK adapter for a self-hosted LiteLLM proxy."""

from __future__ import annotations

import time
from typing import Any

import httpx
import openai

from skg_pipeline.infrastructure.base_clients.llm.errors import (
    LlmApiError,
    LlmConnectionError,
    LlmModelNotFoundError,
    LlmParameterConflictError,
    LlmRateLimitError,
    LlmResponseParseError,
    LlmTimeoutError,
)
from skg_pipeline.infrastructure.base_clients.llm.port import LlmMessage, LlmResponse, LlmUsage
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger


class LiteLlmAdapter:
    """LLM adapter for OpenAI-compatible LiteLLM proxy endpoints."""

    def __init__(
        self,
        *,
        api_base: str,
        api_key: str = "dummy",
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self._api_base = api_base.rstrip("/")
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._client = openai.OpenAI(
            base_url=f"{self._api_base}/v1",
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )
        self._logger = get_logger(__name__)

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
        start = time.perf_counter_ns()
        request_messages = [
            {"role": message.role, "content": message.content}
            for message in messages
        ]
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": request_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            request_kwargs["response_format"] = response_format
        if extra_body is not None:
            request_kwargs["extra_body"] = extra_body

        try:
            response = self._client.chat.completions.create(**request_kwargs)
            content = self._extract_content(response)
            usage = self._extract_usage(response)
            latency_ms = self._latency_ms(start)
            finish_reason = self._extract_finish_reason(response)
            served_model = self._extract_model(response, fallback_model=model)

            self._logger.info(
                "llm_completion_completed",
                extra=build_event_extra(
                    event="llm_completion_completed",
                    status="completed",
                    model=served_model,
                    latency_ms=latency_ms,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    total_tokens=usage.total_tokens,
                    finish_reason=finish_reason,
                ),
            )

            return LlmResponse(
                content=content,
                model=served_model,
                usage=usage,
                latency_ms=latency_ms,
                finish_reason=finish_reason,
            )
        except openai.APITimeoutError as exc:
            self._log_failure(model=model, start=start, exc=exc)
            raise LlmTimeoutError(timeout_seconds=self._timeout_seconds) from exc
        except openai.APIConnectionError as exc:
            self._log_failure(model=model, start=start, exc=exc)
            raise LlmConnectionError(api_base=self._api_base) from exc
        except openai.RateLimitError as exc:
            self._log_failure(model=model, start=start, exc=exc)
            raise LlmRateLimitError() from exc
        except openai.NotFoundError as exc:
            self._log_failure(model=model, start=start, exc=exc)
            raise LlmModelNotFoundError(model=model) from exc
        except openai.APIStatusError as exc:
            self._log_failure(model=model, start=start, exc=exc)
            if self._is_parameter_conflict_error(exc):
                raise LlmParameterConflictError() from exc
            message = f"LLM API request failed with status code {exc.status_code}."
            if exc.status_code in (401, 403):
                message = (
                    f"{message} Check API key synchronization between "
                    "SKG_LLM_API_KEY and LITELLM_MASTER_KEY."
                )
            raise LlmApiError(status_code=exc.status_code, message=message) from exc
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            self._log_failure(model=model, start=start, exc=exc)
            raise LlmResponseParseError(
                "Failed to parse LLM response payload from LiteLLM/OpenAI SDK."
            ) from exc

    def health_check(self) -> bool:
        try:
            response = httpx.get(
                f"{self._api_base}/health",
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=5.0,
            )
            return response.status_code == 200
        except Exception:
            return False

    def _log_failure(self, *, model: str, start: int, exc: Exception) -> None:
        self._logger.error(
            "llm_completion_failed",
            extra=build_event_extra(
                event="llm_completion_failed",
                status="failed",
                model=model,
                latency_ms=self._latency_ms(start),
                error_class=type(exc).__name__,
                error_message=str(exc),
            ),
        )

    def _extract_content(self, response: Any) -> str:
        content = response.choices[0].message.content
        if content is None:
            return ""
        if not isinstance(content, str):
            raise TypeError("Response message content must be a string or None.")
        return content

    def _extract_usage(self, response: Any) -> LlmUsage:
        usage = response.usage
        return LlmUsage(
            prompt_tokens=int(usage.prompt_tokens),
            completion_tokens=int(usage.completion_tokens),
            total_tokens=int(usage.total_tokens),
        )

    def _extract_finish_reason(self, response: Any) -> str | None:
        finish_reason = response.choices[0].finish_reason
        if finish_reason is None:
            return None
        if not isinstance(finish_reason, str):
            raise TypeError("Response finish_reason must be a string or None.")
        return finish_reason

    def _extract_model(self, response: Any, *, fallback_model: str) -> str:
        model = getattr(response, "model", None)
        if model is None:
            return fallback_model
        if not isinstance(model, str):
            raise TypeError("Response model must be a string.")
        return model

    def _latency_ms(self, start_ns: int) -> int:
        return int((time.perf_counter_ns() - start_ns) / 1_000_000)

    def _is_parameter_conflict_error(self, exc: openai.APIStatusError) -> bool:
        if exc.status_code != 400:
            return False

        response_text = ""
        if getattr(exc, "response", None) is not None:
            response_text = str(getattr(exc.response, "text", "")).lower()

        body_text = str(getattr(exc, "body", "")).lower()
        combined = f"{response_text} {body_text}"
        return "response_format" in combined and "structured_outputs" in combined
