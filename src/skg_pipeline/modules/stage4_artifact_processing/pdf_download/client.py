"""HTTP client for downloading PDF bytes with bounded retries."""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import urlparse

import requests
from requests import Response
from requests.exceptions import RequestException, Timeout

from skg_pipeline.config.models import PdfDownloadRetryConfig
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger
from skg_pipeline.modules.stage4_artifact_processing.pdf_download.errors import (
    PdfContentValidationError,
    PdfDownloadHttpError,
    PdfDownloadTimeoutError,
)

logger = get_logger(__name__)


class PDFClient:
    """Download PDF bytes and expose normalized transport telemetry."""

    def __init__(
        self,
        *,
        retry_config: PdfDownloadRetryConfig | None = None,
        session: requests.Session | None = None,
        sleep_fn: Any | None = None,
    ) -> None:
        self._retry_config = retry_config or PdfDownloadRetryConfig()
        self._session = session or requests.Session()
        self._sleep_fn = sleep_fn or time.sleep
        self._last_response_payload: dict[str, Any] = {}

    @property
    def last_response_payload(self) -> dict[str, Any]:
        """Most recent transport telemetry payload."""
        return dict(self._last_response_payload)

    def download_bytes(
        self,
        *,
        url: str,
        connect_timeout_seconds: float,
        read_timeout_seconds: float,
    ) -> bytes:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            raise PdfDownloadHttpError(
                f"Unsupported URL scheme for PDF download: {parsed.scheme!r}.",
                status_code=None,
            )

        max_retries = self._retry_config.max_retries
        retryable_statuses = set(self._retry_config.retry_on_status_codes)

        for attempt in range(max_retries + 1):
            started_at = time.perf_counter()
            try:
                logger.info(
                    "PDF fetch attempt started.",
                    extra=build_event_extra(
                        event="stage4_pdf_download_fetch_started",
                        status="started",
                        attempt=attempt + 1,
                        max_attempts=max_retries + 1,
                        url_host=parsed.netloc,
                    ),
                )
                response = self._session.get(
                    url,
                    timeout=(connect_timeout_seconds, read_timeout_seconds),
                )
                latency_ms = int((time.perf_counter() - started_at) * 1000)
                status_code = response.status_code
                if status_code in retryable_statuses and attempt < max_retries:
                    logger.warning(
                        "PDF fetch retry scheduled for retryable status.",
                        extra=build_event_extra(
                            event="stage4_pdf_download_retrying",
                            status="retrying",
                            attempt=attempt + 1,
                            max_attempts=max_retries + 1,
                            http_status_code=status_code,
                            url_host=parsed.netloc,
                        ),
                    )
                    self._sleep_backoff(attempt)
                    continue
                if status_code >= 400:
                    self._set_last_payload(
                        response=response,
                        retry_count=attempt,
                        latency_ms=latency_ms,
                        url=url,
                    )
                    raise PdfDownloadHttpError(
                        f"HTTP error while downloading PDF. status_code={status_code}.",
                        status_code=status_code,
                    )
                content = response.content
                self._validate_pdf_payload(response=response, content=content)
                self._set_last_payload(
                    response=response,
                    retry_count=attempt,
                    latency_ms=latency_ms,
                    url=url,
                )
                return content
            except Timeout as exc:
                if attempt < max_retries:
                    logger.warning(
                        "PDF fetch retry scheduled after timeout.",
                        extra=build_event_extra(
                            event="stage4_pdf_download_retrying",
                            status="retrying",
                            attempt=attempt + 1,
                            max_attempts=max_retries + 1,
                            error_class="Timeout",
                            url_host=parsed.netloc,
                        ),
                    )
                    self._sleep_backoff(attempt)
                    continue
                raise PdfDownloadTimeoutError(
                    f"Timeout while downloading PDF from url='{url}'."
                ) from exc
            except RequestException as exc:
                if attempt < max_retries:
                    logger.warning(
                        "PDF fetch retry scheduled after transport error.",
                        extra=build_event_extra(
                            event="stage4_pdf_download_retrying",
                            status="retrying",
                            attempt=attempt + 1,
                            max_attempts=max_retries + 1,
                            error_class=type(exc).__name__,
                            url_host=parsed.netloc,
                        ),
                    )
                    self._sleep_backoff(attempt)
                    continue
                raise PdfDownloadHttpError(
                    f"Transport error while downloading PDF from url='{url}'.",
                    status_code=None,
                ) from exc

        raise PdfDownloadHttpError(
            f"Retry budget exhausted while downloading PDF from url='{url}'.",
            status_code=None,
        )

    def _sleep_backoff(self, attempt: int) -> None:
        delay = self._retry_config.initial_delay_seconds * (
            self._retry_config.backoff_factor**attempt
        )
        if self._retry_config.max_delay_seconds > 0:
            delay = min(delay, self._retry_config.max_delay_seconds)
        if delay > 0:
            self._sleep_fn(delay)

    def _validate_pdf_payload(self, *, response: Response, content: bytes) -> None:
        if not content:
            raise PdfContentValidationError("Downloaded PDF payload is empty.")
        content_type = str(response.headers.get("Content-Type") or "").lower()
        if content_type and "pdf" not in content_type:
            raise PdfContentValidationError(
                f"Unexpected content type for PDF download: {content_type!r}."
            )

    def _set_last_payload(
        self,
        *,
        response: Response,
        retry_count: int,
        latency_ms: int,
        url: str,
    ) -> None:
        parsed = urlparse(url)
        raw_content_length = response.headers.get("Content-Length")
        try:
            header_content_length = (
                int(raw_content_length) if raw_content_length is not None else None
            )
        except (TypeError, ValueError):
            header_content_length = None

        self._last_response_payload = {
            "http_status_code": response.status_code,
            "content_type": response.headers.get("Content-Type"),
            "content_length": header_content_length
            if header_content_length is not None
            else len(response.content),
            "latency_ms": latency_ms,
            "retry_count": retry_count,
            "url_host": parsed.netloc,
            "url_path": parsed.path,
        }
