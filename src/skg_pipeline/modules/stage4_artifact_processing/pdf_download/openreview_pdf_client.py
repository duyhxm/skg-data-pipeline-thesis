"""OpenReview SDK client for PDF acquisition with v1->v2 fallback."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from collections.abc import Callable
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Any

import openreview

from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_download.errors import (
    OpenReviewPdfFetchError,
)

logger = get_logger(__name__)
_DEBUG_LOG_PATH = Path(
    "/home/duyhxm/01-projects/graduation-thesis/skg-data-pipeline/.cursor/debug-7884eb.log"
)


def _debug_emit(
    *,
    run_id: str,
    hypothesis_id: str,
    location: str,
    message: str,
    data: dict[str, Any],
) -> None:
    payload = {
        "sessionId": "7884eb",
        "runId": run_id,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
    }
    try:
        with _DEBUG_LOG_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except Exception:
        pass


@dataclass(frozen=True)
class OpenReviewAccountCredentials:
    """Normalized OpenReview account credentials for SDK client initialization."""

    username: str
    password: str
    alias: str


class OpenReviewPdfClient:
    """Acquire PDF bytes from OpenReview SDK using v1-first fallback strategy."""

    def __init__(
        self,
        *,
        username: str,
        password: str,
        max_retries: int = 1,
        retry_backoff_seconds: float = 0.8,
        connect_timeout_seconds: float = 3.0,
        read_timeout_seconds: float = 30.0,
    ) -> None:
        self._max_retries = max(0, int(max_retries))
        self._retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self._connect_timeout_seconds = max(0.1, float(connect_timeout_seconds))
        self._read_timeout_seconds = max(0.1, float(read_timeout_seconds))
        self._client_v1 = openreview.Client(
            baseurl="https://api.openreview.net",
            username=username,
            password=password,
        )
        self._client_v2 = openreview.api.OpenReviewClient(
            baseurl="https://api2.openreview.net",
            username=username,
            password=password,
        )
        self._install_default_timeout(self._client_v1.session.request)
        self._install_default_timeout(self._client_v2.session.request)
        self._last_response_payload: dict[str, Any] = {}
        self._payload_lock = threading.Lock()

    def _install_default_timeout(self, request_fn: Callable[..., Any]) -> None:
        timeout_tuple = (self._connect_timeout_seconds, self._read_timeout_seconds)

        @wraps(request_fn)
        def _request_with_timeout(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("timeout", timeout_tuple)
            return request_fn(*args, **kwargs)

        owner = getattr(request_fn, "__self__", None)
        if owner is not None:
            owner.request = _request_with_timeout

    @property
    def last_response_payload(self) -> dict[str, Any]:
        """Most recent SDK acquisition telemetry payload."""
        with self._payload_lock:
            return dict(self._last_response_payload)

    def get_pdf_bytes(self, *, openreview_id: str) -> bytes:
        """Fetch PDF bytes via v1 first, then v2 fallback on final v1 failure."""
        with scoped_log_context(
            stage="stage4_artifact_processing",
            module_name="pdf_download",
            acquisition_method="openreview_sdk",
            openreview_id=openreview_id,
        ):
            v1_error: Exception | None = None
            for attempt in range(self._max_retries + 1):
                logger.info(
                    "OpenReview SDK PDF fetch attempt started.",
                    extra=build_event_extra(
                        event="stage4_pdf_download_sdk_fetch_started",
                        status="started",
                        client_used="v1",
                        attempt=attempt + 1,
                        max_attempts=self._max_retries + 1,
                        openreview_id=openreview_id,
                    ),
                )
                started_at = time.perf_counter()
                try:
                    pdf_bytes = self._client_v1.get_pdf(openreview_id)
                    latency_ms = int((time.perf_counter() - started_at) * 1000)
                    self._validate_pdf_bytes(pdf_bytes=pdf_bytes, client_used="v1")
                    self._set_payload(
                        client_used="v1",
                        latency_ms=latency_ms,
                        pdf_size_bytes=len(pdf_bytes),
                        retries_used=attempt,
                    )
                    logger.info(
                        "OpenReview SDK PDF fetch completed.",
                        extra=build_event_extra(
                            event="stage4_pdf_download_sdk_fetch_completed",
                            status="completed",
                            client_used="v1",
                            latency_ms=latency_ms,
                            pdf_size_bytes=len(pdf_bytes),
                            retries_used=attempt,
                            openreview_id=openreview_id,
                        ),
                    )
                    return pdf_bytes
                except Exception as exc:
                    # region agent log
                    _debug_emit(
                        run_id="stage4_pdf_download",
                        hypothesis_id="H2_SDK_V1_FAILURE",
                        location="openreview_pdf_client.py:get_pdf_bytes:v1_except",
                        message="OpenReview SDK v1 fetch failed",
                        data={
                            "openreview_id": openreview_id,
                            "attempt": attempt + 1,
                            "max_attempts": self._max_retries + 1,
                            "error_class": type(exc).__name__,
                            "error_message": str(exc),
                            "status_code": getattr(exc, "status_code", None),
                        },
                    )
                    # endregion
                    v1_error = exc
                    if attempt < self._max_retries:
                        delay_seconds = self._retry_backoff_seconds * (attempt + 1)
                        if delay_seconds > 0:
                            time.sleep(delay_seconds)
                        continue

            logger.warning(
                "OpenReview SDK v1 failed, falling back to v2.",
                extra=build_event_extra(
                    event="stage4_pdf_download_sdk_v1_failed_fallback_v2",
                    status="warning",
                    openreview_id=openreview_id,
                    retries_used=self._max_retries,
                    error_class=type(v1_error).__name__ if v1_error else None,
                    error_message=str(v1_error) if v1_error else None,
                ),
            )

            logger.info(
                "OpenReview SDK PDF fetch attempt started.",
                extra=build_event_extra(
                    event="stage4_pdf_download_sdk_fetch_started",
                    status="started",
                    client_used="v2",
                    attempt=1,
                    max_attempts=1,
                    openreview_id=openreview_id,
                ),
            )
            started_at = time.perf_counter()
            try:
                pdf_bytes = self._client_v2.get_pdf(openreview_id)
                latency_ms = int((time.perf_counter() - started_at) * 1000)
                self._validate_pdf_bytes(pdf_bytes=pdf_bytes, client_used="v2")
                self._set_payload(
                    client_used="v2",
                    latency_ms=latency_ms,
                    pdf_size_bytes=len(pdf_bytes),
                    retries_used=self._max_retries,
                )
                logger.info(
                    "OpenReview SDK PDF fetch completed.",
                    extra=build_event_extra(
                        event="stage4_pdf_download_sdk_fetch_completed",
                        status="completed",
                        client_used="v2",
                        latency_ms=latency_ms,
                        pdf_size_bytes=len(pdf_bytes),
                        retries_used=self._max_retries,
                        openreview_id=openreview_id,
                    ),
                )
                return pdf_bytes
            except Exception as v2_error:
                # region agent log
                _debug_emit(
                    run_id="stage4_pdf_download",
                    hypothesis_id="H2_SDK_V2_FAILURE",
                    location="openreview_pdf_client.py:get_pdf_bytes:v2_except",
                    message="OpenReview SDK v2 fetch failed after v1 fallback",
                    data={
                        "openreview_id": openreview_id,
                        "v1_error_class": type(v1_error).__name__ if v1_error else None,
                        "v1_error_message": str(v1_error) if v1_error else None,
                        "v2_error_class": type(v2_error).__name__,
                        "v2_error_message": str(v2_error),
                        "v2_status_code": getattr(v2_error, "status_code", None),
                    },
                )
                # endregion
                logger.error(
                    "OpenReview SDK PDF fetch failed on both clients.",
                    extra=build_event_extra(
                        event="stage4_pdf_download_sdk_fetch_failed",
                        status="failed",
                        openreview_id=openreview_id,
                        retries_used=self._max_retries,
                        v1_error_class=type(v1_error).__name__ if v1_error else None,
                        v1_error_message=str(v1_error) if v1_error else None,
                        v2_error_class=type(v2_error).__name__,
                        v2_error_message=str(v2_error),
                    ),
                )
                raise OpenReviewPdfFetchError(
                    f"OpenReview SDK PDF acquisition failed for openreview_id='{openreview_id}'."
                ) from v2_error

    @staticmethod
    def _validate_pdf_bytes(*, pdf_bytes: bytes, client_used: str) -> None:
        if not pdf_bytes:
            raise OpenReviewPdfFetchError(
                f"OpenReview SDK returned empty PDF payload from {client_used} client."
            )

    def _set_payload(
        self,
        *,
        client_used: str,
        latency_ms: int,
        pdf_size_bytes: int,
        retries_used: int,
    ) -> None:
        payload = {
            "acquisition_method": "openreview_sdk",
            "client_used": client_used,
            "latency_ms": int(latency_ms),
            "pdf_size_bytes": int(pdf_size_bytes),
            "retries_used": int(retries_used),
        }
        with self._payload_lock:
            self._last_response_payload = payload


class OpenReviewPdfClientPool:
    """Shared SDK client pool with one session per account."""

    def __init__(
        self,
        *,
        accounts: list[OpenReviewAccountCredentials],
        workers: int,
        max_retries: int = 1,
        retry_backoff_seconds: float = 0.8,
        connect_timeout_seconds: float = 3.0,
        read_timeout_seconds: float = 30.0,
    ) -> None:
        if not accounts:
            raise ValueError("accounts must be non-empty.")
        if workers <= 0:
            raise ValueError("workers must be >= 1.")

        self._accounts = list(accounts)
        self._workers = int(workers)
        self._max_retries = int(max_retries)
        self._retry_backoff_seconds = float(retry_backoff_seconds)
        self._connect_timeout_seconds = float(connect_timeout_seconds)
        self._read_timeout_seconds = float(read_timeout_seconds)

        self._thread_local = threading.local()
        self._slot_lock = threading.Lock()
        self._next_slot = 0
        self._clients_by_account_idx: dict[int, OpenReviewPdfClient] = {}
        self._account_locks: dict[int, threading.Lock] = {}
        self._account_init_cooldown_until_ts: dict[int, float] = {}
        self._last_payload: dict[str, Any] = {}
        self._payload_lock = threading.Lock()

    def get_pdf_bytes(self, *, openreview_id: str) -> bytes:
        worker_slot = self._ensure_worker_slot()
        account_idx = worker_slot % len(self._accounts)
        account = self._accounts[account_idx]
        client = self._client_for_account_idx(account_idx)
        account_lock = self._account_locks.setdefault(account_idx, threading.Lock())

        with account_lock:
            pdf_bytes = client.get_pdf_bytes(openreview_id=openreview_id)
        payload = client.last_response_payload
        payload["account_alias"] = account.alias
        payload["worker_slot"] = worker_slot
        payload["account_index"] = account_idx
        with self._payload_lock:
            self._last_payload = dict(payload)
        return pdf_bytes

    @property
    def last_response_payload(self) -> dict[str, Any]:
        with self._payload_lock:
            return dict(self._last_payload)

    def _ensure_worker_slot(self) -> int:
        existing_slot = getattr(self._thread_local, "worker_slot", None)
        if isinstance(existing_slot, int):
            return existing_slot

        with self._slot_lock:
            assigned_slot = self._next_slot % self._workers
            self._next_slot += 1
            self._thread_local.worker_slot = assigned_slot
            return assigned_slot

    def _client_for_account_idx(self, account_idx: int) -> OpenReviewPdfClient:
        existing_client = self._clients_by_account_idx.get(account_idx)
        if existing_client is not None:
            return existing_client

        with self._slot_lock:
            existing_client = self._clients_by_account_idx.get(account_idx)
            if existing_client is not None:
                return existing_client

            cooldown_until_ts = float(self._account_init_cooldown_until_ts.get(account_idx, 0.0))
            now_ts = time.time()
            if cooldown_until_ts > now_ts:
                remaining_seconds = round(cooldown_until_ts - now_ts, 3)
                reset_utc = datetime.fromtimestamp(cooldown_until_ts, tz=UTC).isoformat()
                raise RuntimeError(
                    "OpenReview shared client initialization temporarily blocked: "
                    "{'name': 'RateLimitError', "
                    f"'message': 'temporarily blocked for account index={account_idx}, "
                    f"retry in {remaining_seconds} seconds', "
                    "'status': 429, "
                    f"'details': {{'resetTime': '{reset_utc}'}}}}"
                )

            account = self._accounts[account_idx]
            try:
                client = OpenReviewPdfClient(
                    username=account.username,
                    password=account.password,
                    max_retries=self._max_retries,
                    retry_backoff_seconds=self._retry_backoff_seconds,
                    connect_timeout_seconds=self._connect_timeout_seconds,
                    read_timeout_seconds=self._read_timeout_seconds,
                )
            except Exception as exc:
                cooldown_seconds = self._extract_retry_after_seconds(str(exc)) or 30.0
                self._account_init_cooldown_until_ts[account_idx] = time.time() + cooldown_seconds
                # region agent log
                _debug_emit(
                    run_id="stage4_pdf_download",
                    hypothesis_id="H6_CLIENT_INIT_FAILURE",
                    location="openreview_pdf_client.py:_initialize_account_clients",
                    message="Shared client initialization failed for account",
                    data={
                        "account_index": account_idx,
                        "account_alias": account.alias,
                        "error_class": type(exc).__name__,
                        "error_message": str(exc),
                        "cooldown_seconds": cooldown_seconds,
                    },
                )
                # endregion
                raise
            self._clients_by_account_idx[account_idx] = client
            self._account_locks.setdefault(account_idx, threading.Lock())
            self._account_init_cooldown_until_ts.pop(account_idx, None)
            # region agent log
            _debug_emit(
                run_id="stage4_pdf_download",
                hypothesis_id="H3_POOL_ASSIGNMENT",
                location="openreview_pdf_client.py:_initialize_account_clients",
                message="Initialized shared client for account index",
                data={
                    "account_index": account_idx,
                    "account_alias": account.alias,
                    "username": account.username,
                    "accounts_total": len(self._accounts),
                    "workers_total": self._workers,
                },
            )
            # endregion
            return client

    @staticmethod
    def _extract_retry_after_seconds(error_message: str) -> float | None:
        reset_match = re.search(r"'resetTime':\s*'([^']+)'", error_message)
        if reset_match:
            reset_raw = reset_match.group(1).strip()
            try:
                reset_at = datetime.fromisoformat(reset_raw.replace("Z", "+00:00"))
                now_utc = datetime.now(UTC)
                return max(0.0, (reset_at.astimezone(UTC) - now_utc).total_seconds())
            except Exception:
                pass
        retry_match = re.search(r"try again in\s+(\d+)\s+seconds", error_message.lower())
        if retry_match:
            return max(0.0, float(retry_match.group(1)))
        return None
