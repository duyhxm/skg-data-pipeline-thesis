"""PDF download workflow orchestration glue for Stage 4."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.loader import resolve_gdrive_storage_config
from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.contracts.models.paper_blocks.governance import (
    FailureType,
    PaperModuleFailure,
)
from skg_pipeline.contracts.models.raw_response_doc import RawResponseDocument
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.raw_response_repository import (
    RawResponseRepository,
)
from skg_pipeline.infrastructure.storage.adapters.gdrive import (
    GoogleDriveObjectStorageAdapter,
)
from skg_pipeline.infrastructure.storage.adapters.local import LocalObjectStorageAdapter
from skg_pipeline.infrastructure.storage.ports.object_storage import ObjectStoragePort
from skg_pipeline.modules.stage4_artifact_processing.pdf_download import PDFClient, PDFDownloader
from skg_pipeline.modules.stage4_artifact_processing.pdf_download.errors import (
    OpenReviewPdfFetchError,
    PdfContentValidationError,
    PdfDownloadHttpError,
    PdfDownloadTimeoutError,
    PdfSourceUrlMissingError,
    PdfStorageUploadError,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_download.openreview_pdf_client import (
    OpenReviewAccountCredentials,
    OpenReviewPdfClientPool,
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
        "timestamp": int(__import__("time").time() * 1000),
    }
    try:
        with _DEBUG_LOG_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except Exception:
        pass


class PdfDownloadWorkflow(BaseWorkflow):
    """Coordinate projected reads, PDF worker execution, and persistence."""

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        paper_repo: PaperRepository,
        raw_repo: RawResponseRepository,
        storage: ObjectStoragePort | None = None,
    ) -> None:
        self.runtime_config = runtime_config
        self.paper_repo = paper_repo
        self.raw_repo = raw_repo
        self.storage = storage or self._build_storage_adapter()

    @staticmethod
    def _merge_config_defaults(
        defaults: Mapping[str, Any],
        overrides: Mapping[str, Any],
    ) -> dict[str, Any]:
        merged: dict[str, Any] = dict(defaults)
        for key, value in overrides.items():
            base_value = merged.get(key)
            if isinstance(base_value, Mapping) and isinstance(value, Mapping):
                merged[key] = PdfDownloadWorkflow._merge_config_defaults(base_value, value)
                continue
            merged[key] = value
        return merged

    @staticmethod
    def _materialize_stage_defaults(stage_payload: Any) -> dict[str, Any]:
        if isinstance(stage_payload, BaseModel):
            return stage_payload.model_dump(exclude_none=True)
        model_dump = getattr(stage_payload, "model_dump", None)
        if callable(model_dump):
            dumped = model_dump(exclude_none=True)
            if isinstance(dumped, Mapping):
                return dict(dumped)
        if isinstance(stage_payload, Mapping):
            return dict(stage_payload)
        return {}

    @staticmethod
    def _build_query_filter(
        *,
        job_id: str | None,
        execution_mode: ExecutionMode,
    ) -> dict[str, Any]:
        # QC-failed papers excluded in ALL modes.
        base_filter: dict[str, Any] = {
            "audit.job_id": job_id,
            "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
        }

        if execution_mode == ExecutionMode.REPROCESS:
            return base_filter

        # RUN / CONTINUE — PESSM-only selection (PESSM-00 §4.3)
        return {
            **base_filter,
            "governance.module_completion.pdf_download": {"$ne": True},
            "governance.module_failures.pdf_download.error_type": {"$ne": "TERMINAL"},
        }

    @staticmethod
    def _projection_to_worker_payload(paper: Mapping[str, Any]) -> dict[str, Any]:
        def _safe_dict(d: Mapping[str, Any], key: str) -> dict[str, Any]:
            val = d.get(key)
            if isinstance(val, dict):
                return cast("dict[str, Any]", val)
            return {}

        core = _safe_dict(paper, "core")
        venue = _safe_dict(core, "venue")
        source = _safe_dict(paper, "source")
        openreview = _safe_dict(source, "openreview")
        arxiv = _safe_dict(source, "arxiv")
        return {
            "paper_id": str(paper.get("paper_id") or ""),
            "primary_source": core.get("primary_source"),
            "venue_name": venue.get("name"),
            "venue_track": venue.get("track"),
            "publication_year": core.get("publication_year"),
            "openreview_id": openreview.get("openreview_id"),
            "openreview_pdf_url": openreview.get("pdf_url"),
            "arxiv_pdf_url": arxiv.get("pdf_url"),
        }

    @staticmethod
    def _response_id(*, source_name: str, job_id: str | None, paper_id: str) -> str:
        job_token = str(job_id or "unknown_job")
        hash_suffix = hashlib.sha1(paper_id.encode("utf-8")).hexdigest()[:8]
        return f"{source_name}_pdf_download_{job_token}_{hash_suffix}"

    @staticmethod
    def _materialize_openreview_accounts(effective_config: Mapping[str, Any]) -> list[OpenReviewAccountCredentials]:
        raw_accounts = effective_config.get("openreview_accounts")
        if not isinstance(raw_accounts, list):
            return []

        accounts: list[OpenReviewAccountCredentials] = []
        for index, raw_account in enumerate(raw_accounts):
            if not isinstance(raw_account, Mapping):
                continue
            username = str(raw_account.get("username") or "").strip()
            password = str(raw_account.get("password") or "").strip()
            alias = str(raw_account.get("alias") or f"openreview_{index + 1}").strip()
            if not username or not password:
                continue
            accounts.append(
                OpenReviewAccountCredentials(
                    username=username,
                    password=password,
                    alias=alias or f"openreview_{index + 1}",
                )
            )
        return accounts

    @staticmethod
    def _is_retryable_failure(
        *,
        error_details: str | None,
        exception_status: int | None,
        retryable_status_codes: set[int],
    ) -> bool:
        if isinstance(exception_status, int) and exception_status in retryable_status_codes:
            return True

        message = (error_details or "").lower()
        if not message:
            return False

        non_retryable_tokens = ("invalid username", "invalid password", "status': 401", "status': 403")
        if any(token in message for token in non_retryable_tokens):
            return False

        retryable_tokens = (
            "timeout",
            "timed out",
            "connection reset",
            "temporarily unavailable",
            "too many requests",
            "status': 429",
            "status': 500",
            "status': 502",
            "status': 503",
            "status': 504",
        )
        return any(token in message for token in retryable_tokens)

    @staticmethod
    def _extract_openreview_status_and_retry_after(
        *,
        error_details: str | None,
    ) -> tuple[int | None, float | None]:
        message = error_details or ""
        if not message:
            return None, None

        status_match = re.search(r"'status':\s*(\d+)", message)
        parsed_status = int(status_match.group(1)) if status_match else None

        reset_match = re.search(r"'resetTime':\s*'([^']+)'", message)
        if not reset_match:
            return parsed_status, None

        reset_raw = reset_match.group(1).strip()
        try:
            reset_at = datetime.fromisoformat(reset_raw.replace("Z", "+00:00"))
        except ValueError:
            return parsed_status, None

        retry_after_seconds = max(
            0.0,
            (reset_at.astimezone(UTC) - datetime.now(UTC)).total_seconds(),
        )
        return parsed_status, retry_after_seconds

    @staticmethod
    def _is_transient_account_init_block(error_details: str | None) -> bool:
        message = (error_details or "").lower()
        if not message:
            return False
        return (
            "shared client initialization temporarily blocked" in message
            and "ratelimiterror" in message
            and "status': 429" in message
        )

    @staticmethod
    def _classify_error(
        exception: Exception,
        *,
        attempt_count: int,
        max_requeue_attempts: int,
    ) -> tuple[Literal["transient", "terminal"], str]:
        """Classify worker exception as TRANSIENT or TERMINAL.

        Maps exception type to error classification per the error taxonomy
        defined in design spec §10.2. Respects retry budget for budget-based
        escalation of otherwise-transient errors.

        Args:
            exception: The exception raised by the worker.
            attempt_count: Number of attempts already made for this paper.
            max_requeue_attempts: Maximum requeue attempts before escalation.

        Returns:
            Tuple of (classification, error_code).
        """
        budget_exhausted = attempt_count >= max_requeue_attempts

        if isinstance(exception, PdfSourceUrlMissingError):
            return ("terminal", "PDF_SOURCE_MISSING")

        if isinstance(exception, OpenReviewPdfFetchError):
            if budget_exhausted:
                return ("terminal", "OR_SDK_FETCH_FAILED")
            return ("transient", "OR_SDK_FETCH_FAILED")

        if isinstance(exception, PdfDownloadHttpError):
            status = getattr(exception, "status_code", 0) or 0
            retryable_codes = {429, 500, 502, 503, 504}
            if status in retryable_codes:
                if budget_exhausted:
                    return ("terminal", "PDF_HTTP_RETRYABLE")
                return ("transient", "PDF_HTTP_RETRYABLE")
            return ("terminal", "PDF_HTTP_FATAL")

        if isinstance(exception, PdfDownloadTimeoutError):
            if budget_exhausted:
                return ("terminal", "PDF_TIMEOUT")
            return ("transient", "PDF_TIMEOUT")

        if isinstance(exception, PdfContentValidationError):
            return ("terminal", "PDF_CONTENT_INVALID")

        if isinstance(exception, PdfStorageUploadError):
            if budget_exhausted:
                return ("terminal", "PDF_STORAGE_UPLOAD")
            return ("transient", "PDF_STORAGE_UPLOAD")

        return ("terminal", "PDF_UNKNOWN_ERROR")

    @staticmethod
    def _patch_control_plane(
        paper_id: str,
        status: Literal["success", "transient", "terminal"],
        error_details: dict | None = None,
    ) -> dict[str, Any]:
        """Build per-paper control-plane patch for bulk_patch_blocks.

        Returns dot-notation keys to avoid wiping sibling module entries
        in governance.module_completion and governance.module_failures.

        - success: module_completion=True (no failure entry)
        - transient: module_completion=False, module_failures={TRANSIENT, ...}
        - terminal: module_completion=True, module_failures={TERMINAL, ...}

        Args:
            paper_id: Paper identifier (for metadata only, not used in keys).
            status: Outcome classification.
            error_details: Optional dict with error_code, message, attempt_count.

        Returns:
            Flat dict with dot-notation keys for bulk_patch_blocks.
        """
        patch: dict[str, Any] = {}

        if status == "success":
            patch["governance.module_completion.pdf_download"] = True
        elif status == "transient":
            patch["governance.module_completion.pdf_download"] = False
            details = error_details or {}
            failure = PaperModuleFailure(
                error_type=FailureType.TRANSIENT,
                error_code=str(details.get("error_code", "UNKNOWN")),
                message=details.get("message") or "",
                failed_at=datetime.now(UTC),
                attempt_count=max(1, int(details.get("attempt_count", 1))),
            )
            patch["governance.module_failures.pdf_download"] = failure.model_dump()
        elif status == "terminal":
            patch["governance.module_completion.pdf_download"] = True
            details = error_details or {}
            failure = PaperModuleFailure(
                error_type=FailureType.TERMINAL,
                error_code=str(details.get("error_code", "UNKNOWN")),
                message=details.get("message") or "",
                failed_at=datetime.now(UTC),
                attempt_count=max(1, int(details.get("attempt_count", 1))),
            )
            patch["governance.module_failures.pdf_download"] = failure.model_dump()

        return patch

    def _build_storage_adapter(self) -> ObjectStoragePort:
        if self.runtime_config.storage.backend == "gdrive":
            gdrive_cfg = resolve_gdrive_storage_config(
                self.runtime_config.storage,
                runtime_config=self.runtime_config,
            )
            return GoogleDriveObjectStorageAdapter(
                oauth_client_secret_path=gdrive_cfg.oauth_client_secret_path,
                folder_id=gdrive_cfg.folder_id,
                token_path=gdrive_cfg.token_path,
                allow_interactive_auth=gdrive_cfg.allow_interactive_auth,
            )
        return LocalObjectStorageAdapter(base_dir=self.runtime_config.storage.local.root_dir)

    def execute(
        self,
        job_id: str | None,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        runtime_defaults = self._materialize_stage_defaults(
            self.runtime_config.stages.artifact.pdf_download
        )
        effective_config = self._merge_config_defaults(runtime_defaults, config or {})
        mode = resolve_execution_mode(effective_config)

        # Module toggle — short-circuit before any DB/API/Worker calls
        if not effective_config.get("enabled", True):
            skip_context = {
                "pipeline_run_id": run_id,
                "stage": "artifact_processing",
                "module_name": "pdf_download",
                "job_id": job_id,
            }
            with scoped_log_context(**skip_context):
                logger.info(
                    "pdf_download skipped (disabled by config).",
                    extra=build_event_extra(
                        event="stage4_pdf_download_workflow_skipped",
                        status="skipped",
                        reason="disabled_by_config",
                        execution_mode=mode.value,
                    ),
                )
            return {"processed_count": 0, "failed_count": 0, "message": "pdf_download disabled by config"}

        query_filter = self._build_query_filter(job_id=job_id, execution_mode=mode)
        sdk_enabled = bool(effective_config.get("openreview_sdk_enabled", True))
        workers = int(effective_config.get("workers", 1))
        openreview_accounts = self._materialize_openreview_accounts(effective_config)
        # region agent log
        _debug_emit(
            run_id=run_id,
            hypothesis_id="H1_CONFIG_LOAD",
            location="pdf_flow.py:execute:account_load",
            message="Stage4 OpenReview account config loaded",
            data={
                "sdk_enabled": sdk_enabled,
                "workers": workers,
                "accounts_count": len(openreview_accounts),
                "account_aliases": [account.alias for account in openreview_accounts],
                "account_usernames": [account.username for account in openreview_accounts],
            },
        )
        # endregion
        or_client_pool: OpenReviewPdfClientPool | None = None
        if sdk_enabled:
            if not openreview_accounts:
                raise ValueError(
                    "OPENREVIEW_ACCOUNTS_JSON must define at least one account when "
                    "openreview_sdk_enabled=true."
                )
            connect_timeout = float(
                effective_config.get("request", {}).get("connect_timeout_seconds", 3.0)
            )
            read_timeout = float(
                effective_config.get("request", {}).get("read_timeout_seconds", 30.0)
            )
            or_client_pool = OpenReviewPdfClientPool(
                accounts=openreview_accounts,
                workers=workers,
                max_retries=int(effective_config.get("openreview_sdk_max_retries", 1)),
                retry_backoff_seconds=float(
                    effective_config.get("openreview_sdk_retry_backoff_seconds", 0.8)
                ),
                connect_timeout_seconds=connect_timeout,
                read_timeout_seconds=read_timeout,
            )

        projection_fields = [
            "paper_id",
            "core.primary_source",
            "core.venue.name",
            "core.venue.track",
            "core.publication_year",
            "source.openreview.openreview_id",
            "source.openreview.pdf_url",
            "source.arxiv.pdf_url",
            "governance.module_completion.pdf_download",
            "governance.module_failures.pdf_download",
        ]
        projected_cursor = self.paper_repo.find_projections(
            query_filter=query_filter,
            fields=projection_fields,
            batch_size=int(effective_config.get("batch_size", 100)),
        )
        projected_papers = list(projected_cursor)
        papers_total = len(projected_papers)
        concurrency_batch_size = int(effective_config.get("concurrency_batch_size", 25))
        module_context = {
            "pipeline_run_id": run_id,
            "stage": "artifact_processing",
            "module_name": "pdf_download",
            "job_id": job_id,
        }
        with scoped_log_context(**module_context):
            logger.info(
                "pdf_download run started.",
                extra=build_event_extra(
                    event="stage4_pdf_download_started",
                    status="started",
                    papers_total=papers_total,
                    execution_mode=mode.value,
                    batch_size=int(effective_config.get("batch_size", 100)),
                    workers=workers,
                    submitted_count=0,
                    completed_count=0,
                ),
            )
        if not projected_papers:
            message = "Completed pdf_download: processed=0, failed=0"
            with scoped_log_context(**module_context):
                logger.info(
                    message,
                    extra=build_event_extra(
                        event="stage4_pdf_download_completed",
                        status="completed",
                        processed_count=0,
                        failed_count=0,
                        papers_total=0,
                        workers=workers,
                        submitted_count=0,
                        completed_count=0,
                    ),
                )
            return {"processed_count": 0, "failed_count": 0, "message": message}

        worker_kwargs: dict[str, Any] = {
            "storage": self.storage,
            "split_pdf": bool(effective_config.get("split_pdf", True)),
            "storage_path_template": str(effective_config.get("storage_path_template", "")),
            "connect_timeout_seconds": float(
                effective_config.get("request", {}).get("connect_timeout_seconds", 3.0)
            ),
            "read_timeout_seconds": float(
                effective_config.get("request", {}).get("read_timeout_seconds", 30.0)
            ),
        }

        processed_count = 0
        failed_count = 0
        failure_reasons: Counter[str] = Counter()
        degraded_split_count = 0
        max_retries = int(effective_config.get("retry", {}).get("max_retries", 0))
        requeue_max_attempts = int(effective_config.get("openreview_requeue_max_attempts", 2))
        connect_timeout = float(
            effective_config.get("request", {}).get("connect_timeout_seconds", 3.0)
        )
        read_timeout = float(effective_config.get("request", {}).get("read_timeout_seconds", 30.0))

        def _process_single_paper(
            *,
            index: int,
            batch_index: int,
            submitted_count: int,
            paper: Mapping[str, Any],
            attempt_index: int,
        ) -> dict[str, Any]:
            projection = self._projection_to_worker_payload(paper)
            projection["database_name"] = self.runtime_config.mongodb.database
            paper_id = str(projection.get("paper_id") or "")
            source_name = "unknown"
            transport_payload: dict[str, Any] = {}
            is_success = False
            error_details: str | None = None
            error_classification: Literal["transient", "terminal"] | None = None
            error_code: str | None = None
            http_status_code: int | None = None
            artifact_payload: dict[str, Any] | None = None
            source_candidate = (
                "openreview"
                if projection.get("openreview_pdf_url")
                else ("arxiv" if projection.get("arxiv_pdf_url") else "none")
            )

            with scoped_log_context(**module_context, paper_id=paper_id):
                logger.info(
                    "pdf_download processing paper %s/%s (paper_id=%s).",
                    index,
                    papers_total,
                    paper_id,
                    extra=build_event_extra(
                        event="stage4_pdf_download_paper_started",
                        status="started",
                        paper_index=index,
                        papers_total=papers_total,
                        source_candidate=source_candidate,
                        workers=workers,
                        batch_index=batch_index,
                        submitted_count=submitted_count,
                        attempt_index=attempt_index,
                    ),
                )
                try:
                    worker = PDFDownloader(
                        client=PDFClient(
                            retry_config=self.runtime_config.stages.artifact.pdf_download.retry
                        ),
                        openreview_pdf_client=or_client_pool,
                        **worker_kwargs,
                    )
                    artifact_ref, transport_payload = worker.process_paper(projection)
                    source_name = str(transport_payload.get("source_name") or "unknown")
                    artifact_payload = artifact_ref.model_dump(mode="json")
                    is_success = True
                    logger.info(
                        "pdf_download completed paper %s/%s (paper_id=%s).",
                        index,
                        papers_total,
                        paper_id,
                        extra=build_event_extra(
                            event="stage4_pdf_download_fetch_completed",
                            status="completed",
                            paper_index=index,
                            papers_total=papers_total,
                            source_name=source_name,
                            split_mode=transport_payload.get("split_mode"),
                            retry_count=transport_payload.get("retry_count"),
                            content_length=transport_payload.get("content_length"),
                            workers=workers,
                            batch_index=batch_index,
                            submitted_count=submitted_count,
                            attempt_index=attempt_index,
                            account_alias=transport_payload.get("account_alias"),
                        ),
                    )
                except Exception as exc:
                    source_name = source_candidate if source_candidate != "none" else "unknown"
                    error_details = f"{type(exc).__name__}: {exc}"
                    exception_status = getattr(exc, "status_code", None)
                    error_classification, error_code = self._classify_error(
                        exception=exc,
                        attempt_count=attempt_index + 1,
                        max_requeue_attempts=requeue_max_attempts,
                    )
                    logger.warning(
                        "pdf_download failed paper %s/%s (paper_id=%s).",
                        index,
                        papers_total,
                        paper_id,
                        extra=build_event_extra(
                            event="stage4_pdf_download_paper_failed",
                            status="failed",
                            paper_index=index,
                            papers_total=papers_total,
                            source_name=source_name,
                            error_class=type(exc).__name__,
                            error_message=str(exc),
                            error_details=error_details,
                            http_status_code=exception_status
                            if isinstance(exception_status, int)
                            else None,
                            workers=workers,
                            batch_index=batch_index,
                            submitted_count=submitted_count,
                            attempt_index=attempt_index,
                        ),
                    )
                    # region agent log
                    _debug_emit(
                        run_id=run_id,
                        hypothesis_id="H4_WORKER_FAIL_PATH",
                        location="pdf_flow.py:_process_single_paper:except",
                        message="Paper processing failed before persistence",
                        data={
                            "paper_id": paper_id,
                            "index": index,
                            "attempt_index": attempt_index,
                            "source_candidate": source_candidate,
                            "error_class": type(exc).__name__,
                            "error_message": str(exc),
                            "exception_status": exception_status
                            if isinstance(exception_status, int)
                            else None,
                        },
                    )
                    # endregion

            http_status_raw = transport_payload.get("http_status_code")
            if isinstance(http_status_raw, int):
                http_status_code = http_status_raw

            return {
                "paper_id": paper_id,
                "source_name": source_name,
                "transport_payload": transport_payload,
                "is_success": is_success,
                "error_details": error_details,
                "http_status_code": http_status_code,
                "artifact_payload": artifact_payload,
                "degraded_split": transport_payload.get("split_mode") == "degraded",
                "failure_reason": None if is_success else (error_details or "").split(":", maxsplit=1)[0],
                "error_classification": error_classification,
                "error_code": error_code,
                "attempt_index": attempt_index,
                "retry_after_seconds": None,
            }

        total_items = len(projected_papers)
        for batch_start in range(0, total_items, concurrency_batch_size):
            batch_end = min(batch_start + concurrency_batch_size, total_items)
            batch_index = (batch_start // concurrency_batch_size) + 1
            batch = projected_papers[batch_start:batch_end]
            raw_response_buffer: list[RawResponseDocument] = []
            patch_payload_buffer: list[dict[str, Any]] = []
            entries_to_process: list[dict[str, Any]] = [
                {
                    "paper": paper,
                    "index": batch_start + offset + 1,
                    "attempt_index": 0,
                }
                for offset, paper in enumerate(batch)
            ]

            while entries_to_process:
                next_entries: list[dict[str, Any]] = []
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = {
                        executor.submit(
                            _process_single_paper,
                            index=entry["index"],
                            batch_index=batch_index,
                            submitted_count=batch_end,
                            paper=entry["paper"],
                            attempt_index=entry["attempt_index"],
                        ): entry
                        for entry in entries_to_process
                    }
                    for future in as_completed(futures):
                        entry = futures[future]
                        result = future.result()
                        parsed_status, retry_after_seconds = self._extract_openreview_status_and_retry_after(
                            error_details=result.get("error_details"),
                        )
                        if isinstance(parsed_status, int):
                            result["http_status_code"] = parsed_status
                        result["retry_after_seconds"] = retry_after_seconds
                        attempts_used = int(entry["attempt_index"]) + 1
                        has_regular_attempt_budget = attempts_used < requeue_max_attempts
                        has_blocked_init_grace_budget = (
                            attempts_used == requeue_max_attempts
                            and self._is_transient_account_init_block(
                                result.get("error_details")
                            )
                            and isinstance(retry_after_seconds, (float, int))
                            and float(retry_after_seconds) > 0
                        )
                        should_requeue = (
                            result.get("error_classification") == "transient"
                            and (has_regular_attempt_budget or has_blocked_init_grace_budget)
                        )
                        if should_requeue:
                            not_before_ts = time.time()
                            if isinstance(retry_after_seconds, (float, int)):
                                not_before_ts = max(not_before_ts, time.time() + float(retry_after_seconds))
                            # region agent log
                            _debug_emit(
                                run_id=run_id,
                                hypothesis_id="H5_REQUEUE_POLICY",
                                location="pdf_flow.py:batch_loop:requeue",
                                message="Paper requeued due to retryable failure",
                                data={
                                    "paper_id": result.get("paper_id"),
                                    "attempt_index": entry["attempt_index"],
                                    "next_attempt_index": int(entry["attempt_index"]) + 1,
                                    "error_details": result.get("error_details"),
                                    "http_status_code": result.get("http_status_code"),
                                    "retry_after_seconds": retry_after_seconds,
                                    "not_before_ts": not_before_ts,
                                },
                            )
                            # endregion
                            next_entries.append(
                                {
                                    "paper": entry["paper"],
                                    "index": entry["index"],
                                    "attempt_index": int(entry["attempt_index"]) + 1,
                                    "not_before_ts": not_before_ts,
                                }
                            )
                            continue

                        if result["is_success"]:
                            processed_count += 1
                            if result["degraded_split"]:
                                degraded_split_count += 1
                        else:
                            failed_count += 1
                            failure_reason = result["failure_reason"]
                            if isinstance(failure_reason, str) and failure_reason:
                                failure_reasons[failure_reason] += 1

                        response_id = self._response_id(
                            source_name=str(result["source_name"]),
                            job_id=job_id,
                            paper_id=str(result["paper_id"]),
                        )
                        raw_response = RawResponseDocument(
                            _id=response_id,
                            job_id=str(job_id or ""),
                            run_id=run_id,
                            source_type="api",
                            source_name=str(result["source_name"]),
                            request_payload={
                                "url_host": result["transport_payload"].get("url_host"),
                                "url_path": result["transport_payload"].get("url_path"),
                                "acquisition_method": result["transport_payload"].get(
                                    "acquisition_method"
                                ),
                                "connect_timeout_seconds": connect_timeout,
                                "read_timeout_seconds": read_timeout,
                                "max_retries": max_retries,
                                "attempt_index": result.get("attempt_index"),
                            },
                            response_payload=result["transport_payload"] or None,
                            is_success=bool(result["is_success"]),
                            http_status_code=(
                                result["http_status_code"]
                                if isinstance(result["http_status_code"], int)
                                else None
                            ),
                            error_details=(
                                str(result["error_details"])
                                if isinstance(result["error_details"], str)
                                else None
                            ),
                        )
                        raw_response_buffer.append(raw_response)
                        # region agent log
                        _debug_emit(
                            run_id=run_id,
                            hypothesis_id="H3_FINAL_OUTCOME",
                            location="pdf_flow.py:batch_loop:finalize",
                            message="Paper finalized after retries",
                            data={
                                "paper_id": result.get("paper_id"),
                                "is_success": result.get("is_success"),
                                "attempt_index": result.get("attempt_index"),
                                "source_name": result.get("source_name"),
                                "acquisition_method": result["transport_payload"].get(
                                    "acquisition_method"
                                ),
                                "account_alias": result["transport_payload"].get("account_alias"),
                                "worker_slot": result["transport_payload"].get("worker_slot"),
                                "error_details": result.get("error_details"),
                            },
                        )
                        # endregion

                        blocks: dict[str, Any] = {
                            "artifacts.raw_references.pdf_download": response_id
                        }
                        if isinstance(result["artifact_payload"], dict):
                            blocks["artifacts.pdf"] = result["artifact_payload"]

                        # PESSM control-plane patches (dot-notation, no sibling wipe)
                        if result["is_success"]:
                            cp_patch = self._patch_control_plane(
                                paper_id=str(result["paper_id"]), status="success",
                            )
                        elif result.get("error_classification") == "terminal":
                            cp_patch = self._patch_control_plane(
                                paper_id=str(result["paper_id"]), status="terminal",
                                error_details={
                                    "error_code": result.get("error_code", "UNKNOWN"),
                                    "message": result.get("error_details"),
                                    "attempt_count": result.get("attempt_index", 0),
                                },
                            )
                        elif result.get("error_classification") == "transient":
                            cp_patch = self._patch_control_plane(
                                paper_id=str(result["paper_id"]), status="transient",
                                error_details={
                                    "error_code": result.get("error_code", "UNKNOWN"),
                                    "message": result.get("error_details"),
                                    "attempt_count": result.get("attempt_index", 0),
                                },
                            )
                        else:
                            cp_patch = {}

                        blocks.update(cp_patch)

                        patch_payload_buffer.append(
                            {"paper_id": str(result["paper_id"]), "blocks": blocks}
                        )
                entries_to_process = next_entries
                if entries_to_process:
                    now_ts = time.time()
                    earliest_not_before = min(
                        float(entry.get("not_before_ts", now_ts)) for entry in entries_to_process
                    )
                    sleep_seconds = max(0.0, earliest_not_before - now_ts)
                    if sleep_seconds > 0:
                        # region agent log
                        _debug_emit(
                            run_id=run_id,
                            hypothesis_id="H5_REQUEUE_POLICY",
                            location="pdf_flow.py:batch_loop:cooldown_wait",
                            message="Waiting for retry window before requeue submission",
                            data={
                                "sleep_seconds": round(sleep_seconds, 3),
                                "pending_entries": len(entries_to_process),
                            },
                        )
                        # endregion
                        time.sleep(sleep_seconds)

            if raw_response_buffer:
                self.raw_repo.insert_responses(cast("list[BaseModel]", raw_response_buffer))
            if patch_payload_buffer:
                self.paper_repo.bulk_patch_blocks(patch_payload_buffer)

        message = f"Completed pdf_download: processed={processed_count}, failed={failed_count}"
        failure_breakdown = dict(failure_reasons)
        with scoped_log_context(**module_context):
            logger.info(
                message,
                extra=build_event_extra(
                    event="stage4_pdf_download_completed",
                    status="completed",
                    processed_count=processed_count,
                    failed_count=failed_count,
                    papers_total=papers_total,
                    workers=workers,
                    submitted_count=papers_total,
                    completed_count=processed_count + failed_count,
                    failure_breakdown=failure_breakdown or None,
                ),
            )
            logger.info(
                "pdf_download warning impact summary generated.",
                extra=build_event_extra(
                    event="stage4_pdf_download_warning_summary",
                    status="completed",
                    degraded_split_count=degraded_split_count,
                    failed_count=failed_count,
                    papers_total=papers_total,
                    workers=workers,
                    submitted_count=papers_total,
                    completed_count=processed_count + failed_count,
                ),
            )
        return {
            "processed_count": processed_count,
            "failed_count": failed_count,
            "message": message,
        }
