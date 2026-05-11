"""Stage 5 affiliation extraction workflow orchestration."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ValidationError

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.contracts.models.raw_response_doc import RawResponseDocument
from skg_pipeline.infrastructure.base_clients.llm.errors import (
    LlmApiError,
    LlmConfigError,
    LlmConnectionError,
    LlmContextExceededError,
    LlmModelNotFoundError,
    LlmParameterConflictError,
    LlmResponseParseError,
    LlmTimeoutError,
    LlmRateLimitError,
)
from skg_pipeline.infrastructure.base_clients.llm.port import LlmPort
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger, scoped_log_context
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.raw_response_repository import RawResponseRepository
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.errors import (
    AffiliationExtractionFailedError,
    ContractMappingError,
    MissingPage1MarkdownError,
    NormalizationError,
    PromptRenderingError,
    StorageDownloadError,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.worker import (
    AffiliationExtractionWorker,
)

logger = get_logger(__name__)

# === PESSM Error Classification Constants ===
# Tuples used by _classify_error() to determine TRANSIENT vs TERMINAL.

_TRANSIENT_INFRA_EXC: tuple[type[Exception], ...] = (
    LlmConnectionError,
    LlmTimeoutError,
    LlmRateLimitError,
)

_TERMINAL_INFRA_EXC: tuple[type[Exception], ...] = (
    LlmModelNotFoundError,
    LlmParameterConflictError,
    LlmConfigError,
    LlmContextExceededError,
)

_TERMINAL_MODULE_EXC: tuple[type[Exception], ...] = (
    MissingPage1MarkdownError,
    PromptRenderingError,
    ContractMappingError,
)


def _classify_error(
    exc: Exception,
    *,
    existing_failure: dict[str, Any] | None = None,
    max_attempts: int = 3,
) -> tuple[str, int, str]:
    """Classify a worker exception as TRANSIENT or TERMINAL.

    Per PESSM-02 §3.5.3, the workflow classifies worker exceptions to
    populate the PESSM control plane (``module_completion``,
    ``module_failures``).

    Args:
        exc: The exception raised during paper processing.
        existing_failure: The ``module_failures.<module>`` dict from the
            prior run (if any), used to compute the current attempt count.
        max_attempts: Maximum number of attempts before a TRANSIENT error
            auto-upgrades to TERMINAL.

    Returns:
        Tuple of (error_type, attempt_count, error_code) where:
        - error_type is ``"TRANSIENT"`` or ``"TERMINAL"``
        - attempt_count is the 1-based attempt number
        - error_code is the stable failure key for ``module_failures``
    """
    current_attempt = (
        (existing_failure.get("attempt_count", 0) + 1)
        if existing_failure
        else 1
    )

    # Resolve error_code: prefer class attribute, fall back to
    # CamelCase → UPPER_SNAKE for unknown exceptions.
    error_code = getattr(exc, "error_code", None)
    if error_code is None:
        raw_name = type(exc).__name__
        error_code = "".join(
            "_" + c if c.isupper() and i > 0 else c
            for i, c in enumerate(raw_name)
        ).upper().replace("__", "_")

    # === EXPLICIT TERMINAL ===
    if isinstance(exc, _TERMINAL_MODULE_EXC + _TERMINAL_INFRA_EXC):
        return "TERMINAL", current_attempt, error_code

    # AffiliationExtractionFailedError: context-dependent
    if isinstance(exc, AffiliationExtractionFailedError):
        if exc.retry_count >= max_attempts or current_attempt >= max_attempts:
            return "TERMINAL", current_attempt, error_code
        return "TRANSIENT", current_attempt, error_code

    # === EXPLICIT TRANSIENT (with per-class overrides) ===

    # NormalizationError: best-effort, never auto-upgrade
    if isinstance(exc, NormalizationError):
        return "TRANSIENT", current_attempt, error_code

    # StorageDownloadError: error_code determines immediate classification
    if isinstance(exc, StorageDownloadError):
        if exc.error_code in ("STORAGE_FILE_NOT_FOUND", "STORAGE_PERMISSION_DENIED"):
            return "TERMINAL", current_attempt, exc.error_code
        if current_attempt >= max_attempts:
            return "TERMINAL", current_attempt, error_code
        return "TRANSIENT", current_attempt, error_code

    # Generic TRANSIENT infrastructure exceptions (auto-upgrade)
    if isinstance(exc, _TRANSIENT_INFRA_EXC):
        if current_attempt >= max_attempts:
            return "TERMINAL", current_attempt, error_code
        return "TRANSIENT", current_attempt, error_code

    # === CONTEXT-DEPENDENT ===

    # LlmApiError: depends on HTTP status code
    if isinstance(exc, LlmApiError):
        if exc.status_code in (429, 500, 502, 503, 504):
            # Server-side errors → TRANSIENT (auto-upgrade)
            if current_attempt >= max_attempts:
                return "TERMINAL", current_attempt, error_code
            return "TRANSIENT", current_attempt, error_code
        # Client-side errors (400, 401, 403, 404) → TERMINAL
        error_code = f"LLM_HTTP_{exc.status_code}"
        return "TERMINAL", current_attempt, error_code

    # LlmResponseParseError: corrupted response → TRANSIENT (fix may recover)
    if isinstance(exc, LlmResponseParseError):
        if current_attempt >= max_attempts:
            return "TERMINAL", current_attempt, "LLM_RESPONSE_CORRUPTED"
        return "TRANSIENT", current_attempt, "LLM_RESPONSE_CORRUPTED"

    # Pydantic ValidationError from contract mapping → TERMINAL
    if isinstance(exc, ValidationError):
        return "TERMINAL", current_attempt, "CONTRACT_VALIDATION_FAILED"

    # === UNKNOWN → conservative: TERMINAL ===
    return "TERMINAL", current_attempt, error_code


class AffiliationExtractionWorkflow(BaseWorkflow):
    """Coordinate projection reads, worker extraction, and persistence writes."""

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        paper_repo: PaperRepository,
        raw_repo: RawResponseRepository,
        llm: LlmPort,
        storage: Any,
        shutdown: ShutdownCoordinator | None = None,
    ) -> None:
        self.runtime_config = runtime_config
        self.paper_repo = paper_repo
        self.raw_repo = raw_repo
        self.llm = llm
        self.storage = storage
        if self.storage is None:
            raise ValueError(
                "ObjectStoragePort is required for markdown download. "
                "Verify storage configuration in runtime config."
            )
        self.shutdown = shutdown

    def _shutdown_requested(self) -> bool:
        """Check if a cooperative shutdown has been requested."""
        return self.shutdown is not None and self.shutdown.is_shutdown_requested()

    @staticmethod
    def _merge_config_defaults(
        defaults: Mapping[str, Any],
        overrides: Mapping[str, Any],
    ) -> dict[str, Any]:
        merged: dict[str, Any] = dict(defaults)
        for key, value in overrides.items():
            base_value = merged.get(key)
            if isinstance(base_value, Mapping) and isinstance(value, Mapping):
                merged[key] = AffiliationExtractionWorkflow._merge_config_defaults(
                    base_value, value
                )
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
        """Build the MongoDB query filter for affiliation_extraction.

        Design rationale:
        - MongoDB $ne matches documents where the field does NOT exist.
          This means legacy papers (no module_completion key) are automatically
          included — no $or / $exists fallback needed.
        - TERMINAL papers are isolated by TWO mechanisms (defense-in-depth):
          (1) module_completion=True -> $ne: True excludes them.
          (2) module_failures.error_type=TERMINAL -> $ne: TERMINAL also excludes.
        - REPROCESS relies on the engine having already reset module_completion
          and cleared module_failures for all in-scope papers before dispatch.
        """
        base_filter: dict[str, Any] = {
            "audit.job_id": job_id,
            "artifacts.markdown": {"$exists": True},
        }

        if execution_mode in (ExecutionMode.RUN, ExecutionMode.CONTINUE):
            base_filter["governance.module_completion.affiliation_extraction"] = {"$ne": True}
            base_filter["governance.module_failures.affiliation_extraction.error_type"] = {"$ne": "TERMINAL"}
        elif execution_mode == ExecutionMode.REPROCESS:
            pass  # No completion filter -- engine resets control plane before dispatch
        else:
            raise ValueError(f"Unknown execution mode: {execution_mode}")

        return base_filter

    @staticmethod
    def _response_id(*, job_id: str | None, paper_id: str) -> str:
        job_token = str(job_id or "unknown_job")
        paper_hash8 = hashlib.sha1(paper_id.encode("utf-8")).hexdigest()[:8]  # noqa: S324
        return f"affiliation_extraction_{job_token}_{paper_hash8}"

    def _download_p1_markdown(self, uri: str | None, paper_id: str) -> str:
        """Download and decode page-1 markdown from object storage.

        Args:
            uri: Storage URI (e.g., ``gdrive://folder/key``).
            paper_id: Paper identifier for error logging.

        Returns:
            Decoded markdown text as UTF-8 string.

        Raises:
            MissingPage1MarkdownError: URI missing, empty, invalid scheme,
                content empty, or decode failure.
            StorageDownloadError: Network error, file not found, or permission denied.
        """
        if not isinstance(uri, str):
            raise MissingPage1MarkdownError(
                "Page-1 markdown URI is missing or not a string.",
                paper_id=paper_id,
                error_code="MISSING_MARKDOWN",
            )

        stripped = uri.strip()
        if not stripped:
            raise MissingPage1MarkdownError(
                "Page-1 markdown URI is empty.",
                paper_id=paper_id,
                error_code="STORAGE_URI_INVALID",
            )

        if not (stripped.startswith("gdrive://") or stripped.startswith("file://")):
            raise MissingPage1MarkdownError(
                f"Invalid storage URI scheme: {stripped[:50]}... (expected gdrive:// or file://)",
                paper_id=paper_id,
                error_code="STORAGE_URI_INVALID",
            )

        try:
            raw_bytes = self.storage.download_by_uri(uri=stripped)
        except Exception as exc:
            error_message = str(exc).lower()
            if "not found" in error_message or "404" in error_message:
                raise StorageDownloadError(
                    stripped,
                    detail="File not found in storage.",
                    paper_id=paper_id,
                    error_code="STORAGE_FILE_NOT_FOUND",
                ) from exc
            if "permission" in error_message or "403" in error_message:
                raise StorageDownloadError(
                    stripped,
                    detail="Permission denied.",
                    paper_id=paper_id,
                    error_code="STORAGE_PERMISSION_DENIED",
                ) from exc
            raise StorageDownloadError(
                stripped,
                detail=str(exc),
                paper_id=paper_id,
                error_code="STORAGE_DOWNLOAD_FAILED",
            ) from exc

        if not raw_bytes:
            raise MissingPage1MarkdownError(
                "Downloaded markdown content is empty (0 bytes).",
                paper_id=paper_id,
                error_code="STORAGE_CONTENT_EMPTY",
            )

        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MissingPage1MarkdownError(
                "Downloaded content is not valid UTF-8.",
                paper_id=paper_id,
                error_code="STORAGE_CONTENT_CORRUPTED",
            ) from exc

    def execute(
        self,
        job_id: str | None,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        runtime_defaults = self._materialize_stage_defaults(
            self.runtime_config.stages.semantic.affiliation_extraction
        )
        effective_config = self._merge_config_defaults(runtime_defaults, config or {})
        mode = resolve_execution_mode(effective_config)

        # Short-circuit if module is disabled by configuration.
        # This avoids any MongoDB queries and LLM worker setup.
        if not effective_config.get("enabled", False):
            with scoped_log_context(
                pipeline_run_id=run_id,
                stage="semantic_extraction",
                module_name="affiliation_extraction",
                job_id=job_id,
            ):
                logger.info(
                    "affiliation_extraction skipped (disabled by config).",
                    extra=build_event_extra(
                        event="stage5_affiliation_extraction_workflow_skipped",
                        status="skipped",
                        reason="disabled_by_config",
                        execution_mode=mode.value,
                    ),
                )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": "Skipped: affiliation_extraction is disabled by configuration.",
            }

        # Validate early: model_name must be non-empty so errors surface
        # BEFORE any paper processing begins (not mid-batch).
        model_name = str(effective_config.get("model_name", "qwen3.6-27b"))
        if not model_name:
            raise ValueError(
                "model_name is required for affiliation_extraction. "
                "Set it in runtime config under "
                "stages.semantic.affiliation_extraction.model_name."
            )

        query_filter = self._build_query_filter(job_id=job_id, execution_mode=mode)

        worker = AffiliationExtractionWorker(
            llm=self.llm,
            model_name=model_name,
            max_retries=int(effective_config.get("max_retries", 1)),
            max_attempts=int(effective_config.get("max_attempts", 3)),
            use_guided_decoding=bool(effective_config.get("use_guided_decoding", False)),
            enable_thinking=bool(effective_config.get("enable_thinking", False)),
        )

        projection_fields = [
            "paper_id",
            "artifacts.markdown.metadata.parsed_parts.p1",
            "affiliations.extracted_affiliations",
            "governance.module_completion.affiliation_extraction",
            "governance.module_failures.affiliation_extraction",
        ]
        projected_papers = list(
            self.paper_repo.find_projections(
                query_filter=query_filter,
                fields=projection_fields,
                batch_size=int(effective_config.get("batch_size", 100)),
            )
        )
        workers = max(1, int(effective_config.get("workers", 1)))
        concurrency_batch_size = max(1, int(effective_config.get("concurrency_batch_size", 25)))

        module_context = {
            "pipeline_run_id": run_id,
            "stage": "semantic_extraction",
            "module_name": "affiliation_extraction",
            "job_id": job_id,
        }
        with scoped_log_context(**module_context):
            logger.info(
                "affiliation_extraction run started.",
                extra=build_event_extra(
                    event="stage5_affiliation_extraction_workflow_started",
                    status="started",
                    execution_mode=mode.value,
                    papers_total=len(projected_papers),
                    workers=workers,
                    concurrency_batch_size=concurrency_batch_size,
                ),
            )

        processed_count = 0
        failed_count = 0

        max_attempts_val = int(effective_config.get("max_attempts", 3))

        def _process_paper(paper: Mapping[str, Any]) -> dict[str, Any]:
            paper_id = str(paper.get("paper_id") or "")

            # Extract prior failure info for PESSM classification
            prior_failure = (
                paper.get("governance", {})
                .get("module_failures", {})
                .get("affiliation_extraction")
            )
            prior_attempts = prior_failure.get("attempt_count", 0) if prior_failure else 0

            p1_uri = (
                paper.get("artifacts", {})
                .get("markdown", {})
                .get("metadata", {})
                .get("parsed_parts", {})
                .get("p1")
            )

            extracted_data: dict[str, Any] = {}
            raw_payload: dict[str, Any]
            error_details: str | None = None
            is_success = False
            module_completion = False
            module_failures: dict[str, Any] | None = None
            failure_classified = False
            try:
                # Download actual markdown content from object storage via URI
                p1_markdown = self._download_p1_markdown(p1_uri, paper_id)

                extracted_data, raw_payload = worker.extract(
                    p1_markdown,
                    paper_id=paper_id,
                    run_id=run_id,
                    attempt_count=prior_attempts,
                )
                is_success = bool(raw_payload.get("validation_passed", False))
                if is_success:
                    module_completion = True
                    module_failures = None
                    failure_classified = True
                else:
                    # Worker returned but validation did NOT pass
                    # (should not happen in normal flow — worker raises exception)
                    # Apply auto-upgrade: if attempts exhausted, classify as TERMINAL
                    current_attempt = prior_attempts + 1
                    if current_attempt >= max_attempts_val:
                        error_type = "TERMINAL"
                        module_completion = True
                    else:
                        error_type = "TRANSIENT"
                        module_completion = False
                    module_failures = {
                        "error_type": error_type,
                        "error_code": "EXTRACTION_FAILED",
                        "attempt_count": current_attempt,
                    }
                    failure_classified = True
            except Exception as exc:
                error_details = f"{type(exc).__name__}: {exc}"
                raw_payload = {"validation_passed": False, "model": None}
                with scoped_log_context(**module_context, paper_id=paper_id):
                    logger.warning(
                        "affiliation_extraction paper processing failed.",
                        extra=build_event_extra(
                            event="stage5_affiliation_extraction_paper_failed",
                            status="failed",
                            paper_id=paper_id,
                            error_class=type(exc).__name__,
                            error_message=str(exc),
                            error_details=error_details,
                        ),
                    )

                error_type, attempt_count, error_code = _classify_error(
                    exc,
                    existing_failure=prior_failure,
                    max_attempts=max_attempts_val,
                )
                failure_classified = True

                if error_type == "TRANSIENT":
                    module_completion = False
                    module_failures = {
                        "error_type": "TRANSIENT",
                        "error_code": error_code,
                        "attempt_count": attempt_count,
                    }
                else:  # TERMINAL
                    module_completion = True
                    module_failures = {
                        "error_type": "TERMINAL",
                        "error_code": error_code,
                        "attempt_count": attempt_count,
                    }

            return {
                "paper_id": paper_id,
                "is_success": is_success,
                "extracted_data": extracted_data,
                "raw_payload": raw_payload,
                "error_details": error_details,
                "prior_attempts": prior_attempts,
                "module_completion": module_completion,
                "module_failures": module_failures,
                "failure_classified": failure_classified,
            }

        total_items = len(projected_papers)
        interrupted = False
        for batch_start in range(0, total_items, concurrency_batch_size):
            if self._shutdown_requested():
                interrupted = True
                with scoped_log_context(**module_context):
                    logger.warning(
                        "affiliation_extraction batch loop interrupted by shutdown request.",
                        extra=build_event_extra(
                            event="stage5_affiliation_extraction_workflow_interrupted",
                            status="interrupted",
                            execution_mode=mode.value,
                            processed_count=processed_count,
                            failed_count=failed_count,
                            batch_start=batch_start,
                            papers_total=total_items,
                        ),
                    )
                break
            batch_end = min(batch_start + concurrency_batch_size, total_items)
            batch = projected_papers[batch_start:batch_end]
            raw_buffer: list[RawResponseDocument] = []
            patch_buffer: list[dict[str, Any]] = []
            batch_failure_classes: Counter[str] = Counter()

            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_process_paper, paper) for paper in batch]
                for future in as_completed(futures):
                    result = future.result()
                    paper_id = result["paper_id"]
                    is_success = bool(result["is_success"])
                    extracted_data = dict(result["extracted_data"])
                    raw_payload = dict(result["raw_payload"])
                    error_details = result["error_details"]
                    module_completion = bool(result.get("module_completion", False))
                    module_failures = result.get("module_failures")

                    if is_success:
                        processed_count += 1
                    else:
                        failed_count += 1
                        error_details = str(error_details or "UnknownFailure")
                        failure_class = error_details.split(":", maxsplit=1)[0].strip()
                        batch_failure_classes[failure_class or "UnknownFailure"] += 1

                    response_id = self._response_id(job_id=job_id, paper_id=paper_id)
                    raw_doc = RawResponseDocument(
                        _id=response_id,
                        job_id=str(job_id or ""),
                        run_id=run_id,
                        source_type="llm",
                        source_name=str(
                            raw_payload.get("model") or effective_config.get("model_name", "")
                        ),
                        request_payload={
                            "model_name": str(effective_config.get("model_name", "qwen3.6-27b")),
                            "max_retries": int(effective_config.get("max_retries", 1)),
                            "use_guided_decoding": bool(
                                effective_config.get("use_guided_decoding", False)
                            ),
                            "enable_thinking": bool(
                                effective_config.get("enable_thinking", False)
                            ),
                            "execution_mode": mode.value,
                        },
                        response_payload=raw_payload,
                        is_success=is_success,
                        error_details=error_details,
                    )
                    raw_buffer.append(raw_doc)

                    blocks: dict[str, Any] = {
                        "affiliations.extraction_completed_at": datetime.now(UTC).isoformat(),
                        "affiliations.extraction_model": str(
                            raw_payload.get("model") or effective_config.get("model_name", "")
                        ),
                        "affiliations.raw_references.affiliation_extraction": response_id,
                        "governance.module_completion.affiliation_extraction": (
                            module_completion
                        ),
                    }
                    if module_failures:
                        blocks[
                            "governance.module_failures.affiliation_extraction.error_type"
                        ] = module_failures["error_type"]
                        blocks[
                            "governance.module_failures.affiliation_extraction.error_code"
                        ] = module_failures["error_code"]
                        blocks[
                            "governance.module_failures.affiliation_extraction.attempt_count"
                        ] = module_failures["attempt_count"]
                    if extracted_data:
                        blocks["affiliations.extraction_audit"] = extracted_data["extraction_audit"]
                        blocks["affiliations.extracted_affiliations"] = extracted_data[
                            "extracted_affiliations"
                        ]
                        blocks["affiliations.extracted_authors"] = extracted_data["extracted_authors"]

                    patch_buffer.append({"paper_id": paper_id, "blocks": blocks})

            if raw_buffer:
                self.raw_repo.insert_responses(raw_buffer)
            if patch_buffer:
                self.paper_repo.bulk_patch_blocks(patch_buffer)

            with scoped_log_context(**module_context):
                logger.info(
                    "affiliation_extraction batch completed.",
                    extra=build_event_extra(
                        event="stage5_affiliation_extraction_batch_completed",
                        status="completed",
                        batch_start=batch_start,
                        batch_end=batch_end,
                        batch_size=len(batch),
                        workers=workers,
                        processed_count=processed_count,
                        failed_count=failed_count,
                        batch_failure_classes=dict(batch_failure_classes),
                    ),
                )

        if interrupted:
            message = (
                "Interrupted affiliation_extraction after cooperative shutdown: "
                f"processed={processed_count}, failed={failed_count}"
            )
            with scoped_log_context(**module_context):
                logger.warning(
                    message,
                    extra=build_event_extra(
                        event="stage5_affiliation_extraction_workflow_interrupted",
                        status="interrupted",
                        execution_mode=mode.value,
                        processed_count=processed_count,
                        failed_count=failed_count,
                        papers_total=len(projected_papers),
                        workers=workers,
                        concurrency_batch_size=concurrency_batch_size,
                    ),
                )
            result: dict[str, Any] = {
                "processed_count": processed_count,
                "failed_count": failed_count,
                "message": message,
                "interrupted": True,
            }
            if self.shutdown is not None:
                result["shutdown_reason"] = self.shutdown.reason
            return result

        message = (
            "Completed affiliation_extraction: "
            f"processed={processed_count}, failed={failed_count}"
        )
        with scoped_log_context(**module_context):
            logger.info(
                message,
                extra=build_event_extra(
                    event="stage5_affiliation_extraction_workflow_completed",
                    status="completed",
                    execution_mode=mode.value,
                    processed_count=processed_count,
                    failed_count=failed_count,
                    papers_total=len(projected_papers),
                    workers=workers,
                    concurrency_batch_size=concurrency_batch_size,
                ),
            )
        return {
            "processed_count": processed_count,
            "failed_count": failed_count,
            "message": message,
        }
