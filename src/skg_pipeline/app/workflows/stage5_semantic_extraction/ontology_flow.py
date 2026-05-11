"""Stage 5 ontology extraction workflow orchestration.

Per design spec §6.1–§6.7 and pipeline-engine.md §9:
- String-based error classification using error_code frozensets
- Adaptive input: prefer core.abstract, fallback to p1 markdown via storage
- Per-paper control-plane writes with TRANSIENT/TERMINAL classification
- Two raw response docs per paper (extract + audit)
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Any, cast

from pydantic import BaseModel

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.contracts.models.raw_response_doc import RawResponseDocument
from skg_pipeline.infrastructure.base_clients.llm.port import LlmPort
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger, scoped_log_context
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.raw_response_repository import RawResponseRepository
from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.errors import (
    MissingContentError,
    StorageDownloadError,
)
from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.worker import (
    OntologyExtractionWorker,
)

logger = get_logger(__name__)

# === String-based Error Classification Constants (per design spec §7.7.1) ===
# Error codes that are always TRANSIENT (auto-upgrade at max_attempts)
_TRANSIENT_CODES: frozenset[str] = frozenset({
    "STORAGE_DOWNLOAD_FAILED",
    "LLM_CONNECTION_REFUSED", "LLM_TIMEOUT", "LLM_RATE_LIMITED",
    "LLM_HTTP_429", "LLM_HTTP_500", "LLM_HTTP_502", "LLM_HTTP_503", "LLM_HTTP_504",
    "LLM_EMPTY_RESPONSE", "LLM_RESPONSE_CORRUPTED",
    "AUDIT_JSON_UNPARSEABLE", "EXTRACT_JSON_UNPARSEABLE",
})

# Error codes that are always TERMINAL
_TERMINAL_CODES: frozenset[str] = frozenset({
    "MISSING_CONTENT", "STORAGE_URI_INVALID", "STORAGE_CONTENT_EMPTY",
    "STORAGE_CONTENT_CORRUPTED", "STORAGE_FILE_NOT_FOUND", "STORAGE_PERMISSION_DENIED",
    "PROMPT_RENDER_FAILED", "CONTRACT_MAPPING_FAILED",
    "LLM_MODEL_NOT_FOUND", "LLM_CONFIG_ERROR", "LLM_CONTEXT_EXCEEDED",
    "NO_LLM_RESPONSE", "AUDIT_CORRECTED_KG_MISSING", "CORRECTED_KG_NOT_PARSEABLE",
})


class OntologyExtractionWorkflow(BaseWorkflow):
    """Coordinate projection reads, adaptive input resolution, worker extraction,
    and persistence writes for ontology extraction.

    Per design spec:
    - Adaptive input: prefer ``core.abstract``, fallback to p1 markdown via storage
    - String-based error classification (not exception-based)
    - Two raw response docs per paper (extract + audit)
    """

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
                merged[key] = OntologyExtractionWorkflow._merge_config_defaults(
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
        """Build the MongoDB query filter for ontology_extraction.

        Per pipeline-engine.md §9.1:
        - READINESS: ``artifacts.markdown: {$exists: True}`` (Stage 4 dependency)
        - RUN/CONTINUE: exclude completed (module_completion=True) and
          TERMINAL-failed papers
        - REPROCESS: rely on engine reset of control-plane before dispatch

        Design rationale:
        - MongoDB ``$ne`` matches documents where the field does NOT exist.
          Legacy papers (no module_completion key) are automatically included.
        - TERMINAL papers are isolated by TWO mechanisms (defense-in-depth):
          (1) module_completion=True → ``$ne: True`` excludes them.
          (2) module_failures.error_type=TERMINAL → ``$ne: TERMINAL`` also excludes.
        """
        base_filter: dict[str, Any] = {
            "audit.job_id": job_id,
            "artifacts.markdown": {"$exists": True},
        }

        if execution_mode in (ExecutionMode.RUN, ExecutionMode.CONTINUE):
            base_filter["governance.module_completion.ontology_extraction"] = {"$ne": True}
            base_filter["governance.module_failures.ontology_extraction.error_type"] = {"$ne": "TERMINAL"}
        elif execution_mode == ExecutionMode.REPROCESS:
            pass  # No completion filter -- engine resets control plane before dispatch
        else:
            raise ValueError(f"Unknown execution mode: {execution_mode}")

        return base_filter

    @staticmethod
    def _classify_error(
        error_code: str | None,
        *,
        existing_failure: dict[str, Any] | None = None,
        max_attempts: int = 3,
    ) -> tuple[str, int, str]:
        """Classify a worker error as TRANSIENT or TERMINAL using string error_code.

        Per pipeline-engine.md §3.2 and design spec §7.7.1:
        Uses string-based error_code lookup (NOT exception-based classification).

        Args:
            error_code: The error code from the worker outcome dict or exception.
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

        code = error_code or "UNKNOWN_ERROR"

        if code in _TERMINAL_CODES:
            return "TERMINAL", current_attempt, code

        if code in _TRANSIENT_CODES:
            if current_attempt >= max_attempts:
                return "TERMINAL", current_attempt, code
            return "TRANSIENT", current_attempt, code

        # Unknown → conservative TERMINAL
        return "TERMINAL", current_attempt, code

    @staticmethod
    def _response_id(*, job_id: str | None, paper_id: str, suffix: str = "") -> str:
        job_token = str(job_id or "unknown_job")
        paper_hash8 = hashlib.sha1(paper_id.encode("utf-8")).hexdigest()[:8]  # noqa: S324
        base = f"ontology_extraction_{job_token}_{paper_hash8}"
        return f"{base}_{suffix}" if suffix else base

    def _resolve_paper_content(self, paper: dict) -> tuple[str, str]:
        """Resolve (title, content) per-paper with adaptive input strategy.

        Strategy per design spec §6.5:
        1. Prefer ``core.abstract`` if non-empty.
        2. Fallback to p1 markdown via ``ObjectStoragePort.download_by_uri()``.

        Args:
            paper: Projected paper document dict.

        Returns:
            Tuple of (title, content_text).

        Raises:
            MissingContentError: No abstract AND no p1 markdown URI available.
            StorageDownloadError: Storage download failure (network, permissions).
        """
        title = paper.get("core", {}).get("title") or ""
        abstract = paper.get("core", {}).get("abstract") or ""

        if abstract.strip():
            return title, abstract

        # Fallback: download p1 markdown
        p1_uri = (
            paper.get("artifacts", {})
            .get("markdown", {})
            .get("metadata", {})
            .get("parsed_parts", {})
            .get("p1")
        )

        if not p1_uri:
            raise MissingContentError(
                "No abstract and no page-1 markdown URI available.",
                paper_id=paper.get("paper_id", ""),
                error_code="MISSING_CONTENT",
            )

        if not isinstance(p1_uri, str) or not p1_uri.strip():
            raise MissingContentError(
                "Page-1 markdown URI is empty or not a string.",
                paper_id=paper.get("paper_id", ""),
                error_code="STORAGE_URI_INVALID",
            )

        try:
            raw_bytes = self.storage.download_by_uri(uri=p1_uri)
        except Exception as e:
            error_code = getattr(e, "error_code", "STORAGE_DOWNLOAD_FAILED")
            raise StorageDownloadError(
                uri=p1_uri,
                detail=str(e),
                paper_id=paper.get("paper_id", ""),
                error_code=error_code,
            )

        if not raw_bytes:
            raise StorageDownloadError(
                uri=p1_uri,
                detail="Downloaded content is empty (0 bytes).",
                paper_id=paper.get("paper_id", ""),
                error_code="STORAGE_CONTENT_EMPTY",
            )

        try:
            markdown_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as e:
            raise StorageDownloadError(
                uri=p1_uri,
                detail=f"Content is not valid UTF-8: {e}",
                paper_id=paper.get("paper_id", ""),
                error_code="STORAGE_CONTENT_CORRUPTED",
            )

        if not markdown_text.strip():
            raise StorageDownloadError(
                uri=p1_uri,
                detail="Downloaded content is empty after decode.",
                paper_id=paper.get("paper_id", ""),
                error_code="STORAGE_CONTENT_EMPTY",
            )

        return title, markdown_text

    def execute(
        self,
        job_id: str | None,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        runtime_defaults = self._materialize_stage_defaults(
            self.runtime_config.stages.semantic.ontology_extraction
        )
        effective_config = self._merge_config_defaults(runtime_defaults, config or {})
        mode = resolve_execution_mode(effective_config)

        # Short-circuit if module is disabled by configuration.
        if not effective_config.get("enabled", False):
            with scoped_log_context(
                pipeline_run_id=run_id,
                stage="semantic_extraction",
                module_name="ontology_extraction",
                job_id=job_id,
            ):
                logger.info(
                    "ontology_extraction skipped (disabled by config).",
                    extra=build_event_extra(
                        event="stage5_ontology_extraction_workflow_skipped",
                        status="skipped",
                        reason="disabled_by_config",
                        execution_mode=mode.value,
                    ),
                )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": "Skipped: ontology_extraction is disabled by configuration.",
            }

        # Validate early: model_name must be non-empty.
        model_name = str(effective_config.get("model_name", "qwen3.6-27b"))
        if not model_name:
            raise ValueError(
                "model_name is required for ontology_extraction. "
                "Set it in runtime config under "
                "stages.semantic.ontology_extraction.model_name."
            )

        query_filter = self._build_query_filter(job_id=job_id, execution_mode=mode)

        worker = OntologyExtractionWorker(
            llm=self.llm,
            model_name=model_name,
            use_guided_decoding=bool(effective_config.get("use_guided_decoding", False)),
            enable_thinking=bool(effective_config.get("enable_thinking", False)),
            enable_audit=bool(effective_config.get("enable_audit", True)),
            max_retries=int(effective_config.get("max_retries", 1)),
            max_attempts=int(effective_config.get("max_attempts", 3)),
        )

        projection_fields = [
            "paper_id",
            "core.title",
            "core.abstract",
            "artifacts.markdown.metadata.parsed_parts.p1",
            "governance.module_completion.ontology_extraction",
            "governance.module_failures.ontology_extraction",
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
            "module_name": "ontology_extraction",
            "job_id": job_id,
        }
        with scoped_log_context(**module_context):
            logger.info(
                "ontology_extraction run started.",
                extra=build_event_extra(
                    event="stage5_ontology_extraction_workflow_started",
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
                .get("ontology_extraction")
            )
            prior_attempts = prior_failure.get("attempt_count", 0) if prior_failure else 0

            extracted_data: dict[str, Any] | None = None
            raw_payload: dict[str, Any] = {}
            error_details: str | None = None
            is_success = False
            module_completion = False
            module_failures: dict[str, Any] | None = None
            failure_classified = False

            # Resolve content and call worker in a single try block
            try:
                # Step 1: Resolve adaptive input (abstract or p1 markdown)
                title, content_text = self._resolve_paper_content(dict(paper))

                # Step 2: Call worker
                extracted_data, raw_payload = worker.extract(
                    title=title,
                    source_text=content_text,
                    paper_id=paper_id,
                    run_id=run_id,
                )

                # Determine success from outcome
                is_success = raw_payload.get("status") == "ok"
                if is_success:
                    module_completion = True
                    module_failures = None
                    failure_classified = True
                else:
                    # Worker returned but failed — classify using error_code from outcome
                    error_code = raw_payload.get("error_code")
                    error_type, attempt_count, classified_code = self._classify_error(
                        error_code,
                        existing_failure=prior_failure,
                        max_attempts=max_attempts_val,
                    )
                    failure_classified = True
                    if error_type == "TRANSIENT":
                        module_completion = False
                        module_failures = {
                            "error_type": "TRANSIENT",
                            "error_code": classified_code,
                            "attempt_count": attempt_count,
                        }
                    else:
                        module_completion = True
                        module_failures = {
                            "error_type": "TERMINAL",
                            "error_code": classified_code,
                            "attempt_count": attempt_count,
                        }
            except Exception as exc:
                error_details = f"{type(exc).__name__}: {exc}"
                raw_payload = {"status": "failed"}
                with scoped_log_context(**module_context, paper_id=paper_id):
                    logger.warning(
                        "ontology_extraction paper processing failed.",
                        extra=build_event_extra(
                            event="stage5_ontology_extraction_paper_failed",
                            status="failed",
                            paper_id=paper_id,
                            error_class=type(exc).__name__,
                            error_message=str(exc),
                            error_details=error_details,
                        ),
                    )

                # Extract error_code from exception, fallback to class name
                error_code = getattr(exc, "error_code", None)
                error_type, attempt_count, classified_code = self._classify_error(
                    error_code,
                    existing_failure=prior_failure,
                    max_attempts=max_attempts_val,
                )
                failure_classified = True

                if error_type == "TRANSIENT":
                    module_completion = False
                    module_failures = {
                        "error_type": "TRANSIENT",
                        "error_code": classified_code,
                        "attempt_count": attempt_count,
                    }
                else:  # TERMINAL
                    module_completion = True
                    module_failures = {
                        "error_type": "TERMINAL",
                        "error_code": classified_code,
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
                        "ontology_extraction batch loop interrupted by shutdown request.",
                        extra=build_event_extra(
                            event="stage5_ontology_extraction_workflow_interrupted",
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
                    paper_result = future.result()
                    paper_id = paper_result["paper_id"]
                    is_success = bool(paper_result["is_success"])
                    extracted_data = paper_result["extracted_data"]
                    raw_payload = dict(paper_result["raw_payload"])
                    error_details = paper_result["error_details"]
                    module_completion = bool(paper_result.get("module_completion", False))
                    module_failures = paper_result.get("module_failures")

                    if is_success:
                        processed_count += 1
                    else:
                        failed_count += 1
                        error_details = str(error_details or "UnknownFailure")
                        failure_class = error_details.split(":", maxsplit=1)[0].strip()
                        batch_failure_classes[failure_class or "UnknownFailure"] += 1

                    # Build raw response documents (extract + audit)
                    raw_responses = raw_payload.get("raw_responses", {})
                    extract_response = raw_responses.get("extract")
                    audit_responses = raw_responses.get("audit_responses", [])

                    raw_references: list[str] = []

                    # Persist extract response
                    if extract_response:
                        extract_id = self._response_id(
                            job_id=job_id, paper_id=paper_id, suffix="extract"
                        )
                        raw_doc_extract = RawResponseDocument(
                            _id=extract_id,
                            job_id=str(job_id or ""),
                            run_id=run_id,
                            source_type="llm",
                            source_name=str(
                                extract_response.get("model")
                                or effective_config.get("model_name", "")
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
                                "enable_audit": bool(effective_config.get("enable_audit", True)),
                                "execution_mode": mode.value,
                            },
                            response_payload=extract_response,
                            is_success=is_success,
                            error_details=error_details,
                        )
                        raw_buffer.append(raw_doc_extract)
                        raw_references.append(extract_id)

                    # Persist audit responses as separate docs per attempt
                    for audit_index, audit_response in enumerate(audit_responses):
                        audit_id = self._response_id(
                            job_id=job_id,
                            paper_id=paper_id,
                            suffix=f"audit_{audit_index}",
                        )
                        raw_doc_audit = RawResponseDocument(
                            _id=audit_id,
                            job_id=str(job_id or ""),
                            run_id=run_id,
                            source_type="llm",
                            source_name=str(
                                audit_response.get("model")
                                or effective_config.get("model_name", "")
                            ),
                            request_payload={
                                "model_name": str(effective_config.get("model_name", "qwen3.6-27b")),
                                "execution_mode": mode.value,
                            },
                            response_payload=audit_response,
                            is_success=is_success,
                            error_details=error_details,
                        )
                        raw_buffer.append(raw_doc_audit)
                        raw_references.append(audit_id)

                    # Build blocks for paper patch
                    blocks: dict[str, Any] = {
                        "semantics.extraction_completed_at": datetime.now(UTC).isoformat(),
                        "semantics.extraction_model": str(
                            raw_payload.get("raw_responses", {})
                            .get("extract", {})
                            .get("model")
                            or effective_config.get("model_name", "")
                        ),
                        "semantics.raw_references.ontology_extraction": raw_references,
                        "audit.last_updated_at": datetime.now(UTC).isoformat(),
                        "audit.last_updated_by_run_id": run_id,
                        "governance.module_completion.ontology_extraction": module_completion,
                    }

                    if module_failures:
                        blocks[
                            "governance.module_failures.ontology_extraction.error_type"
                        ] = module_failures["error_type"]
                        blocks[
                            "governance.module_failures.ontology_extraction.error_code"
                        ] = module_failures["error_code"]
                        blocks[
                            "governance.module_failures.ontology_extraction.attempt_count"
                        ] = module_failures["attempt_count"]

                    if extracted_data:
                        blocks["semantics.entities"] = extracted_data.get("entities", [])
                        blocks["semantics.relationships"] = extracted_data.get("relationships", [])

                    patch_buffer.append({"paper_id": paper_id, "blocks": blocks})

            if raw_buffer:
                self.raw_repo.insert_responses(cast(list[BaseModel], raw_buffer))
            if patch_buffer:
                self.paper_repo.bulk_patch_blocks(patch_buffer)

            with scoped_log_context(**module_context):
                logger.info(
                    "ontology_extraction batch completed.",
                    extra=build_event_extra(
                        event="stage5_ontology_extraction_batch_completed",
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
                "Interrupted ontology_extraction after cooperative shutdown: "
                f"processed={processed_count}, failed={failed_count}"
            )
            with scoped_log_context(**module_context):
                logger.warning(
                    message,
                    extra=build_event_extra(
                        event="stage5_ontology_extraction_workflow_interrupted",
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
            "Completed ontology_extraction: "
            f"processed={processed_count}, failed={failed_count}"
        )
        with scoped_log_context(**module_context):
            logger.info(
                message,
                extra=build_event_extra(
                    event="stage5_ontology_extraction_workflow_completed",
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
