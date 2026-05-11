"""Stage 5 citation extraction workflow orchestration."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Any, cast

from pydantic import BaseModel

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.app.orchestrators.error_taxonomy import FatalConfigError
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.models import RuntimeConfig

from skg_pipeline.contracts.models.raw_response_doc import RawResponseDocument
from skg_pipeline.infrastructure.base_clients.llm.errors import (
    LlmApiError,
    LlmConfigError,
    LlmContextExceededError,
    LlmModelNotFoundError,
    LlmParameterConflictError,
)
from skg_pipeline.infrastructure.base_clients.llm.port import LlmPort
from skg_pipeline.infrastructure.storage.ports.object_storage import ObjectStoragePort
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.raw_response_repository import (
    RawResponseRepository,
)
from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction import (
    CitationExtractionWorker,
    MissingMarkdownError,
    ReferenceLocator,
    StorageDownloadError,
)

logger = get_logger(__name__)


class CitationExtractionWorkflow(BaseWorkflow):
    """Two-Phase Flat-Map workflow for citation extraction."""

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        paper_repo: PaperRepository,
        raw_repo: RawResponseRepository,
        llm: LlmPort,
        storage: ObjectStoragePort,
    ) -> None:
        self.runtime_config = runtime_config
        self.paper_repo = paper_repo
        self.raw_repo = raw_repo
        self.llm = llm
        if storage is None:
            raise FatalConfigError(
                "STORAGE_NOT_CONFIGURED",
                "ObjectStoragePort is required for markdown download.",
            )
        self.storage = storage

    # --- Markdown resolution ---

    def _extract_markdown_text(self, paper: dict) -> str:
        """Resolve markdown URI → download actual text via ObjectStoragePort.

        Args:
            paper: Projected paper dict with
                ``artifacts.markdown.metadata.parsed_parts.rest`` URI.

        Returns:
            Decoded markdown text string.

        Raises:
            MissingMarkdownError: URI is absent/null/empty or download
                returns 0 bytes.
            StorageDownloadError: ``download_by_uri()`` failed (TRANSIENT by
                default, or TERMINAL with specific ``error_code`` override).
        """
        rest_uri = (
            paper.get("artifacts", {})
            .get("markdown", {})
            .get("metadata", {})
            .get("parsed_parts", {})
            .get("rest")
        )
        if not rest_uri:
            raise MissingMarkdownError(
                "artifacts.markdown.metadata.parsed_parts.rest URI is absent or empty",
                paper_id=paper.get("paper_id", ""),
            )
        try:
            raw_bytes = self.storage.download_by_uri(uri=rest_uri)
        except Exception as exc:
            error_message = str(exc).lower()
            error_code: str | None = None
            if "not found" in error_message or "404" in error_message:
                error_code = "STORAGE_FILE_NOT_FOUND"
            elif "permission" in error_message or "403" in error_message:
                error_code = "STORAGE_PERMISSION_DENIED"
            raise StorageDownloadError(
                uri=rest_uri,
                detail=str(exc),
                paper_id=paper.get("paper_id", ""),
                error_code=error_code,
            ) from exc
        if not raw_bytes:
            raise MissingMarkdownError(
                f"Download returned empty content for URI: {rest_uri}",
                paper_id=paper.get("paper_id", ""),
            )
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MissingMarkdownError(
                "Downloaded content is not valid UTF-8.",
                paper_id=paper.get("paper_id", ""),
                error_code="STORAGE_CONTENT_CORRUPTED",
            ) from exc

    # --- Config helpers ---

    @staticmethod
    def _merge_config_defaults(
        defaults: Mapping[str, Any],
        overrides: Mapping[str, Any],
    ) -> dict[str, Any]:
        merged: dict[str, Any] = dict(defaults)
        for key, value in overrides.items():
            base_value = merged.get(key)
            if isinstance(base_value, Mapping) and isinstance(value, Mapping):
                merged[key] = CitationExtractionWorkflow._merge_config_defaults(
                    base_value,
                    value,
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

    # --- Query filter ---

    @staticmethod
    def _build_query_filter(
        *,
        job_id: str | None,
        execution_mode: ExecutionMode,
    ) -> dict[str, Any]:
        """PESSM-00 §4.2 dual-read query filter for citation_extraction.

        Design rationale:
        - MongoDB ``$ne`` matches documents where the field does NOT exist.
          This means legacy papers (no ``module_completion`` key) are
          automatically included — no ``$or`` / ``$exists`` fallback needed.
        - TERMINAL papers are excluded by TWO mechanisms (defense-in-depth):
          (1) ``module_completion=True`` → ``$ne: True`` excludes them.
          (2) ``module_failures.error_type=TERMINAL`` → ``$ne: TERMINAL`` also
              excludes them.
        - REPROCESS relies on the engine having already reset
          ``module_completion`` and cleared ``module_failures`` for all
          in-scope papers before dispatch.
        """
        base: dict[str, Any] = {
            "audit.job_id": job_id,
            "artifacts.markdown": {"$exists": True},
        }
        if execution_mode in (ExecutionMode.RUN, ExecutionMode.CONTINUE):
            base["governance.module_completion.citation_extraction"] = {"$ne": True}
            base["governance.module_failures.citation_extraction.error_type"] = {"$ne": "TERMINAL"}
        elif execution_mode == ExecutionMode.REPROCESS:
            pass  # No completion filter — engine resets control plane
        else:
            raise ValueError(f"Unknown execution mode: {execution_mode}")
        return base

    # --- Response ID ---

    @staticmethod
    def _response_id(*, job_id: str | None, paper_id: str) -> str:
        job_token = str(job_id or "unknown_job")
        paper_hash8 = hashlib.sha1(paper_id.encode("utf-8")).hexdigest()[:8]  # noqa: S324
        return f"citation_extraction_{job_token}_{paper_hash8}"

    # --- Error classification ---

    def _classify_paper_error(
        self,
        paper_id: str,
        chunks: list[dict],
        exc: Exception | None,
        *,
        existing_failure: dict | None,
        max_attempts: int,
    ) -> tuple[str | None, int, str, bool]:
        """Classify per-paper outcome into TRANSIENT, TERMINAL, or OK.

        Per ``citation-extraction.md`` §7.6, aggregates per-chunk outcomes
        and pre-extraction errors to determine paper-level classification
        with TRANSIENT → TERMINAL auto-upgrade at ``max_attempts``.

        Args:
            paper_id: The paper being classified.
            chunks: List of chunk result dicts, each with ``failed`` key.
            exc: Exception raised during processing, or ``None``.
            existing_failure: Existing ``module_failures.citation_extraction``
                dict from the projection, or ``None``.
            max_attempts: Total allowed attempts before auto-upgrade to
                TERMINAL.

        Returns:
            Tuple of ``(error_type, attempt_count, error_code,
            module_completion)``:

            - ``error_type``: ``"TRANSIENT"`` | ``"TERMINAL"`` | ``None``
              (``None`` means OK — no failure to record)
            - ``attempt_count``: Total attempts (prior + 1) for this paper.
              ``0`` for OK (no failure recorded).
            - ``error_code``: Stable machine-readable code from exception's
              ``error_code`` attribute or sanitized class name.
            - ``module_completion``: ``True`` if paper is done (OK or
              TERMINAL), ``False`` if TRANSIENT (retry on next continue).
        """
        prior_attempts = existing_failure.get("attempt_count", 0) if existing_failure else 0
        attempt_count = prior_attempts + 1

        # === Case 1: OK — no error and no failed chunks ===
        if exc is None and not any(c.get("failed") for c in chunks):
            return None, 0, "", True

        # === Case 2: Pre-extraction errors ===
        if isinstance(exc, MissingMarkdownError):
            return "TERMINAL", attempt_count, exc.error_code, True

        if isinstance(exc, StorageDownloadError):
            if exc.error_code in (
                "STORAGE_FILE_NOT_FOUND",
                "STORAGE_PERMISSION_DENIED",
            ):
                return "TERMINAL", attempt_count, exc.error_code, True
            # Default StorageDownloadError: TRANSIENT with auto-upgrade
            if attempt_count >= max_attempts:
                return "TERMINAL", attempt_count, exc.error_code, True
            return "TRANSIENT", attempt_count, exc.error_code, False

        # === Case 3: LLM infrastructure TERMINAL errors ===
        if isinstance(
            exc,
            (LlmModelNotFoundError, LlmParameterConflictError, LlmConfigError),
        ):
            error_code = getattr(exc, "error_code", type(exc).__name__)
            return "TERMINAL", attempt_count, error_code, True

        if isinstance(exc, LlmContextExceededError):
            return "TERMINAL", attempt_count, "CONTEXT_EXCEEDED", True

        if isinstance(exc, LlmApiError):
            if exc.status_code in (401, 403, 404):
                return (
                    "TERMINAL",
                    attempt_count,
                    f"LLM_HTTP_{exc.status_code}",
                    True,
                )

        # === Case 4: Chunk-level classification (TRANSIENT with auto-upgrade) ===
        total_chunks = len(chunks)
        failed_chunks = sum(1 for c in chunks if c.get("failed"))

        if failed_chunks > 0 and failed_chunks == total_chunks:
            if attempt_count >= max_attempts:
                return (
                    "TERMINAL",
                    attempt_count,
                    "EXTRACTION_ALL_CHUNKS_FAILED",
                    True,
                )
            return (
                "TRANSIENT",
                attempt_count,
                "EXTRACTION_ALL_CHUNKS_FAILED",
                False,
            )

        if failed_chunks > 0:
            if attempt_count >= max_attempts:
                return (
                    "TERMINAL",
                    attempt_count,
                    "EXTRACTION_PARTIAL_FAILURE",
                    True,
                )
            return (
                "TRANSIENT",
                attempt_count,
                "EXTRACTION_PARTIAL_FAILURE",
                False,
            )

        # === Case 5: Unknown/unexpected exception — conservative: TERMINAL ===
        if exc is not None:
            error_code = getattr(exc, "error_code", type(exc).__name__)
            return "TERMINAL", attempt_count, error_code, True

        # === Case 6: Catch-all — conservative: TERMINAL ===
        return "TERMINAL", attempt_count, "UNKNOWN_ERROR", True

    # --- Main execute ---

    def execute(
        self,
        job_id: str | None,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        # 1. Config
        runtime_defaults = self._materialize_stage_defaults(
            self.runtime_config.stages.semantic.citation_extraction,
        )
        effective_config = self._merge_config_defaults(runtime_defaults, config or {})
        mode = resolve_execution_mode(effective_config)

        # Short-circuit if module is disabled by configuration.
        # This avoids any MongoDB queries and LLM worker setup.
        # Default True for test backward compatibility; YAML default is False,
        # so production config always carries the key.
        if not effective_config.get("enabled", True):
            with scoped_log_context(
                pipeline_run_id=run_id,
                stage="semantic_extraction",
                module_name="citation_extraction",
                job_id=job_id,
            ):
                logger.info(
                    "citation_extraction skipped (disabled by config).",
                    extra=build_event_extra(
                        event="stage5_citation_extraction_workflow_skipped",
                        status="skipped",
                        reason="disabled_by_config",
                        execution_mode=mode.value,
                    ),
                )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": "Skipped: citation_extraction is disabled by configuration.",
            }

        query_filter = self._build_query_filter(job_id=job_id, execution_mode=mode)

        workers = int(effective_config.get("workers", 5))
        chunk_size = int(effective_config.get("chunk_size", 10))
        max_chunks_per_paper = int(effective_config.get("max_chunks_per_paper", 30))
        model_name = str(effective_config.get("model_name", "qwen3.6-27b"))
        max_attempts_val = int(effective_config.get("max_attempts", 3))
        use_guided_decoding = bool(effective_config.get("use_guided_decoding", True))
        batch_size = int(effective_config.get("batch_size", 100))
        # 2. Fetch papers
        projection_fields = [
            "paper_id",
            "artifacts.markdown",
            "citations.bibliography",
            "citations.raw_references",
            "governance.module_completion.citation_extraction",
            "governance.module_failures.citation_extraction",
        ]
        projected_papers = list(
            self.paper_repo.find_projections(
                query_filter=query_filter,
                fields=projection_fields,
                batch_size=batch_size,
            ),
        )

        module_context = {
            "pipeline_run_id": run_id,
            "stage": "semantic_extraction",
            "module_name": "citation_extraction",
            "job_id": job_id,
        }

        with scoped_log_context(**module_context):
            logger.info(
                "Citation extraction workflow started.",
                extra=build_event_extra(
                    event="stage5_citation_extraction_started",
                    status="started",
                    execution_mode=mode.value,
                    papers_total=len(projected_papers),
                    workers=workers,
                    chunk_size=chunk_size,
                    batch_size=batch_size,
                ),
            )

        if not projected_papers:
            with scoped_log_context(**module_context):
                logger.info(
                    "No papers to process",
                    extra=build_event_extra(
                        event="stage5_citation_extraction_workflow_skipped",
                        status="skipped",
                        reason="empty_corpus",
                        execution_mode=mode.value,
                    ),
                )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": "No papers to process.",
            }

        # 3. Phase 1: Locate + Heuristic Chunk (no LLM, sequential)
        locator = ReferenceLocator()

        phase1_results: list[dict] = []
        flat_chunks: list[dict] = []
        # Track storage exceptions from Phase 1 for correct classification in Phase 3
        storage_errored_papers: dict[str, Exception] = {}

        for paper in projected_papers:
            paper_id = str(paper.get("paper_id") or "")
            try:
                markdown_text = self._extract_markdown_text(paper)
            except MissingMarkdownError as e:
                phase1_results.append(
                    {
                        "paper_id": paper_id,
                        "chunks": [],
                        "error": "no_markdown",
                        "truncated": False,
                    }
                )
                storage_errored_papers[paper_id] = e
                with scoped_log_context(**module_context, paper_id=paper_id):
                    logger.warning(
                        "Storage error for paper: missing markdown.",
                        extra=build_event_extra(
                            event="stage5_citation_extraction_storage_error",
                            status="warning",
                            paper_id=paper_id,
                            error_code=e.error_code,
                        ),
                    )
                continue
            except StorageDownloadError as e:
                phase1_results.append(
                    {
                        "paper_id": paper_id,
                        "chunks": [],
                        "error": "no_markdown",
                        "truncated": False,
                    }
                )
                storage_errored_papers[paper_id] = e
                rest_uri = (
                    paper.get("artifacts", {})
                    .get("markdown", {})
                    .get("metadata", {})
                    .get("parsed_parts", {})
                    .get("rest", "")
                )
                with scoped_log_context(**module_context, paper_id=paper_id):
                    logger.warning(
                        "Storage download error for paper.",
                        extra=build_event_extra(
                            event="stage5_citation_extraction_storage_error",
                            status="warning",
                            paper_id=paper_id,
                            error_code=e.error_code,
                            uri=rest_uri,
                            detail=e.detail,
                        ),
                    )
                continue

            rest_uri = (
                paper.get("artifacts", {})
                .get("markdown", {})
                .get("metadata", {})
                .get("parsed_parts", {})
                .get("rest")
            )
            with scoped_log_context(**module_context, paper_id=paper_id):
                logger.info(
                    f"Markdown downloaded for paper {paper_id}",
                    extra=build_event_extra(
                        event="stage5_citation_extraction_storage_downloaded",
                        status="completed",
                        paper_id=paper_id,
                        uri=rest_uri,
                    ),
                )

            ref_block = locator.extract_reference_block(markdown_text)
            if not ref_block:
                phase1_results.append(
                    {
                        "paper_id": paper_id,
                        "chunks": [],
                        "error": None,
                        "truncated": False,
                    }
                )
                continue

            ref_chunks = locator.chunk_reference_block(ref_block, chunk_size=chunk_size)
            truncated = len(ref_chunks) > max_chunks_per_paper
            if truncated:
                ref_chunks = ref_chunks[:max_chunks_per_paper]

            phase1_results.append(
                {
                    "paper_id": paper_id,
                    "chunks": ref_chunks,
                    "error": None,
                    "truncated": truncated,
                }
            )

            total = len(ref_chunks)
            for i, chunk_text in enumerate(ref_chunks):
                flat_chunks.append(
                    {
                        "paper_id": paper_id,
                        "chunk_index": i,
                        "total_chunks": total,
                        "chunk_text": chunk_text,
                    }
                )

        total_chunks_all = sum(len(r.get("chunks", [])) for r in phase1_results)
        papers_with_refs = sum(1 for r in phase1_results if r.get("chunks") and not r.get("error"))

        with scoped_log_context(**module_context):
            logger.info(
                "Citation extraction chunking completed.",
                extra=build_event_extra(
                    event="stage5_citation_extraction_chunking_completed",
                    status="completed",
                    chunks_found=total_chunks_all,
                    papers_with_refs=papers_with_refs,
                    flat_chunk_items=len(flat_chunks),
                ),
            )

        chunks_generated = sum(1 for c in flat_chunks if c["total_chunks"] > 0)
        if flat_chunks:
            with scoped_log_context(**module_context):
                logger.info(
                    "Citation extraction flat-map completed.",
                    extra=build_event_extra(
                        event="stage5_citation_extraction_flatmap_completed",
                        status="completed",
                        chunks_generated=chunks_generated,
                        total_chunk_items=len(flat_chunks),
                    ),
                )

        # 5. Phase 2: Extract (parallel per chunk)
        worker = CitationExtractionWorker(
            llm=self.llm,
            model_name=model_name,
            use_guided_decoding=use_guided_decoding,
        )

        def _extract_chunk(chunk: dict) -> dict:
            paper_id = str(chunk["paper_id"])
            chunk_index = chunk["chunk_index"]
            chunk_text = chunk.get("chunk_text", "")

            if not chunk_text:
                return {
                    "paper_id": paper_id,
                    "chunk_index": chunk_index,
                    "extracted_refs": [],
                    "raw_payload": {
                        "validation_passed": True,
                        "refs_extracted": 0,
                    },
                    "failed": False,
                }

            try:
                extracted_refs, raw_payload = worker.extract_chunk(chunk_text, paper_id)
                failed = not raw_payload.get("validation_passed", True)
                return {
                    "paper_id": paper_id,
                    "chunk_index": chunk_index,
                    "extracted_refs": extracted_refs,
                    "raw_payload": raw_payload,
                    "failed": failed,
                }
            except Exception as exc:
                return {
                    "paper_id": paper_id,
                    "chunk_index": chunk_index,
                    "extracted_refs": [],
                    "raw_payload": {
                        "validation_passed": False,
                        "refs_extracted": 0,
                        "error": str(exc),
                    },
                    "failed": True,
                }

        phase2_results: list[dict] = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_extract_chunk, c): c for c in flat_chunks}
            for future in as_completed(futures):
                phase2_results.append(future.result())

        # 6. Phase 3: Aggregate by paper_id, persist to DB
        paper_chunks: dict[str, list[dict]] = defaultdict(list)
        for result in phase2_results:
            paper_chunks[str(result["paper_id"])].append(result)

        # Add zero-chunk papers from phase1 that weren't processed in phase2
        for result in phase1_results:
            paper_id = str(result["paper_id"])
            if paper_id not in paper_chunks:
                # zero-chunk paper with empty chunk list
                paper_chunks[paper_id] = cast("list[dict[str, Any]]", [])

        raw_buffer: list[BaseModel] = []
        patch_buffer: list[dict[str, Any]] = []
        processed_count = 0
        failed_paper_count = 0

        paper_lookup: dict[str, dict[str, Any]] = {
            str(p.get("paper_id")): p for p in projected_papers
        }

        for paper_id, chunks in paper_chunks.items():
            try:
                all_extracted: list[dict] = []
                total_chunks = 0
                failed_chunks = 0
                failure_reasons: list[str] = []

                for chunk in chunks:
                    if chunk.get("failed"):
                        failed_chunks += 1
                        error = str(
                            chunk.get("raw_payload", {}).get("error", "unknown"),
                        )
                        failure_reasons.append(
                            f"chunk_{chunk['chunk_index']}: {error}",
                        )
                    all_extracted.extend(chunk.get("extracted_refs", []))
                    total_chunks += 1

                if total_chunks == 0:
                    # Zero-chunk papers (no reference block found or empty
                    # markdown) are treated as complete — there is no
                    # extraction work to perform, and "failed" would
                    # misleadingly imply the pipeline attempted and fell
                    # short. Downstream stages (e.g. matching) can inspect
                    # reference_count == 0 to distinguish this case.
                    extraction_status = "complete"
                elif failed_chunks == 0:
                    extraction_status = "complete"
                elif failed_chunks < total_chunks:
                    extraction_status = "partial"
                else:
                    extraction_status = "failed"

                p1_result = next(
                    (r for r in phase1_results if str(r["paper_id"]) == paper_id),
                    None,
                )
                if p1_result and p1_result.get("truncated"):
                    failure_reasons.append("WARNING: chunk_cap_exceeded")

                failure_reasons = list(dict.fromkeys(failure_reasons))

                # === PESSM: Classify paper outcome ===
                original_paper = paper_lookup.get(paper_id, {})
                prior_failure = (
                    original_paper.get("governance", {})
                    .get("module_failures", {})
                    .get("citation_extraction")
                )
                # Pass stored storage exception (from Phase 1) if any, so
                # MissingMarkdownError / StorageDownloadError are correctly
                # classified as TERMINAL or TRANSIENT per §7.6.1.
                paper_storage_exc = storage_errored_papers.get(paper_id)
                error_type, attempt_count, error_code, module_completion = (
                    self._classify_paper_error(
                        paper_id=paper_id,
                        chunks=chunks,
                        exc=paper_storage_exc,
                        existing_failure=prior_failure,
                        max_attempts=max_attempts_val,
                    )
                )

                bibliography = {
                    "extracted_references": all_extracted,
                    "reference_count": len(all_extracted),
                    "extracted_at": datetime.now(UTC),
                    "extraction_method": (
                        "llm_zero_shot_single_prompt" if total_chunks > 0 else None
                    ),
                    "extraction_status": extraction_status,
                    "total_chunks": total_chunks,
                    "failed_chunks": failed_chunks,
                    "failure_reasons": failure_reasons,
                }

                chunk_outcomes = [
                    {
                        "chunk_index": c["chunk_index"],
                        "success": not c.get("failed"),
                        "refs_extracted": len(c.get("extracted_refs", [])),
                        "error": (
                            c.get("raw_payload", {}).get("error") if c.get("failed") else None
                        ),
                    }
                    for c in chunks
                ]

                raw_payload = {
                    "paper_id": paper_id,
                    "total_chunks": total_chunks,
                    "processed_chunks": total_chunks - failed_chunks,
                    "failed_chunks": failed_chunks,
                    "chunk_outcomes": chunk_outcomes,
                    "extraction_run": {
                        "model_name": model_name,
                        "chunk_size": chunk_size,
                        "max_chunks_per_paper": max_chunks_per_paper,
                    },
                }

                response_id = self._response_id(
                    job_id=job_id,
                    paper_id=paper_id,
                )
                raw_doc = RawResponseDocument(
                    _id=response_id,
                    job_id=str(job_id or ""),
                    run_id=run_id,
                    source_type="llm",
                    source_name=model_name,
                    request_payload={
                        "model_name": model_name,
                        "chunk_size": chunk_size,
                        "max_chunks_per_paper": max_chunks_per_paper,
                        "use_guided_decoding": use_guided_decoding,
                        "execution_mode": mode.value,
                    },
                    response_payload=raw_payload,
                    is_success=(error_type is None),
                    error_details=("; ".join(failure_reasons) if failure_reasons else None),
                )
                raw_buffer.append(raw_doc)

                # Build blocks: data-plane + control-plane + audit
                blocks: dict[str, Any] = {
                    "citations.bibliography": bibliography,
                    "citations.raw_references.citation_extraction": response_id,
                    "governance.module_completion.citation_extraction": (module_completion),
                    "audit.last_updated_at": datetime.now(UTC).isoformat(),
                    "audit.last_updated_by_run_id": run_id,
                }
                if error_type is not None:
                    blocks["governance.module_failures.citation_extraction.error_type"] = error_type
                    blocks["governance.module_failures.citation_extraction.error_code"] = error_code
                    blocks["governance.module_failures.citation_extraction.attempt_count"] = (
                        attempt_count
                    )
                    blocks["governance.module_failures.citation_extraction.failed_at"] = (
                        datetime.now(UTC).isoformat()
                    )
                    # Build a human-readable message from the context
                    if failure_reasons:
                        blocks["governance.module_failures.citation_extraction.message"] = (
                            "; ".join(failure_reasons)
                        )
                    elif total_chunks == 0:
                        blocks["governance.module_failures.citation_extraction.message"] = (
                            "No reference chunks to process."
                        )
                    else:
                        blocks["governance.module_failures.citation_extraction.message"] = (
                            f"Extraction status: {extraction_status}"
                        )

                patch_buffer.append({"paper_id": paper_id, "blocks": blocks})

                processed_count += 1

                # PESSM structured logging by outcome
                if error_type == "TRANSIENT":
                    failed_paper_count += 1
                    with scoped_log_context(**module_context, paper_id=paper_id):
                        logger.warning(
                            "Citation extraction paper transient.",
                            extra=build_event_extra(
                                event=("stage5_citation_extraction_paper_transient"),
                                status="warning",
                                paper_id=paper_id,
                                error_code=error_code,
                                error_type=error_type,
                                attempt_count=attempt_count,
                                module_completion=module_completion,
                                failed_chunks=failed_chunks,
                                total_chunks=total_chunks,
                            ),
                        )
                elif error_type == "TERMINAL":
                    failed_paper_count += 1
                    with scoped_log_context(**module_context, paper_id=paper_id):
                        logger.warning(
                            "Citation extraction paper terminal.",
                            extra=build_event_extra(
                                event=("stage5_citation_extraction_paper_terminal"),
                                status="warning",
                                paper_id=paper_id,
                                error_code=error_code,
                                error_type=error_type,
                                attempt_count=attempt_count,
                                module_completion=module_completion,
                                failed_chunks=failed_chunks,
                                total_chunks=total_chunks,
                            ),
                        )
                elif extraction_status in ("partial", "failed"):
                    failed_paper_count += 1
                    with scoped_log_context(**module_context, paper_id=paper_id):
                        logger.warning(
                            "Citation extraction paper partial or failed.",
                            extra=build_event_extra(
                                event=("stage5_citation_extraction_paper_partial_or_failed"),
                                status="warning",
                                paper_id=paper_id,
                                extraction_status=extraction_status,
                                failed_chunks=failed_chunks,
                                total_chunks=total_chunks,
                                failure_reasons=failure_reasons,
                            ),
                        )

            except Exception as exc:
                original_paper = paper_lookup.get(paper_id, {})
                prior_failure = (
                    original_paper.get("governance", {})
                    .get("module_failures", {})
                    .get("citation_extraction")
                )
                error_type, attempt_count, error_code, module_completion = (
                    self._classify_paper_error(
                        paper_id=paper_id,
                        chunks=[],
                        exc=exc,
                        existing_failure=prior_failure,
                        max_attempts=max_attempts_val,
                    )
                )

                # Build a fallback response_id — _response_id() may be the
                # source of the exception, so wrap it.
                try:
                    err_response_id = self._response_id(
                        job_id=job_id,
                        paper_id=paper_id,
                    )
                except Exception:
                    err_response_id = (
                        f"citation_extraction_{str(job_id or 'unknown')}_{paper_id[:8]}"
                    )

                # Minimal bibliography for unexpected exception
                err_bibliography: dict[str, Any] = {
                    "extracted_references": [],
                    "reference_count": 0,
                    "extracted_at": datetime.now(UTC),
                    "extraction_method": None,
                    "extraction_status": "failed",
                    "total_chunks": 0,
                    "failed_chunks": 0,
                    "failure_reasons": [f"{type(exc).__name__}: {exc}"],
                }

                err_raw_payload: dict[str, Any] = {
                    "paper_id": paper_id,
                    "total_chunks": 0,
                    "processed_chunks": 0,
                    "failed_chunks": 0,
                    "chunk_outcomes": [],
                    "error": f"{type(exc).__name__}: {exc}",
                    "extraction_run": {
                        "model_name": model_name,
                        "chunk_size": chunk_size,
                        "max_chunks_per_paper": max_chunks_per_paper,
                    },
                }

                raw_doc = RawResponseDocument(
                    _id=err_response_id,
                    job_id=str(job_id or ""),
                    run_id=run_id,
                    source_type="llm",
                    source_name=model_name,
                    request_payload={
                        "model_name": model_name,
                        "chunk_size": chunk_size,
                        "max_chunks_per_paper": max_chunks_per_paper,
                        "use_guided_decoding": use_guided_decoding,
                        "execution_mode": mode.value,
                    },
                    response_payload=err_raw_payload,
                    is_success=False,
                    error_details=f"{type(exc).__name__}: {exc}",
                )
                raw_buffer.append(raw_doc)

                err_blocks: dict[str, Any] = {
                    "citations.bibliography": err_bibliography,
                    "citations.raw_references.citation_extraction": err_response_id,
                    "governance.module_completion.citation_extraction": (module_completion),
                    "audit.last_updated_at": datetime.now(UTC).isoformat(),
                    "audit.last_updated_by_run_id": run_id,
                }
                if error_type is not None:
                    err_blocks["governance.module_failures.citation_extraction.error_type"] = (
                        error_type
                    )
                    err_blocks["governance.module_failures.citation_extraction.error_code"] = (
                        error_code
                    )
                    err_blocks["governance.module_failures.citation_extraction.attempt_count"] = (
                        attempt_count
                    )
                    err_blocks["governance.module_failures.citation_extraction.failed_at"] = (
                        datetime.now(UTC).isoformat()
                    )
                    err_blocks["governance.module_failures.citation_extraction.message"] = (
                        f"{type(exc).__name__}: {exc}"
                    )

                patch_buffer.append({"paper_id": paper_id, "blocks": err_blocks})

                failed_paper_count += 1
                with scoped_log_context(**module_context, paper_id=paper_id):
                    logger.error(
                        "Citation extraction persistence failed for paper.",
                        extra=build_event_extra(
                            event=("stage5_citation_extraction_persistence_failed"),
                            status="failed",
                            paper_id=paper_id,
                            error_class=type(exc).__name__,
                            error_message=str(exc),
                        ),
                    )

        if raw_buffer:
            self.raw_repo.insert_responses(raw_buffer)
        if patch_buffer:
            self.paper_repo.bulk_patch_blocks(patch_buffer)

        message = (
            f"Completed citation_extraction: processed={processed_count}, "
            f"partial_or_failed={failed_paper_count}"
        )
        with scoped_log_context(**module_context):
            logger.info(
                message,
                extra=build_event_extra(
                    event="stage5_citation_extraction_completed",
                    status="completed",
                    execution_mode=mode.value,
                    processed_count=processed_count,
                    failed_count=failed_paper_count,
                    papers_total=len(projected_papers),
                ),
            )

        return {
            "processed_count": processed_count,
            "failed_count": failed_paper_count,
            "message": message,
        }
