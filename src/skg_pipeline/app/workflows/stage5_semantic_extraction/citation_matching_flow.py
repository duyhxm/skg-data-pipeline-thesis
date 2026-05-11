"""Stage 5 citation matching workflow orchestration.

Coordinates the full citation matching pipeline in four phases:

1. **Corpus Loading** — fetches a lightweight projection of all papers in
   the current job to build the in-memory dual index.
2. **Matcher Construction** — instantiates ``CitationMatcher`` with the
   corpus and threshold configuration.
3. **Target Batch Processing** — paginates through target papers that need
   resolution, delegates to ``CitationMatchingWorker``, and collects results.
4. **Bulk Patch** — writes resolved citation blocks back to MongoDB,
   together with audit timestamps and optional state promotion.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pymongo
from pydantic import BaseModel

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger, scoped_log_context
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.modules.stage5_semantic_extraction.citation_matching import (
    CitationMatcher,
    CitationMatchingWorker,
)

logger = get_logger(__name__)


class CitationMatchingWorkflow(BaseWorkflow):
    """Coordinate corpus loading, matching execution, and MongoDB patch writes.

    Follows the same architectural patterns as :class:`AffiliationMatchingWorkflow`
    but adapted for the dual-index corpus preload and 3-step matching cascade
    defined by :class:`CitationMatcher`.
    """

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        paper_repo: PaperRepository,
    ) -> None:
        self.runtime_config = runtime_config
        self.paper_repo = paper_repo

    # ── config helpers (mirrors AffiliationMatchingWorkflow) ──────────

    @staticmethod
    def _merge_config_defaults(
        defaults: Mapping[str, Any],
        overrides: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Deep-merge two configuration mappings with overrides taking precedence."""
        merged: dict[str, Any] = dict(defaults)
        for key, value in overrides.items():
            base_value = merged.get(key)
            if isinstance(base_value, Mapping) and isinstance(value, Mapping):
                merged[key] = CitationMatchingWorkflow._merge_config_defaults(
                    base_value,
                    value,
                )
                continue
            merged[key] = value
        return merged

    @staticmethod
    def _materialize_stage_defaults(stage_payload: Any) -> dict[str, Any]:
        """Convert a Pydantic stage config or plain Mapping to a flat dict."""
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
        """Build a mode-aware MongoDB query filter for target paper selection.

        ``run`` / ``continue`` modes use canonical control-plane predicates:
        ``module_completion != True`` and ``module_failures.error_type != TERMINAL``,
        combined with the data-plane readiness check (``reference_count > 0``).

        ``reprocess`` mode uses only data-plane readiness (``reference_count > 0``)
        because the engine has already reset the control-plane fields for all
        in-scope papers.

        ``audit.job_id`` is always included in all modes.

        Args:
            job_id: Job identifier to scope the query (always included).
            execution_mode: The resolved execution mode.

        Returns:
            A MongoDB-compatible query filter dict.

        Raises:
            ValueError: If an unrecognized execution mode is provided.
        """
        if execution_mode in (ExecutionMode.RUN, ExecutionMode.CONTINUE):
            return {
                "audit.job_id": job_id,
                # Data-plane readiness: upstream extraction must have populated data
                "citations.bibliography.reference_count": {"$gt": 0},
                # Control-plane predicates
                "governance.module_completion.citation_matching": {"$ne": True},
                "governance.module_failures.citation_matching.error_type": {
                    "$ne": "TERMINAL"
                },
            }

        if execution_mode == ExecutionMode.REPROCESS:
            return {
                "audit.job_id": job_id,
                "citations.bibliography.reference_count": {"$gt": 0},
            }

        raise ValueError(f"Unknown execution mode: {execution_mode}")

    # ── error classification ─────────────────────────────────────────

    @staticmethod
    def _classify_error(
        exc: Exception,
        *,
        paper_id: str,
        existing_failure: dict | None = None,
    ) -> tuple[str, str, int]:
        """Classify a per-paper exception as TRANSIENT or TERMINAL.

        Returns:
            Tuple of (error_type, error_code, attempt_count).
        """
        attempt_count = (
            existing_failure.get("attempt_count", 0) + 1
            if existing_failure
            else 1
        )

        # Worker-level errors — always TERMINAL for this pure-logic module
        if isinstance(exc, (KeyError, TypeError, AttributeError)):
            return (FailureType.TERMINAL, "CMATCH_DATA_CORRUPT", attempt_count)

        if isinstance(exc, MemoryError):
            return (FailureType.TERMINAL, "MEMORY_EXHAUSTION", attempt_count)

        # DB write errors
        if isinstance(exc, pymongo.errors.NetworkTimeout):
            return (FailureType.TRANSIENT, "CMATCH_DB_WRITE_NETWORK", attempt_count)

        # NotPrimaryError must be checked BEFORE ConnectionFailure
        # because it inherits from ConnectionFailure in pymongo.
        if isinstance(exc, pymongo.errors.NotPrimaryError):
            return (FailureType.TRANSIENT, "CMATCH_DB_WRITE_NOT_PRIMARY", attempt_count)

        if isinstance(exc, pymongo.errors.ConnectionFailure):
            return (FailureType.TRANSIENT, "CMATCH_DB_WRITE_CONNECTION", attempt_count)

        if isinstance(exc, pymongo.errors.DocumentTooLarge):
            return (FailureType.TERMINAL, "CMATCH_DOC_TOO_LARGE", attempt_count)

        if isinstance(exc, pymongo.errors.BulkWriteError):
            details = exc.details
            if details and isinstance(details, dict):
                write_errors = details.get("writeErrors", [])
                if any(
                    isinstance(we, dict) and we.get("code") == 10334
                    for we in write_errors
                ):
                    return (FailureType.TERMINAL, "CMATCH_DOC_TOO_LARGE", attempt_count)
            return (FailureType.TRANSIENT, "CMATCH_DB_BULK_PARTIAL", attempt_count)

        if isinstance(exc, pymongo.errors.PyMongoError):
            return (FailureType.TRANSIENT, "CMATCH_DB_WRITE_GENERAL", attempt_count)

        # Unknown → TERMINAL (conservative)
        return (FailureType.TERMINAL, "CMATCH_INTERNAL_ERROR", attempt_count)

    # ── core execution ─────────────────────────────────────────────────

    def execute(
        self,
        job_id: str | None,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        """Run the full citation matching pipeline.

        Args:
            job_id: Job identifier for audit scoping.  May be ``None`` for
                global processing.
            run_id: Unique identifier for this pipeline run instance.
            config: Per-module configuration overrides supplied by the
                orchestrator or execution engine.

        Returns:
            Result dict with ``processed_count``, ``failed_count``,
            ``failed_count``, and a human-readable ``message``.
        """
        # ── 1. Resolve configuration ──────────────────────────────────

        runtime_defaults = self._materialize_stage_defaults(
            self.runtime_config.stages.semantic.citation_matching
        )
        effective_config = self._merge_config_defaults(runtime_defaults, config or {})

        batch_size = int(effective_config.get("batch_size", 200))
        internal_venues = effective_config.get("internal_venues", {})
        if isinstance(internal_venues, BaseModel):
            internal_venues = internal_venues.model_dump()

        mode = resolve_execution_mode(effective_config)
        query_filter = self._build_query_filter(job_id=job_id, execution_mode=mode)

        # ── 1b. Enabled short-circuit ────────────────────────────

        if not effective_config.get("enabled", False):
            logger.info(
                "citation_matching skipped — disabled by config.",
                extra=build_event_extra(
                    event="stage5_citation_matching_workflow_skipped",
                    status="skipped",
                    reason="disabled_by_config",
                    execution_mode=mode.value,
                ),
            )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": "citation_matching skipped — disabled by config",
            }

        # ── 1c. Workflow started event ──────────────────────────

        module_context = {
            "pipeline_run_id": run_id,
            "stage": "semantic_extraction",
            "module_name": "citation_matching",
            "job_id": job_id,
        }

        with scoped_log_context(**module_context):
            logger.info(
                "Citation matching workflow started.",
                extra=build_event_extra(
                    event="stage5_citation_matching_workflow_started",
                    status="started",
                    execution_mode=mode.value,
                    batch_size=batch_size,
                ),
            )

        # ── 2. Phase 1 — Corpus Loading ────────────────────────────────

        corpus_query: dict[str, Any] = {}
        if job_id:
            corpus_query["audit.job_id"] = job_id

        corpus_fields = [
            "paper_id",
            "core.title",
            "core.authors",
            "core.publication_year",
            "source.arxiv.arxiv_id",
        ]

        corpus_projections = list(
            self.paper_repo.find_projections(
                query_filter=corpus_query,
                fields=corpus_fields,
                batch_size=batch_size,
            )
        )

        # Convert MongoDB projections to the flat dicts CitationMatcher expects.
        corpus_list: list[dict[str, Any]] = []
        for paper in corpus_projections:
            paper_id_val = paper.get("paper_id", "")
            core = paper.get("core", {}) if isinstance(paper.get("core"), Mapping) else {}
            source = paper.get("source", {}) if isinstance(paper.get("source"), Mapping) else {}
            arxiv = source.get("arxiv", {}) if isinstance(source, Mapping) else {}

            corpus_list.append(
                {
                    "paper_id": paper_id_val,
                    "title": core.get("title", ""),
                    "authors": core.get("authors", []),
                    "publication_year": core.get("publication_year"),
                    "arxiv_id": arxiv.get("arxiv_id"),
                }
            )

        # ── 3. Phase 2 — Build Matcher ─────────────────────────────────

        matcher = CitationMatcher(
            corpus=corpus_list,
            internal_venues=internal_venues,
            title_weight=float(effective_config.get("title_weight", 0.7)),
            author_weight=float(effective_config.get("author_weight", 0.3)),
            title_min_threshold=float(effective_config.get("title_min_threshold", 0.75)),
            author_min_threshold=float(effective_config.get("author_min_threshold", 0.3)),
            final_score_threshold=float(effective_config.get("final_score_threshold", 0.85)),
            ambiguous_margin=float(effective_config.get("ambiguous_margin", 0.03)),
        )

        worker = CitationMatchingWorker(matcher=matcher)

        # ── 3b. Log corpus loaded event ──────────────────────────

        with scoped_log_context(**module_context):
            logger.info(
                "Citation matching corpus loaded.",
                extra=build_event_extra(
                    event="stage5_citation_matching_corpus_loaded",
                    status="completed",
                    corpus_size=len(corpus_list),
                    min_year=matcher._min_year,
                    max_year=matcher._max_year,
                    arxiv_collision_count=matcher.arxiv_collision_count,
                ),
            )

        # ── 4. Phase 3 — Target Selection & Batch Processing ───────────

        target_fields = [
            "paper_id",
            "citations.bibliography",
            "governance.module_failures.citation_matching",
        ]

        processed_count = 0
        failed_count = 0

        last_seen_id = None
        page_index = 0

        while True:
            page = self.paper_repo.find_projection_page(
                query_filter=query_filter,
                fields=target_fields,
                page_size=batch_size,
                last_seen_id=last_seen_id,
            )
            if not page:
                break

            page_index += 1
            with scoped_log_context(**module_context):
                logger.info(
                    "citation_matching batch loaded.",
                    extra=build_event_extra(
                        event="stage5_citation_matching_batch_loaded",
                        status="completed",
                        batch_index=page_index,
                        papers_in_batch=len(page),
                    ),
                )

            patches: list[dict[str, Any]] = []
            for idx, paper in enumerate(page):
                paper_id = str(paper.get("paper_id") or "")
                citations = (
                    paper.get("citations", {})
                    if isinstance(paper.get("citations"), Mapping)
                    else {}
                )
                bibliography = (
                    citations.get("bibliography", {})
                    if isinstance(citations, Mapping)
                    else {}
                )

                # Read existing failure for attempt_count tracking
                governance = (
                    paper.get("governance", {})
                    if isinstance(paper.get("governance"), Mapping)
                    else {}
                )
                existing_failure = (
                    governance.get("module_failures", {}).get("citation_matching")
                    if isinstance(governance, Mapping)
                    else None
                )
                if isinstance(existing_failure, dict) and not existing_failure:
                    existing_failure = None

                paper_index = processed_count + failed_count + 1

                with scoped_log_context(**module_context, paper_index=paper_index):
                    blocks: dict[str, Any]
                    try:
                        result_block = worker.process_paper(paper_id, bibliography)

                        blocks = {
                            "citations.resolved_citations": result_block.model_dump(),
                            "audit.last_updated_at": datetime.now(UTC),
                            "audit.last_updated_by_run_id": run_id,
                            "governance.module_completion.citation_matching": True,
                        }

                        patches.append({"paper_id": paper_id, "blocks": blocks})
                        processed_count += 1
                    except Exception as exc:
                        error_type, error_code, attempt_count = self._classify_error(
                            exc,
                            paper_id=paper_id,
                            existing_failure=existing_failure,
                        )

                        blocks = {
                            "audit.last_updated_at": datetime.now(UTC),
                            "audit.last_updated_by_run_id": run_id,
                            "governance.module_completion.citation_matching": (
                                True if error_type == FailureType.TERMINAL else False
                            ),
                            "governance.module_failures.citation_matching": {
                                "error_type": error_type,
                                "error_code": error_code,
                                "message": f"{type(exc).__name__}: {exc}",
                                "failed_at": datetime.now(UTC),
                                "attempt_count": attempt_count,
                            },
                        }
                        patches.append({"paper_id": paper_id, "blocks": blocks})
                        failed_count += 1

                        with scoped_log_context(
                            **module_context,
                            paper_id=paper_id,
                            paper_index=paper_index,
                        ):
                            logger.error(
                                "citation_matching failed for paper.",
                                extra=build_event_extra(
                                    event="stage5_citation_matching_failed",
                                    status="failed",
                                    paper_id=paper_id,
                                    error_class=type(exc).__name__,
                                    error_message=str(exc),
                                    error_type=error_type,
                                ),
                            )

            # ── 5. Phase 4 — Bulk Patch ────────────────────────────────

            if patches:
                try:
                    self.paper_repo.bulk_patch_blocks(patches)
                except Exception as exc:
                    with scoped_log_context(**module_context):
                        logger.error(
                            "Bulk patch batch failed.",
                            extra=build_event_extra(
                                event="stage5_citation_matching_bulk_patch_failed",
                                status="failed",
                                batch_index=page_index,
                                patches_count=len(patches),
                                error_class=type(exc).__name__,
                                error_message=str(exc),
                            ),
                        )
                    failed_count += len(patches)
                    processed_count -= len(patches)

            last_seen_id = page[-1].get("_id")

        # ── 6. Completion ──────────────────────────────────────────────

        papers_total = processed_count + failed_count

        message = (
            f"Citation matching complete: "
            f"{processed_count} processed, "
            f"{failed_count} failed."
        )

        with scoped_log_context(**module_context):
            logger.info(
                message,
                extra=build_event_extra(
                    event="stage5_citation_matching_workflow_completed",
                    status="completed",
                    execution_mode=mode.value,
                    processed_count=processed_count,
                    failed_count=failed_count,
                    papers_total=papers_total,
                ),
            )

        return {
            "processed_count": processed_count,
            "failed_count": failed_count,
            "message": message,
        }
