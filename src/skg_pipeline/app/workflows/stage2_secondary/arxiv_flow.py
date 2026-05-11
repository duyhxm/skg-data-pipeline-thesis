"""ArXiv secondary enrichment workflow orchestration glue."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime, timezone
from typing import Any, Literal

import httpx
import pydantic
import pymongo
from pydantic import BaseModel

from skg_pipeline.modules.stage2_secondary.arxiv_enrichment.client import (
    ArxivRateLimitExceededError,
)

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.app.orchestrators.error_taxonomy import FatalPipelineError
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.raw_response_repository import (
    RawResponseRepository,
)
from skg_pipeline.modules.stage2_secondary.arxiv_enrichment import worker

logger = get_logger(__name__)


class ArxivEnrichmentWorkflow(BaseWorkflow):
    """Coordinate projected reads, worker execution, and persistence."""

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        paper_repo: PaperRepository,
        raw_repo: RawResponseRepository,
        shutdown: ShutdownCoordinator | None = None,
    ) -> None:
        self.runtime_config = runtime_config
        self.paper_repo = paper_repo
        self.raw_repo = raw_repo
        self.shutdown = shutdown

    def _shutdown_requested(self) -> bool:
        return self.shutdown is not None and self.shutdown.is_shutdown_requested()

    @staticmethod
    def _projected_papers(
        papers: Iterable[Mapping[str, Any]],
    ) -> Iterator[dict[str, Any]]:
        """Normalize repository projections for worker input contract."""
        for paper in papers:
            core = paper.get("core") if isinstance(paper.get("core"), Mapping) else {}
            core_title = ""
            core_authors: list[Any] = []

            if isinstance(core, Mapping):
                title_value = core.get("title")
                if title_value is not None:
                    core_title = str(title_value)
                authors_value = core.get("authors")
                if isinstance(authors_value, list):
                    core_authors = authors_value

            yield {
                "paper_id": str(paper.get("paper_id") or ""),
                "core_title": core_title,
                "core_authors": core_authors,
                "source_raw_references": (
                    paper.get("source", {}).get("raw_references", {})
                    if isinstance(paper.get("source"), Mapping)
                    else {}
                ),
            }

    @staticmethod
    def _get_match_status(raw_response: Any) -> str:
        """Extract match status from RawResponseDocument payload safely."""
        payload = (
            raw_response.response_payload
            if hasattr(raw_response, "response_payload")
            else None
        )
        if not isinstance(payload, Mapping):
            return "ERROR"
        match_result = payload.get("match_result")
        if not isinstance(match_result, Mapping):
            return "ERROR"
        status = match_result.get("match_status")
        return str(status) if status else "ERROR"

    @staticmethod
    def _merge_config_defaults(
        defaults: Mapping[str, Any],
        overrides: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Deep-merge override config onto runtime defaults."""
        merged: dict[str, Any] = dict(defaults)
        for key, value in overrides.items():
            base_value = merged.get(key)
            if isinstance(base_value, Mapping) and isinstance(value, Mapping):
                merged[key] = ArxivEnrichmentWorkflow._merge_config_defaults(
                    base_value,
                    value,
                )
                continue
            merged[key] = value
        return merged

    @staticmethod
    def _materialize_stage_defaults(stage_payload: Any) -> dict[str, Any]:
        """Normalize stage config defaults from either model or raw mapping."""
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
    def _patch_control_plane(
        paper_id: str,
        status: Literal["success", "transient", "terminal"],
        error_details: dict | None = None,
    ) -> dict[str, Any]:
        """Build per-paper control-plane patch for bulk_patch_blocks.

        Returns a flat dict with dot-notation keys for the governance block.
        Dot-notation is REQUIRED to avoid wiping module_completion entries
        written by OTHER modules (e.g., cso_enrichment). See §6.3.5.

        Output contract:

        ``"success"``:
            ``{"module_completion.arxiv_enrichment": True}``

        ``"transient"``:
            ``{"module_completion.arxiv_enrichment": False,
               "module_failures.arxiv_enrichment.error_type": FailureType.TRANSIENT.value,
               "module_failures.arxiv_enrichment.error_code": "<code>",
               "module_failures.arxiv_enrichment.message": "<message>",
               "module_failures.arxiv_enrichment.failed_at": datetime.now(timezone.utc),
               "module_failures.arxiv_enrichment.attempt_count": <int>}``

        ``"terminal"``:
            ``{"module_completion.arxiv_enrichment": True,
               "module_failures.arxiv_enrichment.error_type": FailureType.TERMINAL.value,
               ...}``

        Args:
            paper_id: Paper identifier (for logging, not in output).
            status: One of ``"success"``, ``"transient"``, ``"terminal"``.
            error_details: Required for ``"transient"`` and ``"terminal"``.
                Must contain: ``error_code`` (str), ``message`` (str),
                ``attempt_count`` (int).

        Returns:
            Flat dict with dot-notation governance keys, ready to be merged
            into ``blocks["governance"]`` for ``bulk_patch_blocks``.
        """
        if status == "success":
            return {
                "module_completion.arxiv_enrichment": True,
            }

        error_type = (
            FailureType.TRANSIENT.value
            if status == "transient"
            else FailureType.TERMINAL.value
        )
        module_completion_value = status == "terminal"

        details = error_details or {}

        return {
            "module_completion.arxiv_enrichment": module_completion_value,
            "module_failures.arxiv_enrichment.error_type": error_type,
            "module_failures.arxiv_enrichment.error_code": str(
                details.get("error_code", "UNKNOWN")
            ),
            "module_failures.arxiv_enrichment.message": str(
                details.get("message", "")
            ),
            "module_failures.arxiv_enrichment.failed_at": datetime.now(timezone.utc),
            "module_failures.arxiv_enrichment.attempt_count": int(
                details.get("attempt_count", 1)
            ),
        }

    @staticmethod
    def _classify_error(
        exc: Exception,
        *,
        attempt_count: int,
        max_paper_retries: int = 3,
    ) -> FailureType:
        """Classify worker/upstream error as TRANSIENT or TERMINAL.

        Args:
            exc: The caught exception from worker processing.
            attempt_count: Current attempt count for this paper (from existing
                ``module_failures[module].attempt_count``, incremented each run).
            max_paper_retries: Maximum runs a paper can fail transiently before
                escalation to TERMINAL.

        Returns:
            FailureType.TRANSIENT — paper will be retried on next continue.
            FailureType.TERMINAL — paper is isolated, promotion unblocked.
        """
        # --- Escalation gate (checked FIRST) ---
        if attempt_count >= max_paper_retries:
            return FailureType.TERMINAL

        # --- Classification by exception type ---
        if isinstance(exc, KeyboardInterrupt):
            return FailureType.TRANSIENT

        if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError)):
            return FailureType.TRANSIENT

        if isinstance(exc, ConnectionError):
            return FailureType.TRANSIENT

        # arxiv.HTTPError has .status attribute
        if hasattr(exc, "status"):
            status = exc.status
            if status == 429 or (500 <= status < 600):
                return FailureType.TRANSIENT
            return FailureType.TERMINAL  # 4xx (except 429)

        if isinstance(exc, pymongo.errors.ConnectionFailure):
            return FailureType.TRANSIENT

        if isinstance(exc, ArxivRateLimitExceededError):
            return FailureType.TRANSIENT

        # Deterministic errors → TERMINAL
        if isinstance(exc, (pydantic.ValidationError, KeyError, TypeError, ValueError)):
            return FailureType.TERMINAL

        if isinstance(exc, (pymongo.errors.OperationFailure, pymongo.errors.BulkWriteError)):
            return FailureType.TERMINAL

        # --- Fail-safe default: unknown → TERMINAL ---
        return FailureType.TERMINAL

    @staticmethod
    def _build_query_filter(
        job_id: str,
        *,
        execution_mode: ExecutionMode,
    ) -> dict[str, Any]:
        """Build query filter per PESSM-00 §4.2 with dual-read fallback.

        RUN / CONTINUE:
            PESSM branch selects papers with ``module_completion=False`` and
            no TERMINAL failure. Legacy fallback selects pre-PESSM papers
            that haven't been processed yet (``source.arxiv`` absent).

        REPROCESS:
            Uses job_id only — control-plane already reset by engine.
        """
        if execution_mode == ExecutionMode.REPROCESS:
            return {"audit.job_id": job_id}

        return {
            "audit.job_id": job_id,
            "$or": [
                {
                    "governance.module_completion.arxiv_enrichment": {"$exists": True, "$ne": True},
                    "governance.module_failures.arxiv_enrichment.error_type": {"$ne": "TERMINAL"},
                },
                {
                    "governance.module_completion.arxiv_enrichment": {"$exists": False},
                    "source.arxiv": {"$exists": False},
                },
            ],
        }

    @staticmethod
    def _mode_policy_label(execution_mode: ExecutionMode) -> str:
        """Expose query policy branch for audit/debug logs.

        Returns:
            ``\"reprocess_job_scope_only\"`` for REPROCESS mode,
            ``\"forward_pending_enrichment\"`` for RUN/CONTINUE (PESSM dual-read).
        """
        if execution_mode == ExecutionMode.REPROCESS:
            return "reprocess_job_scope_only"
        return "forward_pending_enrichment"

    def execute(
        self,
        job_id: str,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        """Execute arXiv enrichment from projected papers through persisted batches.

        Args:
            job_id: Batch-scoped job identifier. Process only papers with
                matching ``audit.job_id``.
            run_id: Pipeline run identifier used for audit/update tracking.
            config: Module configuration for ``arxiv_enrichment`` with supported keys:
                - ``batch_size`` (int, optional): micro-batch size for projection reads
                  and write flushes. Default: 100.
                - ``limit`` (int | None, optional): maximum number of papers to process.
                  Default: None (no cap).
                - ``matching`` (dict, optional): matcher override config. Supported keys:
                    ``title_weight``, ``author_weight``,
                    ``title_min_threshold``, ``author_min_threshold``,
                    ``final_score_threshold``, ``early_stop_threshold``,
                    ``ambiguous_margin``.
                Runtime defaults are loaded from
                ``config/runtime/stages/enrich.yaml`` at key
                ``arxiv_enrichment``; this ``config`` payload acts as runtime override.

        Notes:
            API retry/rate-limit policies are NOT read from ``config``. They are resolved
            from runtime API policy via
            ``runtime_config.resolve_api_policy(service_name="arxiv")``
            (source: ``config/runtime/apis/arxiv.yaml``).

        Returns:
            dict[str, Any]: Execution metrics:
                ``processed_count``, ``matched_count``, ``not_found_count``,
                ``failed_count``, and ``message``.
        """
        runtime_defaults = self._materialize_stage_defaults(
            self.runtime_config.stages.enrich.arxiv_enrichment
        )
        effective_config = self._merge_config_defaults(runtime_defaults, config or {})

        mode = resolve_execution_mode(effective_config)
        mode_policy = self._mode_policy_label(mode)
        logger.info(
            "ArXiv enrichment workflow started.",
            extra=build_event_extra(
                event="stage2_arxiv_enrichment_workflow_started",
                status="started",
                execution_mode=mode.value,
                mode_policy=mode_policy,
            ),
        )
        query_filter = self._build_query_filter(
            job_id=job_id,
            execution_mode=mode,
        )
        logger.info(
            "ArXiv enrichment query filter resolved.",
            extra=build_event_extra(
                event="stage2_arxiv_enrichment_query_filter_resolved",
                status="completed",
                execution_mode=mode.value,
            ),
        )

        projection_fields = [
            "paper_id",
            "core.title",
            "core.authors",
            "source.raw_references",
            "governance.module_completion.arxiv_enrichment",
            "governance.module_failures.arxiv_enrichment",
        ]
        api_policy = self.runtime_config.resolve_api_policy(service_name="arxiv")
        page_size = max(1, int(effective_config.get("batch_size", 100)))
        limit_config = effective_config.get("limit")
        global_limit = None if limit_config is None else max(0, int(limit_config))
        remaining = global_limit

        processed_count = 0
        matched_count = 0
        not_found_count = 0
        failed_count = 0
        interrupted = False
        page_index = 0
        total_count = 0

        last_seen_id: Any | None = None
        try:
            with scoped_log_context(
                pipeline_run_id=run_id,
                job_id=job_id,
                stage="stage2_secondary",
                module_name="arxiv_enrichment",
                execution_mode=mode.value,
            ):
                while True:
                    if self._shutdown_requested():
                        interrupted = True
                        break
                    if remaining is not None and remaining <= 0:
                        break

                    page = self.paper_repo.find_projection_page(
                        query_filter=query_filter,
                        fields=projection_fields,
                        page_size=page_size,
                        last_seen_id=last_seen_id,
                    )
                    if not page:
                        break

                    candidate_page = page
                    if remaining is not None:
                        candidate_page = page[:remaining]
                        if not candidate_page:
                            break
                    page_index += 1
                    logger.info(
                        "ArXiv projection page loaded.",
                        extra=build_event_extra(
                            event="stage2_arxiv_enrichment_projection_page_loaded",
                            status="completed",
                            page_index=page_index,
                            page_size=len(candidate_page),
                            remaining_count=remaining,
                        ),
                    )

                    # Build index of existing module_failures for attempt_count tracking
                    paper_failures_index: dict[str, dict[str, Any]] = {}
                    for raw_paper in candidate_page:
                        pid = str(raw_paper.get("paper_id") or "")
                        governance_raw = raw_paper.get("governance")
                        governance = (
                            governance_raw
                            if isinstance(governance_raw, Mapping)
                            else {}
                        )
                        failures_raw = governance.get("module_failures") if isinstance(governance, Mapping) else {}
                        failures = failures_raw if isinstance(failures_raw, Mapping) else {}
                        arxiv_failures = failures.get("arxiv_enrichment")
                        if isinstance(arxiv_failures, Mapping):
                            paper_failures_index[pid] = dict(arxiv_failures)
                        else:
                            paper_failures_index[pid] = {}

                    page_processed_count = 0
                    for batch in worker.process_batch(
                        projected_papers=self._projected_papers(candidate_page),
                        job_id=job_id,
                        run_id=run_id,
                        config=effective_config,
                        retry_config=api_policy.retry,
                        rate_limit_config=api_policy.rate_limit,
                        matching_config=effective_config.get("matching"),
                        batch_size=page_size,
                        limit=len(candidate_page),
                        offset=total_count,
                    ):
                        if self._shutdown_requested():
                            interrupted = True
                            break
                        domain_data = batch.get("domain_data", [])
                        raw_responses = batch.get("raw_responses", [])
                        errors = batch.get("errors", [])
                        interrupted = interrupted or bool(batch.get("interrupted", False))
                        # Track original domain length before adding error patches
                        original_domain_len = len(domain_data)
                        batch_error_count = 0

                        if domain_data or errors:
                            # Attach control-plane patches for successful papers
                            for item in domain_data:
                                item_blocks = item.get("blocks")
                                if not isinstance(item_blocks, dict):
                                    continue
                                governance_patch = self._patch_control_plane(
                                    paper_id=item["paper_id"],
                                    status="success",
                                )
                                existing_gov = item_blocks.get("governance", {})
                                if not isinstance(existing_gov, dict):
                                    existing_gov = {}
                                existing_gov.update(governance_patch)
                                item_blocks["governance"] = existing_gov

                            # Phase 3: Handle errors from worker with full error taxonomy
                            if errors:
                                for error_entry in errors:
                                    error_paper_id = error_entry["paper_id"]
                                    error = error_entry["error"]
                                    error_code = error_entry.get("error_code", "UNKNOWN")

                                    # Read existing attempt_count from pre-built index
                                    existing_failures = paper_failures_index.get(
                                        error_paper_id, {}
                                    )
                                    existing_attempt = (
                                        existing_failures.get("attempt_count", 0)
                                        if isinstance(existing_failures, Mapping)
                                        else 0
                                    )
                                    current_attempt = int(existing_attempt) + 1

                                    # Classify error using full taxonomy (§6.4.4)
                                    failure_type = self._classify_error(
                                        exc=error,
                                        attempt_count=current_attempt,
                                        max_paper_retries=int(
                                            effective_config.get("max_paper_retries", 3)
                                        ),
                                    )

                                    # Determine error_code if not already set
                                    if error_code == "UNKNOWN" and hasattr(error, "__class__"):
                                        error_code = error.__class__.__name__.upper()

                                    # Build governance patch based on classification
                                    if failure_type == FailureType.TERMINAL:
                                        governance_patch = self._patch_control_plane(
                                            paper_id=error_paper_id,
                                            status="terminal",
                                            error_details={
                                                "error_code": error_code,
                                                "message": str(error),
                                                "attempt_count": current_attempt,
                                            },
                                        )
                                        logger.info(
                                            "ArXiv enrichment paper failed terminal.",
                                            extra=build_event_extra(
                                                event="stage2_arxiv_enrichment_paper_failed_terminal",
                                                status="failed",
                                                paper_id=error_paper_id,
                                                error_code=error_code,
                                                error_class=error.__class__.__name__,
                                                error_message=str(error)[:200],
                                                attempt_count=current_attempt,
                                                failure_type=failure_type.value,
                                            ),
                                        )
                                    else:
                                        governance_patch = self._patch_control_plane(
                                            paper_id=error_paper_id,
                                            status="transient",
                                            error_details={
                                                "error_code": error_code,
                                                "message": str(error),
                                                "attempt_count": current_attempt,
                                            },
                                        )
                                        logger.info(
                                            "ArXiv enrichment paper failed transient.",
                                            extra=build_event_extra(
                                                event="stage2_arxiv_enrichment_paper_failed_transient",
                                                status="failed",
                                                paper_id=error_paper_id,
                                                error_code=error_code,
                                                error_class=error.__class__.__name__,
                                                error_message=str(error)[:200],
                                                attempt_count=current_attempt,
                                                failure_type=failure_type.value,
                                            ),
                                        )

                                    # Create governance-only patch for this failed paper
                                    domain_data.append({
                                        "paper_id": error_paper_id,
                                        "blocks": {"governance": governance_patch},
                                    })
                                    batch_error_count += 1

                            # Phase 4: Persist
                            self.paper_repo.bulk_patch_blocks(domain_data)

                            # Phase 5: Update counts
                            batch_processed = original_domain_len
                            page_processed_count += batch_processed + batch_error_count
                            processed_count += batch_processed
                            failed_count += batch_error_count
                            total_count += batch_processed + batch_error_count
                            if remaining is not None:
                                remaining -= batch_processed + batch_error_count

                        if raw_responses:
                            self.raw_repo.insert_responses(raw_responses)
                            for raw_response in raw_responses:
                                status = self._get_match_status(raw_response)
                                if status == "MATCHED":
                                    matched_count += 1
                                elif status in {"NOT_FOUND", "AMBIGUOUS"}:
                                    not_found_count += 1
                                else:
                                    failed_count += 1

                        logger.info(
                            "ArXiv enrichment batch persisted.",
                            extra=build_event_extra(
                                event="stage2_arxiv_enrichment_batch_persisted",
                                status="completed",
                                page_index=page_index,
                                processed_count=processed_count,
                                matched_count=matched_count,
                                not_found_count=not_found_count,
                                failed_count=failed_count,
                                current_index=processed_count,
                            ),
                        )

                    last_seen_id = candidate_page[-1].get("_id")
                    if page_processed_count < len(candidate_page):
                        # Worker can halt early on rate-limit/interrupt; stop safely.
                        interrupted = True
                        break
        except Exception as exc:
            logger.error(
                "ArXiv enrichment workflow failed.",
                extra=build_event_extra(
                    event="stage2_arxiv_enrichment_workflow_interrupted",
                    status="failed",
                    processed_count=processed_count,
                    error_class=exc.__class__.__name__,
                    error_message=str(exc),
                ),
            )
            raise

        if interrupted:
            if self._shutdown_requested():
                message = (
                    "ArXiv enrichment cooperatively interrupted by shutdown request; "
                    f"processed={processed_count}"
                )
                logger.warning(
                    message,
                    extra=build_event_extra(
                        event="stage2_arxiv_enrichment_workflow_interrupted",
                        status="interrupted",
                        processed_count=processed_count,
                        matched_count=matched_count,
                        not_found_count=not_found_count,
                        failed_count=failed_count,
                        shutdown_reason=self.shutdown.reason if self.shutdown else None,
                    ),
                )
                return {
                    "interrupted": True,
                    "processed_count": processed_count,
                    "failed_count": failed_count,
                    "message": message,
                    "shutdown_reason": self.shutdown.reason if self.shutdown else "",
                }
            logger.warning(
                "ArXiv enrichment workflow interrupted before processing all selected papers.",
                extra=build_event_extra(
                    event="stage2_arxiv_enrichment_workflow_interrupted",
                    status="failed",
                    processed_count=processed_count,
                    matched_count=matched_count,
                    not_found_count=not_found_count,
                    failed_count=failed_count,
                ),
            )
            raise FatalPipelineError(
                error_code="MODULE_INTERRUPTED",
                message=(
                    "ArXiv enrichment interrupted before processing all selected papers; "
                    f"processed={processed_count}"
                ),
            )

        message = (
            "Completed arxiv_enrichment: "
            f"processed={processed_count}, matched={matched_count}, "
            f"not_found={not_found_count}, failed={failed_count}"
        )
        logger.info(
            "ArXiv enrichment workflow completed.",
            extra=build_event_extra(
                event="stage2_arxiv_enrichment_workflow_completed",
                status="completed",
                processed_count=processed_count,
                matched_count=matched_count,
                not_found_count=not_found_count,
                failed_count=failed_count,
                total_count=processed_count,
                summary_message=message,
            ),
        )

        return {
            "processed_count": processed_count,
            "matched_count": matched_count,
            "not_found_count": not_found_count,
            "failed_count": failed_count,
            "message": message,
        }
