"""CSO secondary enrichment workflow orchestration glue."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timezone
from typing import Any, Literal

import pydantic
from pydantic import BaseModel
import pymongo.errors

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.raw_response_repository import (
    RawResponseRepository,
)
from skg_pipeline.modules.stage2_secondary.cso_enrichment import worker

logger = get_logger(__name__)


class CsoEnrichmentWorkflow(BaseWorkflow):
    """Coordinate projected reads, worker execution, and persistence."""

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        paper_repo: PaperRepository,
        raw_repo: RawResponseRepository,
    ) -> None:
        self.runtime_config = runtime_config
        self.paper_repo = paper_repo
        self.raw_repo = raw_repo

    @staticmethod
    def _projected_papers(
        papers: Iterable[Mapping[str, Any]],
    ) -> Iterator[dict[str, Any]]:
        """Normalize repository projections for worker input contract.

        Extracts from each projected document:
        - ``paper_id``: identity for patching
        - ``core_title``: source title (from ``core.title``)
        - ``core_abstract``: source abstract (from ``core.abstract``)
        - ``core_keywords``: source keywords (from ``core.keywords``)
        - ``audit_job_id``: job scope identifier
        - ``gov_module_completion``: raw ``module_completion`` dict from governance
        - ``gov_module_failures``: raw ``module_failures`` dict from governance
          (used by ``execute()`` for attempt-count escalation in error classification)
        """
        for paper in papers:
            core = paper.get("core") if isinstance(paper.get("core"), Mapping) else {}
            core_title = ""
            core_abstract = ""
            core_keywords: Any = []

            if isinstance(core, Mapping):
                title_value = core.get("title")
                abstract_value = core.get("abstract")
                keywords_value = core.get("keywords")
                if title_value is not None:
                    core_title = str(title_value)
                if abstract_value is not None:
                    core_abstract = str(abstract_value)
                core_keywords = keywords_value

            gov = paper.get("governance", {})
            if not isinstance(gov, Mapping):
                gov = {}

            yield {
                "paper_id": str(paper.get("paper_id") or ""),
                "core_title": core_title,
                "core_abstract": core_abstract,
                "core_keywords": core_keywords,
                "audit_job_id": str(paper.get("audit", {}).get("job_id") or ""),
                "gov_module_completion": gov.get("module_completion", {}),
                "gov_module_failures": gov.get("module_failures", {}),
            }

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
                merged[key] = CsoEnrichmentWorkflow._merge_config_defaults(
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
    def _build_query_filter(
        job_id: str | None,
        *,
        execution_mode: ExecutionMode,
    ) -> dict[str, Any]:
        """Build query filter per PESSM-00 §4.2 with dual-read fallback.

        RUN / CONTINUE:
            PESSM branch selects papers with ``module_completion=False`` and
            no TERMINAL failure. Legacy fallback selects pre-PESSM papers
            that haven't been processed yet (``semantics.cso_topics`` absent).

        REPROCESS:
            Uses job_id only — control-plane already reset by engine.
        """
        if execution_mode == ExecutionMode.REPROCESS:
            return {"audit.job_id": job_id}

        return {
            "audit.job_id": job_id,
            "$or": [
                {
                    # Branch 1 (PESSM control-plane present):
                    # Select papers where module_completion exists AND is not True,
                    # AND no TERMINAL failure recorded.
                    "governance.module_completion.cso_enrichment": {"$exists": True, "$ne": True},
                    "governance.module_failures.cso_enrichment.error_type": {"$ne": "TERMINAL"},
                },
                {
                    # Branch 2 (Legacy — pre-PESSM papers):
                    # Select papers that do NOT have the control-plane field at all
                    # AND do NOT have cso_topics populated.
                    "governance.module_completion.cso_enrichment": {"$exists": False},
                    "semantics.cso_topics": {"$exists": False},
                },
            ],
        }

    @staticmethod
    def _mode_policy_label(execution_mode: ExecutionMode) -> str:
        """Expose query policy branch for audit/debug logs.

        Returns:
            ``"reprocess_job_scope_only"`` for REPROCESS mode,
            ``"forward_pending_enrichment"`` for RUN/CONTINUE (PESSM dual-read).
        """
        if execution_mode == ExecutionMode.REPROCESS:
            return "reprocess_job_scope_only"
        return "forward_pending_enrichment"

    @staticmethod
    def _patch_control_plane(
        paper_id: str,
        status: Literal["success", "transient", "terminal"],
        error_details: dict | None = None,
    ) -> dict[str, Any]:
        """Build per-paper control-plane patch as flat dot-notation dict.

        CRITICAL: ALL keys MUST be flat dot-notation. NEVER use nested dicts.
        Nested dicts would wipe other modules' entries in the same block during
        MongoDB ``$set`` operation. See design spec §6.3.3 for rationale.

        Output contract:

        ``"success"``:
            ``{"module_completion.cso_enrichment": True}``

        ``"transient"``:
            ``{
                "module_completion.cso_enrichment": False,
                "module_failures.cso_enrichment.error_type": FailureType.TRANSIENT.value,
                "module_failures.cso_enrichment.error_code": "...",
                "module_failures.cso_enrichment.message": "...",
                "module_failures.cso_enrichment.failed_at": datetime.now(timezone.utc),
                "module_failures.cso_enrichment.attempt_count": <int>,
            }``

        ``"terminal"``:
            ``{
                "module_completion.cso_enrichment": True,
                "module_failures.cso_enrichment.error_type": FailureType.TERMINAL.value,
                ...  (same fields as transient)
            }``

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
                "module_completion.cso_enrichment": True,
            }

        if status == "transient":
            details = error_details or {}
            return {
                "module_completion.cso_enrichment": False,
                "module_failures.cso_enrichment.error_type": FailureType.TRANSIENT.value,
                "module_failures.cso_enrichment.error_code": str(
                    details.get("error_code", "UNKNOWN")
                ),
                "module_failures.cso_enrichment.message": str(
                    details.get("message", "")
                ),
                "module_failures.cso_enrichment.failed_at": datetime.now(timezone.utc),
                "module_failures.cso_enrichment.attempt_count": int(
                    details.get("attempt_count", 1)
                ),
            }

        if status == "terminal":
            details = error_details or {}
            return {
                "module_completion.cso_enrichment": True,
                "module_failures.cso_enrichment.error_type": FailureType.TERMINAL.value,
                "module_failures.cso_enrichment.error_code": str(
                    details.get("error_code", "UNKNOWN")
                ),
                "module_failures.cso_enrichment.message": str(
                    details.get("message", "")
                ),
                "module_failures.cso_enrichment.failed_at": datetime.now(timezone.utc),
                "module_failures.cso_enrichment.attempt_count": int(
                    details.get("attempt_count", 1)
                ),
            }

        raise ValueError(f"Unknown status: {status}")

    @staticmethod
    def _classify_error(
        exc: BaseException,
        *,
        attempt_count: int,
        max_paper_retries: int = 3,
    ) -> FailureType:
        """Classify worker/upstream error as TRANSIENT or TERMINAL.

        Escalation gate checked FIRST: if ``attempt_count > max_paper_retries``
        (with default 3, attempts 1--3 are TRANSIENT, attempt 4 triggers TERMINAL).

        Args:
            exc: The caught exception from worker or infrastructure.
            attempt_count: Number of attempts made for this paper SO FAR
                (1-indexed: first failure = 1, second = 2, etc.). Read from
                ``module_failures[module].attempt_count`` + 1 each run.
            max_paper_retries: Maximum allowed attempts before escalation.
                With default 3, papers get 3 TRANSIENT chances (attempts 1--3);
                attempt 4 triggers TERMINAL.

        Returns:
            FailureType.TRANSIENT -- paper will be retried on next continue.
            FailureType.TERMINAL -- paper is isolated, promotion unblocked.
        """
        # --- Escalation gate (checked FIRST) ---
        if attempt_count > max_paper_retries:
            return FailureType.TERMINAL

        # --- Group D: Database (TRANSIENT) ---
        if isinstance(exc, pymongo.errors.ConnectionFailure):
            return FailureType.TRANSIENT
        if isinstance(exc, pymongo.errors.ServerSelectionTimeoutError):
            return FailureType.TRANSIENT

        # --- Group D: Database (TERMINAL) ---
        if isinstance(exc, pymongo.errors.OperationFailure):
            return FailureType.TERMINAL
        if isinstance(exc, pymongo.errors.BulkWriteError):
            return FailureType.TERMINAL

        # --- Group B: Process Pool (TRANSIENT) ---
        if isinstance(exc, BrokenProcessPool):
            return FailureType.TRANSIENT
        if isinstance(exc, OSError):  # e.g., EMFILE
            return FailureType.TRANSIENT
        if isinstance(exc, KeyboardInterrupt):
            return FailureType.TRANSIENT

        # --- Group A: Model & Package (TERMINAL) ---
        if isinstance(exc, (ImportError, ModuleNotFoundError)):
            return FailureType.TERMINAL
        if isinstance(exc, RuntimeError) and "not initialized" in str(exc):
            return FailureType.TERMINAL  # code contract violation

        # --- Group C: Data Construction (TERMINAL) ---
        if isinstance(exc, pydantic.ValidationError):
            return FailureType.TERMINAL

        # --- Group E: Configuration (TERMINAL) ---
        if isinstance(exc, (AttributeError, TypeError, ValueError)):
            return FailureType.TERMINAL

        # --- Group F: Resource (TERMINAL) ---
        if isinstance(exc, MemoryError):
            return FailureType.TERMINAL

        # --- Fail-safe default: unknown -> TERMINAL ---
        return FailureType.TERMINAL

    def execute(
        self,
        job_id: str | None,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        """Execute CSO enrichment from projected papers through persisted batches.

        Args:
            job_id: Batch-scoped job identifier. Process only papers with
                matching ``audit.job_id``.
            run_id: Pipeline run identifier used for audit/update tracking.
            config: Module configuration for ``cso_enrichment`` with supported keys:
                - ``batch_size`` (int, optional): micro-batch size for projection reads
                  and write flushes. Default: 100.
                - ``limit`` (int | None, optional): maximum number of papers to process.
                  Default: None (no cap).
                - ``workers`` (int, optional): worker process count for local model
                  inference. Default: 4.
                Runtime defaults are loaded from
                ``config/runtime/stages/enrich.yaml`` at key
                ``cso_enrichment``; this ``config`` payload acts as runtime override.

        Returns:
            dict[str, Any]: Execution metrics:
                ``processed_count``, ``failed_count``, and ``message``.
        """
        runtime_defaults = self._materialize_stage_defaults(
            self.runtime_config.stages.enrich.cso_enrichment
        )
        effective_config = self._merge_config_defaults(runtime_defaults, config or {})

        mode = resolve_execution_mode(effective_config)

        # --- Enabled guard ---
        if not effective_config.get("enabled", False):
            logger.info(
                "CSO enrichment workflow skipped — module disabled by config.",
                extra=build_event_extra(
                    event="stage2_cso_enrichment_workflow_skipped",
                    status="skipped",
                    reason="disabled_by_config",
                    execution_mode=mode.value,
                ),
            )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": "Module disabled by config",
            }

        mode_policy = self._mode_policy_label(mode)
        logger.info(
            "CSO enrichment workflow started.",
            extra=build_event_extra(
                event="stage2_cso_enrichment_workflow_started",
                status="started",
                execution_mode=mode.value,
                mode_policy=mode_policy,
            ),
        )
        query_filter = self._build_query_filter(job_id=job_id, execution_mode=mode)
        logger.info(
            "CSO enrichment query filter resolved.",
            extra=build_event_extra(
                event="stage2_cso_enrichment_query_filter_resolved",
                status="completed",
                execution_mode=mode.value,
            ),
        )
        projection_fields = [
            "paper_id",
            "core.title", "core.abstract", "core.keywords",
            "audit.job_id",
            "governance.module_completion",      # PESSM: attempt-count source
            "governance.module_failures",         # PESSM: attempt-count source
        ]
        batch_size = int(effective_config.get("batch_size", 100))
        projected_cursor = self.paper_repo.find_projections(
            query_filter=query_filter,
            fields=projection_fields,
            batch_size=batch_size,
        )

        processed_count = 0
        failed_count = 0
        limit_val = effective_config.get("limit")
        total_count = None if limit_val is None else max(0, int(limit_val))

        try:
            with scoped_log_context(
                pipeline_run_id=run_id,
                job_id=job_id,
                stage="stage2_secondary",
                module_name="cso_enrichment",
                execution_mode=mode.value,
            ):
                logger.info(
                    "CSO enrichment projection cursor opened.",
                    extra=build_event_extra(
                        event="stage2_cso_enrichment_projection_batch_loaded",
                        status="started",
                        batch_size=batch_size,
                        total_count=total_count,
                    ),
                )

                # Materialize projected papers to build error-lookup index
                projected_paper_list = list(
                    self._projected_papers(projected_cursor)
                )
                projected_paper_map: dict[str, dict[str, Any]] = {
                    p["paper_id"]: p for p in projected_paper_list
                }

                for batch in worker.process_batch(
                    projected_papers=iter(projected_paper_list),
                    job_id=job_id,
                    run_id=run_id,
                    config=effective_config,
                    batch_size=batch_size,
                    limit=effective_config.get("limit"),
                    workers=int(effective_config.get("workers", 4)),
                    offset=processed_count,
                ):
                    raw_domain = batch.get("domain_data", [])
                    raw_responses = batch.get("raw_responses", [])
                    errors_raw = batch.get("errors", [])
                    # --- Handle raw_responses (audit trail) ---
                    if raw_responses:
                        self.raw_repo.insert_responses(raw_responses)

                    # --- Build domain_data with control-plane patches ---
                    domain_data: list[dict[str, Any]] = []

                    # Phase 1: Successful papers — attach control-plane
                    for paper_data in raw_domain:
                        governance_patch = self._patch_control_plane(
                            paper_id=paper_data["paper_id"],
                            status="success",
                        )
                        blocks = paper_data.get("blocks")
                        if not isinstance(blocks, dict):
                            blocks = {}
                        existing_gov = blocks.get("governance", {})
                        if not isinstance(existing_gov, dict):
                            existing_gov = {}
                        existing_gov.update(governance_patch)
                        blocks["governance"] = existing_gov
                        paper_data["blocks"] = blocks
                        domain_data.append(paper_data)

                        # Log per-paper completion
                        topics = (
                            blocks.get("semantics", {}).get("cso_topics", [])
                            if isinstance(blocks.get("semantics"), Mapping)
                            else []
                        )
                        logger.info(
                            "CSO enrichment paper completed.",
                            extra=build_event_extra(
                                event="stage2_cso_enrichment_paper_completed",
                                status="completed",
                                paper_id=paper_data["paper_id"],
                                topics_count=len(topics) if isinstance(topics, list) else 0,
                            ),
                        )

                    # Phase 2: Failed papers — classify and attach control-plane
                    for error_entry in errors_raw:
                        error_paper_id = error_entry["paper_id"]
                        exc = error_entry["error"]
                        error_code = error_entry.get("error_code", "UNKNOWN")

                        # Read existing attempt count from projected paper data
                        projected = projected_paper_map.get(error_paper_id, {})
                        gov_failures = projected.get("gov_module_failures", {})
                        existing_attempt = 0
                        if isinstance(gov_failures, Mapping):
                            cso_failure_entry = gov_failures.get(
                                "cso_enrichment", {}
                            )
                            if isinstance(cso_failure_entry, Mapping):
                                existing_attempt = cso_failure_entry.get(
                                    "attempt_count", 0
                                )
                        current_attempt = int(existing_attempt) + 1

                        # Classify error
                        failure_type = self._classify_error(
                            exc=exc,
                            attempt_count=current_attempt,
                            max_paper_retries=int(
                                effective_config.get("max_paper_retries", 3)
                            ),
                        )

                        error_details = {
                            "error_code": error_code,
                            "message": str(exc),
                            "attempt_count": current_attempt,
                        }

                        if failure_type == FailureType.TERMINAL:
                            governance_patch = self._patch_control_plane(
                                paper_id=error_paper_id,
                                status="terminal",
                                error_details=error_details,
                            )
                            logger.info(
                                "CSO enrichment paper failed terminal.",
                                extra=build_event_extra(
                                    event="stage2_cso_enrichment_paper_failed_terminal",
                                    status="failed",
                                    paper_id=error_paper_id,
                                    error_code=error_code,
                                    error_class=exc.__class__.__name__,
                                    error_message=str(exc)[:200],
                                    attempt_count=current_attempt,
                                ),
                            )
                        else:
                            governance_patch = self._patch_control_plane(
                                paper_id=error_paper_id,
                                status="transient",
                                error_details=error_details,
                            )
                            logger.info(
                                "CSO enrichment paper failed transient.",
                                extra=build_event_extra(
                                    event="stage2_cso_enrichment_paper_failed_transient",
                                    status="failed",
                                    paper_id=error_paper_id,
                                    error_code=error_code,
                                    error_class=exc.__class__.__name__,
                                    error_message=str(exc)[:200],
                                    attempt_count=current_attempt,
                                ),
                            )

                        # Create governance-only entry for this failed paper
                        domain_data.append({
                            "paper_id": error_paper_id,
                            "blocks": {"governance": governance_patch},
                        })

                    # Phase 3: Persist via bulk_patch_blocks
                    if domain_data:
                        self.paper_repo.bulk_patch_blocks(domain_data)
                        processed_count += len(raw_domain)
                        failed_count += len(errors_raw)

                    logger.info(
                        "CSO enrichment batch persisted.",
                        extra=build_event_extra(
                            event="stage2_cso_enrichment_batch_persisted",
                            status="completed",
                            processed_count=processed_count,
                            failed_count=failed_count,
                            domain_data_count=len(raw_domain),
                            raw_response_count=len(raw_responses),
                            # failed_count already captures error count — consistent with PESSM governance
                            current_index=processed_count,
                            total_count=total_count,
                        ),
                    )
        except BrokenProcessPool as exc:
            logger.warning(
                "CSO enrichment pool broken — partial flush completed.",
                extra=build_event_extra(
                    event="stage2_cso_enrichment_pool_broken",
                    status="failed",
                    processed_count=processed_count,
                    failed_count=failed_count,
                    error_class="BrokenProcessPool",
                    error_message=str(exc),
                ),
            )
            # Re-raise for engine / T-05 to handle remaining-paper TRANSIENT marking
            raise
        except Exception as exc:
            logger.error(
                "CSO enrichment workflow failed.",
                extra=build_event_extra(
                    event="stage2_cso_enrichment_workflow_failed",
                    status="failed",
                    processed_count=processed_count,
                    failed_count=failed_count,
                    error_class=exc.__class__.__name__,
                    error_message=str(exc),
                ),
            )
            raise

        message = (
            "Completed cso_enrichment: "
            f"processed={processed_count}, failed={failed_count}"
        )
        logger.info(
            "CSO enrichment workflow completed.",
            extra=build_event_extra(
                event="stage2_cso_enrichment_workflow_completed",
                status="completed",
                processed_count=processed_count,
                failed_count=failed_count,
                current_index=processed_count,
                total_count=total_count if total_count is not None else processed_count,
                summary_message=message,
            ),
        )

        return {
            "processed_count": processed_count,
            "failed_count": failed_count,
            "message": message,
        }
