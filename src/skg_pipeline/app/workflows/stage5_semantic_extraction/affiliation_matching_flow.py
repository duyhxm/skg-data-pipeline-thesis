"""Stage 5 affiliation matching workflow orchestration."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger, scoped_log_context
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_matching import (
    AffiliationMatchingWorker,
)

logger = get_logger(__name__)


class AffiliationMatchingWorkflow(BaseWorkflow):
    """Coordinate projection reads, matching worker execution, and patch writes."""

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        paper_repo: PaperRepository,
    ) -> None:
        self.runtime_config = runtime_config
        self.paper_repo = paper_repo

    @staticmethod
    def _merge_config_defaults(
        defaults: Mapping[str, Any],
        overrides: Mapping[str, Any],
    ) -> dict[str, Any]:
        merged: dict[str, Any] = dict(defaults)
        for key, value in overrides.items():
            base_value = merged.get(key)
            if isinstance(base_value, Mapping) and isinstance(value, Mapping):
                merged[key] = AffiliationMatchingWorkflow._merge_config_defaults(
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

    @staticmethod
    def _build_query_filter(
        *,
        job_id: str | None,
        execution_mode: ExecutionMode,
    ) -> dict[str, Any]:
        query_filter: dict[str, Any] = {
            "affiliations.extracted_affiliations": {"$ne": {}},
            "$or": [
                {"affiliations.author_affiliation_links": {"$exists": False}},
                {"affiliations.author_affiliation_links": {"$size": 0}},
            ],
        }
        if execution_mode == ExecutionMode.CONTINUE and job_id is not None:
            query_filter["audit.job_id"] = job_id
        elif execution_mode in (ExecutionMode.RUN, ExecutionMode.REPROCESS) and job_id is not None:
            query_filter["audit.job_id"] = job_id
        return query_filter

    def execute(
        self,
        job_id: str | None,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        runtime_defaults = self._materialize_stage_defaults(
            self.runtime_config.stages.semantic.affiliation_matching
        )
        effective_config = self._merge_config_defaults(runtime_defaults, config or {})
        mode = resolve_execution_mode(effective_config)
        query_filter = self._build_query_filter(job_id=job_id, execution_mode=mode)

        projection_fields = [
            "paper_id",
            "core.authors",
            "affiliations.extracted_affiliations",
            "affiliations.extracted_authors",
            "affiliations.author_affiliation_links",
        ]
        projected_papers = list(
            self.paper_repo.find_projections(
                query_filter=query_filter,
                fields=projection_fields,
                batch_size=int(effective_config.get("batch_size", 100)),
            )
        )

        worker = AffiliationMatchingWorker(
            fuzzy_threshold=float(effective_config.get("fuzzy_threshold", 0.85)),
            positional_confidence=float(effective_config.get("positional_confidence", 0.6)),
            positional_min_similarity=float(
                effective_config.get("positional_min_similarity", 0.5)
            ),
        )

        module_context = {
            "pipeline_run_id": run_id,
            "stage": "semantic_extraction",
            "module_name": "affiliation_matching",
            "job_id": job_id,
        }
        with scoped_log_context(**module_context):
            logger.info(
                "affiliation_matching run started.",
                extra=build_event_extra(
                    event="stage5_affiliation_matching_workflow_started",
                    status="started",
                    execution_mode=mode.value,
                    papers_total=len(projected_papers),
                    batch_size=int(effective_config.get("batch_size", 100)),
                ),
            )

        processed_count = 0
        failed_count = 0

        for paper in projected_papers:
            paper_id = str(paper.get("paper_id") or "")
            affiliations = (
                paper.get("affiliations", {})
                if isinstance(paper.get("affiliations"), Mapping)
                else {}
            )
            core = paper.get("core", {}) if isinstance(paper.get("core"), Mapping) else {}
            extracted_authors = affiliations.get("extracted_authors") or []
            extracted_affiliations = affiliations.get("extracted_affiliations") or {}
            core_authors = core.get("authors") or []

            try:
                links = worker.match(
                    extracted_authors=extracted_authors,
                    extracted_affiliations=extracted_affiliations,
                    core_authors=core_authors,
                    paper_id=paper_id,
                )

                blocks: dict[str, Any] = {
                    "affiliations.author_affiliation_links": links,
                    "audit.last_updated_at": datetime.now(UTC).isoformat(),
                    "audit.last_updated_by_run_id": run_id,
                }

                self.paper_repo.bulk_patch_blocks(
                    [{"paper_id": paper_id, "blocks": blocks}]
                )
                processed_count += 1
            except Exception as exc:
                failed_count += 1
                with scoped_log_context(**module_context, paper_id=paper_id):
                    logger.error(
                        "affiliation_matching failed for paper.",
                        extra=build_event_extra(
                            event="stage5_affiliation_matching_failed",
                            status="failed",
                            paper_id=paper_id,
                            error_class=type(exc).__name__,
                            error_message=str(exc),
                        ),
                    )

        message = (
            "Completed affiliation_matching: "
            f"processed={processed_count}, failed={failed_count}"
        )
        with scoped_log_context(**module_context):
            logger.info(
                message,
                extra=build_event_extra(
                    event="stage5_affiliation_matching_workflow_completed",
                    status="completed",
                    execution_mode=mode.value,
                    processed_count=processed_count,
                    failed_count=failed_count,
                    papers_total=len(projected_papers),
                ),
            )

        return {
            "processed_count": processed_count,
            "failed_count": failed_count,
            "message": message,
        }
