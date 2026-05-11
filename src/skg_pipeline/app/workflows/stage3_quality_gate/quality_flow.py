"""Quality gate workflow orchestration glue — PESSM v2.0."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.modules.stage3_quality_gate.quality_assurance import worker

logger = get_logger(__name__)


class QualityGateWorkflow(BaseWorkflow):
    """Coordinate projected reads, quality worker execution, and persistence."""

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        paper_repo: PaperRepository,
    ) -> None:
        self.runtime_config = runtime_config
        self.paper_repo = paper_repo

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------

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
                merged[key] = QualityGateWorkflow._merge_config_defaults(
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

    # ------------------------------------------------------------------
    # PESSM query filter (dual-read)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_query_filter(
        job_id: str | None,
        *,
        execution_mode: ExecutionMode,
    ) -> dict[str, Any]:
        """Build PESSM-only query filter for quality gate input selection.

        RUN / CONTINUE:
            Selects papers where ``module_completion.quality_gate`` is not True
            (absent or False) and ``module_failures.quality_gate.error_type``
            is not TERMINAL (absent or TRANSIENT).

            ``$ne: True`` on a missing field returns True (MongoDB semantics),
            so this matches both fresh papers (key absent) and retry papers
            (key = False). No legacy fallback is needed — all papers are now
            PESSM-aligned.

        REPROCESS:
            Uses job_id only — control-plane already reset by engine.
        """
        if execution_mode == ExecutionMode.REPROCESS:
            return {"audit.job_id": job_id}

        return {
            "audit.job_id": job_id,
            "governance.module_completion.quality_gate": {"$ne": True},
            "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
        }

    # ------------------------------------------------------------------
    # Control-plane patches
    # ------------------------------------------------------------------

    @staticmethod
    def _patch_control_plane(
        paper_id: str,
        status: Literal["passed", "failed"],
        issue_count: int = 0,
        issue_rules: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build per-paper control-plane patch as flat dot-notation dict.

        Quality gate has exactly two outcomes:
        - ``"passed"``: ``module_completion.quality_gate = True``
        - ``"failed"``: ``module_completion.quality_gate = True`` +
          ``module_failures.quality_gate = {TERMINAL, QC_FAILED, ...}``

        There is no TRANSIENT outcome for quality gate — the assessment
        is always complete. See design spec §6.3.1 for rationale.

        CRITICAL: ALL keys MUST be flat dot-notation. Never use nested dicts.
        Nested dicts would wipe other modules' entries in the same block during
        MongoDB ``$set`` operation. See design spec §6.3.3 for rationale.

        Args:
            paper_id: Paper identifier (for logging, not in output).
            status: ``"passed"`` or ``"failed"``.
            issue_count: Number of ERROR-level QC issues (for message).
            issue_rules: List of rule IDs that triggered ERROR-level failures.

        Returns:
            Flat dict with dot-notation governance keys, ready to be merged
            into ``blocks["governance"]`` for ``bulk_patch_blocks``.
        """
        if status == "passed":
            return {
                "module_completion.quality_gate": True,
            }

        if status == "failed":
            rules = issue_rules or []
            message = (
                f"Paper failed quality gate: {issue_count} ERROR-level issue(s)"
                f" ({', '.join(rules[:5])})"
                if rules
                else f"Paper failed quality gate: {issue_count} ERROR-level issue(s)"
            )
            return {
                "module_completion.quality_gate": True,
                "module_failures.quality_gate.error_type": FailureType.TERMINAL.value,
                "module_failures.quality_gate.error_code": "QC_FAILED",
                "module_failures.quality_gate.message": message,
                "module_failures.quality_gate.failed_at": datetime.now(timezone.utc),
                "module_failures.quality_gate.attempt_count": 1,
            }

        raise ValueError(f"Unknown status: {status}")

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    def execute(
        self,
        job_id: str | None,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        """Execute quality gate validations and persist governance updates.

        Args:
            job_id: Batch-scoped job identifier. Process only papers with
                matching ``audit.job_id``.
            run_id: Pipeline run identifier used for audit/update tracking.
            config: Module configuration for ``quality_gate.quality_assurance``
                with supported keys: ``batch_size`` (int, optional), ``enabled``
                (bool, optional), ``rules`` (dict, optional).
                Runtime defaults are loaded from
                ``config/runtime/stages/quality.yaml`` at key
                ``quality_gate.quality_assurance``; this ``config`` payload acts
                as runtime override.

        Returns:
            dict[str, Any]: Execution metrics:
                ``processed_count``, ``passed_count``, ``quarantined_count``,
                ``failed_count`` (always 0 for QG), and ``message``.
        """
        runtime_defaults = self._materialize_stage_defaults(
            self.runtime_config.stages.quality.stages.quality_gate.quality_assurance,
        )
        override_config = (
            config.get("quality_assurance", {})
            if isinstance(config.get("quality_assurance"), Mapping)
            else (config or {})
        )
        effective_config = self._merge_config_defaults(runtime_defaults, override_config)
        effective_config.setdefault("run_id", run_id)

        # Inject `enabled` from top-level config (NOT from quality_assurance sub-config).
        # Priority: 1) CLI --collectors-config, 2) YAML runtime config, 3) default False.
        # The `enabled` field lives on `QualityGateModuleConfig`, one level above
        # `quality_assurance`. Without this injection, `enabled` gets lost in the
        # config merge because `runtime_defaults` only dumps the sub-config.
        if isinstance(config, Mapping) and "enabled" in config:
            effective_config["enabled"] = config["enabled"]
        else:
            # Fallback to YAML runtime config
            effective_config["enabled"] = getattr(
                self.runtime_config.stages.quality.stages.quality_gate,
                "enabled",
                False,
            )

        mode = resolve_execution_mode(effective_config)

        # --------------------------------------------------------------
        # Enabled guard
        # --------------------------------------------------------------
        if not effective_config.get("enabled", False):
            logger.info(
                "Quality gate workflow skipped — module disabled by config.",
                extra=build_event_extra(
                    event="stage3_quality_gate_workflow_skipped",
                    status="skipped",
                    reason="disabled_by_config",
                    execution_mode=mode.value,
                ),
            )
            return {
                "processed_count": 0,
                "quarantined_count": 0,
                "passed_count": 0,
                "failed_count": 0,
                "message": "Module disabled by config",
            }

        # --------------------------------------------------------------
        # Mode-aware query and projection
        # --------------------------------------------------------------
        logger.info(
            "Quality gate workflow started.",
            extra=build_event_extra(
                event="stage3_quality_gate_workflow_started",
                status="started",
                execution_mode=mode.value,
                job_id=job_id,
            ),
        )

        query_filter = self._build_query_filter(
            job_id=job_id,
            execution_mode=mode,
        )
        projection_fields = [
            "paper_id",
            "core.title",
            "core.abstract",
            "core.authors",
            "core.publication_year",
            "core.keywords",
            "core.submission_status",
            "audit.job_id",
            "governance",
        ]
        batch_size = int(effective_config.get("batch_size", 500))
        projected_cursor = self.paper_repo.find_projections(
            query_filter=query_filter,
            fields=projection_fields,
            batch_size=batch_size,
        )
        batch_data = list(projected_cursor)

        if not batch_data:
            message = "Completed quality_gate: processed=0, quarantined=0, passed=0"
            logger.info(
                message,
                extra=build_event_extra(
                    event="stage3_quality_gate_workflow_completed",
                    status="completed",
                    execution_mode=mode.value,
                    processed_count=0,
                    quarantined_count=0,
                    passed_count=0,
                    failed_count=0,
                    summary_message=message,
                ),
            )
            return {
                "processed_count": 0,
                "quarantined_count": 0,
                "passed_count": 0,
                "failed_count": 0,
                "message": message,
            }

        # --------------------------------------------------------------
        # Worker execution
        # --------------------------------------------------------------
        try:
            with scoped_log_context(
                pipeline_run_id=run_id,
                job_id=job_id,
                stage="stage3_quality_gate",
                module_name="quality_gate",
                execution_mode=mode.value,
            ):
                patch_payloads = worker.process_batch(
                    batch_data=batch_data,
                    config=effective_config,
                    paper_repo=self.paper_repo,
                )

                # -------------------------------------------------------
                # Attach control-plane patches to worker output
                # -------------------------------------------------------
                if patch_payloads:
                    for payload in patch_payloads:
                        qc_passed = payload.get("qc_passed", True)
                        paper_id = payload.get("paper_id", "")

                        # Count ERROR issues for logging / message
                        governance_block = payload.get("blocks", {}).get(
                            "governance", {}
                        )
                        qc_issues = (
                            governance_block.get("qc_issues", [])
                            if isinstance(governance_block, dict)
                            else []
                        )
                        issue_count = (
                            len(qc_issues) if isinstance(qc_issues, list) else 0
                        )

                        # Extract issue rules for message
                        issue_rules: list[str] = []
                        if isinstance(qc_issues, list):
                            for issue in qc_issues:
                                rule_id = (
                                    issue.get("rule_id", "")
                                    if isinstance(issue, dict)
                                    else ""
                                )
                                if rule_id:
                                    issue_rules.append(rule_id)

                        if qc_passed:
                            gov_patch = self._patch_control_plane(
                                paper_id=paper_id,
                                status="passed",
                            )
                        else:
                            gov_patch = self._patch_control_plane(
                                paper_id=paper_id,
                                status="failed",
                                issue_count=issue_count,
                                issue_rules=issue_rules,
                            )

                        # Merge control-plane patches into governance block
                        blocks = payload.get("blocks", {})
                        if not isinstance(blocks, dict):
                            blocks = {}
                        gov_block = blocks.get("governance", {})
                        if not isinstance(gov_block, dict):
                            gov_block = {}
                        gov_block.update(gov_patch)  # dot-notation keys merged safely
                        blocks["governance"] = gov_block
                        payload["blocks"] = blocks

                        # Per-paper structured logging
                        logger.info(
                            "Quality gate paper completed.",
                            extra=build_event_extra(
                                event="stage3_quality_gate_paper_completed",
                                status="completed",
                                paper_id=paper_id,
                                passed=qc_passed,
                                issue_count=issue_count,
                            ),
                        )

                        if not qc_passed:
                            logger.info(
                                "Quality gate paper isolated.",
                                extra=build_event_extra(
                                    event="stage3_quality_gate_paper_isolated",
                                    status="completed",
                                    paper_id=paper_id,
                                    error_code="QC_FAILED",
                                    issue_count=issue_count,
                                ),
                            )

                    # ---------------------------------------------------
                    # Persist
                    # ---------------------------------------------------
                    self.paper_repo.bulk_patch_blocks(patch_payloads)

        except Exception as exc:
            logger.error(
                "Quality gate workflow failed.",
                extra=build_event_extra(
                    event="stage3_quality_gate_workflow_failed",
                    status="failed",
                    error_class=exc.__class__.__name__,
                    error_message=str(exc),
                ),
            )
            raise

        # --------------------------------------------------------------
        # Metrics computation
        # --------------------------------------------------------------
        processed_count = len(patch_payloads)
        quarantined_count = sum(
            1 for p in patch_payloads if not p.get("qc_passed", True)
        )
        passed_count = processed_count - quarantined_count

        message = (
            "Completed quality_gate: "
            f"processed={processed_count}, quarantined={quarantined_count}, "
            f"passed={passed_count}"
        )
        logger.info(
            "Quality gate workflow completed.",
            extra=build_event_extra(
                event="stage3_quality_gate_workflow_completed",
                status="completed",
                execution_mode=mode.value,
                processed_count=processed_count,
                quarantined_count=quarantined_count,
                passed_count=passed_count,
                failed_count=0,
                summary_message=message,
            ),
        )

        return {
            "processed_count": processed_count,
            "quarantined_count": quarantined_count,
            "passed_count": passed_count,
            "failed_count": 0,
            "message": message,
        }
