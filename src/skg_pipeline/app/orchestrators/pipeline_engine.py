"""Pipeline orchestration engine for the SKG data pipeline.

Orchestrates complete pipeline execution across three scenarios:
  - Scenario A: Run job (run_job)
  - Scenario B: Continue interrupted job (continue_job)
  - Scenario C: Reprocess from a specific module (reprocess_job)

The engine manages state in MongoDB (PipelineJobDocument, PipelineRunRecord)
and orchestrates module execution via the MODULE_REGISTRY factory pattern.
"""

import logging
from copy import deepcopy
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator

import pymongo.errors

from skg_pipeline.app.orchestrators.context import WorkflowContext
from skg_pipeline.app.orchestrators.error_taxonomy import (
    FatalAuthError,
    FatalConfigError,
    FatalInfrastructureError,
    FatalPipelineError,
)
from skg_pipeline.app.orchestrators.execution_mode import (
    ExecutionMode,
    inject_execution_mode_context,
)
from skg_pipeline.app.orchestrators.module_dag import (
    DAG_EDGES,
    DAGValidationError,
    MODULE_STAGE_MAP,
    STAGE_TARGET_STATE_MAP,
    get_downstream,
    get_execution_order,
    validate_dag_acyclic,
)
from skg_pipeline.app.orchestrators.module_registry import (
    MODULE_BLOCK_MAP,
    MODULE_REGISTRY,
)
from skg_pipeline.config.secrets_resolver import MissingRequiredSecretsError
from skg_pipeline.contracts.models.enums import ModuleEnum, PaperStateEnum, RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import (
    JobVersion,
    ModuleRunExecution,
    ModuleVersionRecord,
    PipelineJobDocument,
    PipelineRunRecord,
    RunConfig,
)
from skg_pipeline.modules.stage1_primary.openreview_collection.config_manager import (
    ConfigurationError,
)

# PESSM-01: When True, use DAG topological order for execution sequencing.
# Set to False to restore legacy ModuleEnum declaration-order behavior.
USE_DAG_RESOLVER: bool = True


class ModuleLoopOutcome(str, Enum):
    """Outcome of `_execute_module_loop` shared by run / continue / reprocess."""

    ALL_COMPLETED = "all_completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


def generate_run_id() -> str:
    """Generate a unique run ID using UUID v4.

    Returns:
        str: A UUID4 string (36 characters, format: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx)
    """
    return str(uuid4())


class PipelineEngine:
    """Orchestrates pipeline execution across three scenarios.

    The engine is stateless after initialization — all state lives in MongoDB.
    It handles job creation, continuation, reprocessing, and module dispatching.

    Attributes:
        ctx: WorkflowContext containing all initialized dependencies.
    """

    def __init__(self, ctx: WorkflowContext) -> None:
        """Initialize the pipeline engine.

        Args:
            ctx: WorkflowContext with all dependencies (repositories, config, etc.)

        Raises:
            FatalConfigError: If DAG validation fails (when USE_DAG_RESOLVER is True).
        """
        self.ctx = ctx
        self.logger = logging.getLogger(__name__)
        if USE_DAG_RESOLVER:
            try:
                validate_dag_acyclic()
            except DAGValidationError as e:
                raise FatalConfigError(
                    error_code="DAG_CYCLE_DETECTED",
                    message=f"DAG validation failed at startup: {e}",
                ) from e

    def _shutdown_requested(self) -> bool:
        return (
            self.ctx.shutdown is not None and self.ctx.shutdown.is_shutdown_requested()
        )

    def _cooperative_shutdown_exit_code(self) -> int:
        if self.ctx.shutdown is not None:
            return self.ctx.shutdown.preferred_exit_code()
        return ShutdownCoordinator.EXIT_SIGINT_DEFAULT

    def _flush_pending_completions_into_version_anchor(
        self,
        *,
        job_doc: PipelineJobDocument,
        run_id: str,
        pending_completions: dict[str, ModuleVersionRecord],
        job_version_sink: JobVersion | None,
    ) -> None:
        """Merge completed-module snapshots into the durable JobVersion anchor (G-1).

        Uses ``job_version_sink`` during reprocess (shell v+1); otherwise latest or v1 on job_doc.
        """
        if not pending_completions:
            return
        snap = dict(pending_completions)
        # PESSM-03 §8.5: Cumulative merge — don't overwrite existing counts
        if job_version_sink is not None:
            target = job_version_sink.completed_modules
        elif job_doc.versions:
            target = job_doc.versions[-1].completed_modules
        else:
            target = None

        if target is not None:
            for key, new_record in snap.items():
                if key in target:
                    existing = target[key]
                    existing.processed_count = existing.processed_count + new_record.processed_count
                    existing.failed_count = existing.failed_count + new_record.failed_count
                    existing.finished_at = new_record.finished_at
                    existing.run_id = new_record.run_id
                else:
                    target[key] = new_record
        else:
            job_doc.versions.append(
                JobVersion(
                    version=1,
                    created_by_run_id=run_id,
                    completed_modules=snap,
                    created_at=datetime.now(timezone.utc),
                )
            )
        pending_completions.clear()

    # --- 3 Public Entry Points ---

    def run_job(
        self,
        job_id: str,
        target_modules: list[ModuleEnum],
        collectors_config: dict,
    ) -> int:
        """Scenario A: Run modules for a batch job (new or existing).

        Args:
            job_id: Batch identifier (e.g., "neurips_2021")
            target_modules: List of modules to execute in order
            collectors_config: Module-specific config dict from CLI

        Returns:
            int: OS exit code (0 success, 1 failure, 130 SIGINT cooperative stop, 143 SIGTERM cooperative stop)

        Raises:
            FatalConfigError: If requested module was already completed for this job
        """
        # Load existing batch or create a new job shell.
        job_doc = self.ctx.job_repo.get_job(job_id)
        run_id = generate_run_id()
        latest_completed: dict[str, ModuleVersionRecord] = (
            job_doc.versions[-1].completed_modules if job_doc and job_doc.versions else {}
        )
        if job_doc is None:
            job_doc = PipelineJobDocument(
                job_id=job_id,
                config=RunConfig(collectors_config=collectors_config),
                versions=[],
                runs={},
                created_at=datetime.now(timezone.utc),
                last_updated_at=datetime.now(timezone.utc),
            )
            self.ctx.job_repo.create_job(job_doc)
            self.logger.info(
                f"Created new job {job_id} with run_id {run_id}, target modules: {[m.value for m in target_modules]}"
            )
        else:
            latest_completed = (
                job_doc.versions[-1].completed_modules if job_doc.versions else {}
            )
            already_completed = [
                module.value
                for module in target_modules
                if module.value in latest_completed
            ]
            if already_completed:
                completed_list = ", ".join(already_completed)
                raise FatalConfigError(
                    error_code="MODULE_ALREADY_COMPLETED",
                    message=(
                        f"Module(s) already completed for job {job_id}: {completed_list}. "
                        "Use 'reprocess'."
                    ),
                )

        run_record = PipelineRunRecord(
            run_id=run_id,
            target_modules=target_modules,
            status=RunStatusEnum.PENDING,
            started_at=datetime.now(timezone.utc),
            ended_at=None,
            execution_history=[],
        )
        job_doc.runs[run_id] = run_record

        # Persist appended run record before execution for checkpointing.
        self.ctx.job_repo.update_job(job_doc)

        if USE_DAG_RESOLVER:
            # PESSM-01 §4: Resolve topological order including transitive upstream deps
            full_order = get_execution_order(target_modules)
            # Filter to only target_modules, preserving DAG order
            execution_order = [m for m in full_order if m in target_modules]

            # Warn about modules not found in DAG edges
            all_dag_modules: set[ModuleEnum] = set()
            for u, v, _ in DAG_EDGES:
                all_dag_modules.add(u)
                all_dag_modules.add(v)
            missing_from_dag = [m for m in target_modules if m not in all_dag_modules]
            if missing_from_dag:
                self.logger.warning(
                    "Modules not found in DAG edges, skipping: %s",
                    [m.value for m in missing_from_dag],
                )
                execution_order = [m for m in execution_order if m not in missing_from_dag]

            self.logger.info(
                "DAG-resolved execution order: %s (full chain: %s)",
                [m.value for m in execution_order],
                [m.value for m in full_order],
            )

            # Validate upstream completeness
            for module in execution_order:
                module_upstream = get_execution_order([module])
                # Remove the module itself from its upstream chain
                module_upstream = [m for m in module_upstream if m != module]
                if not module_upstream:
                    continue  # No upstream dependencies
                # Find upstreams not completed and not in target
                missing_upstreams = [
                    m
                    for m in module_upstream
                    if m.value not in latest_completed and m not in target_modules
                ]
                if missing_upstreams:
                    full_command = " ".join(
                        m.value.upper() for m in missing_upstreams + target_modules
                    )
                    self.logger.warning(
                        "Module '%s' depends on upstream modules: %s. "
                        "These are not yet completed for this job. "
                        "Run first: --modules %s",
                        module.value,
                        [m.value for m in missing_upstreams],
                        full_command,
                    )
        else:
            execution_order = list(target_modules)

        for module in execution_order:
            module_cfg = collectors_config.setdefault(module.value, {})
            inject_execution_mode_context(
                module_cfg,
                execution_mode=ExecutionMode.RUN,
            )

        # Execute modules
        pending_completions: dict[str, ModuleVersionRecord] = {}
        outcome = self._execute_module_loop(
            execution_order,
            job_id,
            run_id,
            run_record,
            job_doc,
            collectors_config,
            pending_completions,
            job_version_sink=None,
        )

        # PESSM-04 §5.1 (I15): Exit sequence guarantees
        # ALL_COMPLETED: merge pending → clear → set COMPLETED → update_job → return
        # INTERRUPTED:   flush → set INTERRUPTED → update_job → return
        # FAILED:        flush → set FAILED → update_job → return
        #
        # Critical: flush (update_job) MUST complete BEFORE setting terminal status.
        # The _execute_module_loop already flushed checkpoint within the loop;
        # this finalize block ensures the run status is persisted separately.
        if outcome == ModuleLoopOutcome.ALL_COMPLETED:
            if job_doc.versions:
                # run mode extends the latest completed state; reprocess owns version bumps.
                job_doc.versions[-1].completed_modules.update(pending_completions)
            else:
                version = JobVersion(
                    version=1,
                    created_by_run_id=run_id,
                    completed_modules=pending_completions,
                    created_at=datetime.now(timezone.utc),
                )
                job_doc.versions.append(version)
            pending_completions.clear()
            # T-08: Bulk stage promotion (replaces per-paper promote_state_to writes)
            # Uses in-memory completed_modules — not a fresh MongoDB read (version not yet persisted).
            self._promote_stages_after_run(
                job_id,
                completed_modules=job_doc.versions[-1].completed_modules,
            )
            run_record.status = RunStatusEnum.COMPLETED
            run_record.ended_at = datetime.now(timezone.utc)
            self.ctx.job_repo.update_job(job_doc)
            self.logger.info(f"Job {job_id} completed successfully")
            return 0
        if outcome == ModuleLoopOutcome.INTERRUPTED:
            self._flush_pending_completions_into_version_anchor(
                job_doc=job_doc,
                run_id=run_id,
                pending_completions=pending_completions,
                job_version_sink=None,
            )
            run_record.status = RunStatusEnum.INTERRUPTED
            run_record.ended_at = datetime.now(timezone.utc)
            self.ctx.job_repo.update_job(job_doc)
            self.logger.warning("Job %s interrupted (cooperative shutdown)", job_id)
            return self._cooperative_shutdown_exit_code()
        self._flush_pending_completions_into_version_anchor(
            job_doc=job_doc,
            run_id=run_id,
            pending_completions=pending_completions,
            job_version_sink=None,
        )
        run_record.status = RunStatusEnum.FAILED
        run_record.ended_at = datetime.now(timezone.utc)
        self.ctx.job_repo.update_job(job_doc)
        self.logger.error(f"Job {job_id} failed")
        return 1

    def run_new_job(
        self,
        job_id: str,
        target_modules: list[ModuleEnum],
        collectors_config: dict,
    ) -> int:
        """Backward-compatible wrapper for run_job()."""
        return self.run_job(
            job_id=job_id,
            target_modules=target_modules,
            collectors_config=collectors_config,
        )

    def continue_job(self, job_id: str) -> int:
        """Scenario B: Resume execution from where it stopped.

        Precondition: job_id must exist and have a previous run.

        Args:
            job_id: The job to continue

        Returns:
            int: OS exit code (0 success, 1 failure, 130 SIGINT cooperative stop, 143 SIGTERM cooperative stop)

        Raises:
            FatalConfigError: If job not found or no previous runs exist
        """
        # Load job
        job_doc = self.ctx.job_repo.get_job(job_id)
        if job_doc is None:
            raise FatalConfigError(
                error_code="JOB_NOT_FOUND",
                message=f"Job {job_id} not found",
            )

        # Determine already-completed modules
        already_completed = {}
        if job_doc.versions:
            already_completed = job_doc.versions[-1].completed_modules
        else:
            already_completed = {}

        # Find latest run
        if not job_doc.runs:
            raise FatalConfigError(
                error_code="NO_RUNS",
                message=f"Job {job_id} has no runs",
            )
        latest_run = max(job_doc.runs.values(), key=lambda r: r.started_at)

        # PESSM-03 §8.5 (I1): Run Exclusivity — reject if latest run is still RUNNING
        if latest_run.status == RunStatusEnum.RUNNING:
            raise FatalConfigError(
                error_code="RUN_IN_PROGRESS",
                message=(
                    f"Job {job_id} has a RUNNING run ({latest_run.run_id}). "
                    "Cannot continue while a run is in progress."
                ),
            )

        # Compute remaining modules
        remaining_modules = [
            m for m in latest_run.target_modules if m.value not in already_completed
        ]

        # If nothing to continue, return success
        if not remaining_modules:
            self.logger.info(f"Job {job_id}: nothing to continue, already complete")
            return 0

        # Create new run
        run_id = generate_run_id()
        run_record = PipelineRunRecord(
            run_id=run_id,
            target_modules=remaining_modules,
            status=RunStatusEnum.PENDING,
            started_at=datetime.now(timezone.utc),
            ended_at=None,
            execution_history=[],
        )
        job_doc.runs[run_id] = run_record
        self.logger.info(
            f"Continuing job {job_id} with run_id {run_id}, remaining modules: {[m.value for m in remaining_modules]}"
        )

        for module in remaining_modules:
            module_cfg = job_doc.config.collectors_config.setdefault(module.value, {})
            inject_execution_mode_context(
                module_cfg,
                execution_mode=ExecutionMode.CONTINUE,
            )

        # Execute
        pending_completions = {}
        outcome = self._execute_module_loop(
            remaining_modules,
            job_id,
            run_id,
            run_record,
            job_doc,
            job_doc.config.collectors_config,
            pending_completions,
            job_version_sink=None,
        )

        # PESSM-04 §5.1 (I15): Exit sequence guarantees
        # ALL_COMPLETED: merge pending → clear → set COMPLETED → update_job → return
        # INTERRUPTED:   flush → set INTERRUPTED → update_job → return
        # FAILED:        flush → set FAILED → update_job → return
        if outcome == ModuleLoopOutcome.ALL_COMPLETED:
            if job_doc.versions:
                # Safe: pending_completions keys are from remaining_modules only — they cannot
                # overlap with existing completed_modules keys (continue_job filters out
                # already-completed modules before dispatch). Cumulative merge via
                # _flush_pending_completions_into_version_anchor is used for partial paths
                # (INTERRUPTED/FAILED) where overlap is possible.
                job_doc.versions[-1].completed_modules.update(pending_completions)
            else:
                # Create version 1
                version = JobVersion(
                    version=1,
                    created_by_run_id=run_id,
                    completed_modules=pending_completions,
                    created_at=datetime.now(timezone.utc),
                )
                job_doc.versions.append(version)
            pending_completions.clear()
            # T-08: Bulk stage promotion (replaces per-paper promote_state_to writes)
            self._promote_stages_after_run(
                job_id,
                completed_modules=job_doc.versions[-1].completed_modules,
            )
            run_record.status = RunStatusEnum.COMPLETED
            run_record.ended_at = datetime.now(timezone.utc)
            self.ctx.job_repo.update_job(job_doc)
            self.logger.info(f"Job {job_id} completed successfully")
            return 0
        if outcome == ModuleLoopOutcome.INTERRUPTED:
            self._flush_pending_completions_into_version_anchor(
                job_doc=job_doc,
                run_id=run_id,
                pending_completions=pending_completions,
                job_version_sink=None,
            )
            run_record.status = RunStatusEnum.INTERRUPTED
            run_record.ended_at = datetime.now(timezone.utc)
            self.ctx.job_repo.update_job(job_doc)
            self.logger.warning("Job %s interrupted (cooperative shutdown)", job_id)
            return self._cooperative_shutdown_exit_code()
        self._flush_pending_completions_into_version_anchor(
            job_doc=job_doc,
            run_id=run_id,
            pending_completions=pending_completions,
            job_version_sink=None,
        )
        run_record.status = RunStatusEnum.FAILED
        run_record.ended_at = datetime.now(timezone.utc)
        self.ctx.job_repo.update_job(job_doc)
        self.logger.error(f"Job {job_id} failed")
        return 1

    def reprocess_job(self, job_id: str, from_module: ModuleEnum) -> int:
        """Scenario C: Reprocess from a specific module, invalidating downstream work.

        Precondition: job_id must exist with at least one completed JobVersion,
        and from_module must be in that version's completed_modules.

        Critical Invariant: The same run_id is used for both new_version.created_by_run_id
        and new_run_record.run_id. This is essential for audit trail correctness.

        Args:
            job_id: The job to reprocess
            from_module: The module to reprocess from (and all downstream modules)

        Returns:
            int: OS exit code (0 success, 1 failure, 130 SIGINT cooperative stop, 143 SIGTERM cooperative stop)

        Raises:
            FatalConfigError: If job not found, has no versions, or from_module
                              was never completed
        """
        # Load job
        job_doc = self.ctx.job_repo.get_job(job_id)
        if job_doc is None:
            raise FatalConfigError(
                error_code="JOB_NOT_FOUND",
                message=f"Job {job_id} not found",
            )

        # Guard: must have versions
        if not job_doc.versions:
            raise FatalConfigError(
                error_code="NO_VERSIONS",
                message=f"Job {job_id} has no completed versions to reprocess from",
            )

        current_version = job_doc.versions[-1]

        # Guard: from_module must be in MODULE_REGISTRY
        if from_module not in MODULE_REGISTRY:
            raise FatalConfigError(
                error_code="MODULE_NOT_FOUND",
                message=f"Module {from_module.value} not in registry",
            )

        # Guard: from_module must be in current_version.completed_modules
        if from_module.value not in current_version.completed_modules:
            raise FatalConfigError(
                error_code="MODULE_NOT_COMPLETED",
                message=f"Module {from_module.value} was never completed, nothing to reprocess",
            )

        # ⚠️ CRITICAL: Generate run_id ONCE — use for BOTH version and run_record
        new_run_id = generate_run_id()

        # Compute modules to invalidate/keep from modules actually completed in this version.
        if USE_DAG_RESOLVER:
            # PESSM-01 §4.2: Use DAG downstream cascade for invalidation scope
            downstream_order = get_downstream(from_module)
            modules_to_invalidate = [
                m for m in downstream_order
                if m.value in current_version.completed_modules
            ]
            modules_to_keep = [
                m for m in ModuleEnum
                if m.value in current_version.completed_modules
                and m not in modules_to_invalidate
            ]
        else:
            # Legacy: depend on ModuleEnum declaration order
            completed_modules_in_order = [
                module
                for module in ModuleEnum
                if module.value in current_version.completed_modules
            ]
            from_module_idx = completed_modules_in_order.index(from_module)
            modules_to_keep = completed_modules_in_order[:from_module_idx]
            modules_to_invalidate = completed_modules_in_order[from_module_idx:]

        self.logger.info(
            f"Reprocessing job {job_id} from module {from_module.value}. "
            f"Invalidating: {[m.value for m in modules_to_invalidate]}. "
            f"Keeping: {[m.value for m in modules_to_keep]}"
        )
        executable_modules = [
            module for module in modules_to_invalidate if module in MODULE_REGISTRY
        ]
        skipped_modules = [
            module for module in modules_to_invalidate if module not in MODULE_REGISTRY
        ]
        if skipped_modules:
            self.logger.info(
                "Skipping non-registered downstream modules during reprocess: %s",
                [module.value for module in skipped_modules],
            )

        # Create new version shell with the SAME run_id
        new_version = JobVersion(
            version=current_version.version + 1,
            created_by_run_id=new_run_id,  # ⚠️ USE THE SAME RUN_ID
            created_at=datetime.now(timezone.utc),
            # Build completed_modules dict from modules_to_keep
            completed_modules={
                m.value: current_version.completed_modules[m.value]
                for m in modules_to_keep
            },
        )
        # Persist new shell immediately so rollback metadata is durable
        # even if execution stops before first module completion.
        job_doc.versions.append(new_version)
        self.ctx.job_repo.update_job(job_doc)

        # Remove blocks for invalidated modules (data-plane rollback before re-execution)
        for module in modules_to_invalidate:
            try:
                block_names = MODULE_BLOCK_MAP.get(module, [])
                if not block_names:
                    self.logger.debug(
                        "Skipping block rollback for %s (no ownership mapping)",
                        module.value,
                    )
                    continue

                modified_count = self.ctx.paper_repo.remove_blocks_atomic(
                    job_id=job_id,
                    block_names=block_names,
                    stage_name=module.value,
                )
                self.logger.info(
                    "Rolled back %s blocks for module %s (job=%s, modified=%s)",
                    len(block_names),
                    module.value,
                    job_id,
                    modified_count,
                )
            except Exception as e:
                self.logger.warning(f"Failed to remove blocks for {module.value}: {e}")

        # PESSM-00 §6.1, PESSM-03 §5.1: Reset control-plane fields for invalidated modules.
        # NOTE: This runs unconditionally for BOTH DAG and legacy modes — it is a
        # PESSM-00 invariant, not a DAG-specific feature.
        # IMPORTANT: module_failures is UNSET ($unset), NOT set to None ($set to null).
        # Setting to None creates a null field in MongoDB which breaks downstream
        # query semantics (e.g., {$ne: "TERMINAL"} behaves differently on null vs absent).
        for module in modules_to_invalidate:
            module_name = module.value
            try:
                self.ctx.paper_repo.set_job_blocks(
                    job_id=job_id,
                    payload={f"governance.module_completion.{module_name}": False},
                )
                self.ctx.paper_repo.remove_blocks(
                    job_id=job_id,
                    block_names=[f"governance.module_failures.{module_name}"],
                    stage_name=module_name,
                )
            except Exception as e:
                self.logger.warning(
                    "Failed to reset control-plane for module %s: %s",
                    module_name, e,
                )

        # Downgrade governance.state to stage boundary before from_module
        # PESSM-03 §5.1: state must be set to the target state of the previous stage
        stage_downgrade_map = {
            "Stage1": PaperStateEnum.METADATA_COLLECTED,
            "Stage2": PaperStateEnum.METADATA_COLLECTED,
            "Stage3": PaperStateEnum.ENRICHED,
            "Stage4": PaperStateEnum.QUALITY_CHECKED,
            "Stage5": PaperStateEnum.ARTIFACTS_READY,
            "Stage6": PaperStateEnum.SEMANTICS_EXTRACTED,
        }
        from_module_stage = MODULE_STAGE_MAP.get(from_module, "")
        if from_module_stage in stage_downgrade_map:
            try:
                self.ctx.paper_repo.set_job_blocks(
                    job_id=job_id,
                    payload={
                        "governance.state": stage_downgrade_map[from_module_stage].value,
                    },
                )
                self.logger.info(
                    "Downgraded governance.state to %s for job %s (reprocess from %s)",
                    stage_downgrade_map[from_module_stage].value,
                    job_id,
                    from_module.value,
                )
            except Exception as e:
                self.logger.warning(
                    "Failed to downgrade governance.state for job %s: %s",
                    job_id, e,
                )

        # Create run record with the SAME run_id
        run_record = PipelineRunRecord(
            run_id=new_run_id,  # ⚠️ USE THE SAME RUN_ID
            target_modules=executable_modules,
            status=RunStatusEnum.PENDING,
            started_at=datetime.now(timezone.utc),
            ended_at=None,
            execution_history=[],
        )
        job_doc.runs[new_run_id] = run_record
        # Persist appended run record before execution for checkpointing.
        self.ctx.job_repo.update_job(job_doc)

        # Execute
        pending_completions = {}
        reprocess_collectors_config = deepcopy(job_doc.config.collectors_config)
        for module in executable_modules:
            module_cfg = reprocess_collectors_config.setdefault(module.value, {})
            inject_execution_mode_context(
                module_cfg,
                execution_mode=ExecutionMode.REPROCESS,
                reprocess_from_module=from_module.value,
            )
        outcome = self._execute_module_loop(
            executable_modules,
            job_id,
            new_run_id,
            run_record,
            job_doc,
            reprocess_collectors_config,
            pending_completions,
            job_version_sink=new_version,
        )

        # PESSM-04 §5.1 (I15): Exit sequence guarantees
        # ALL_COMPLETED: merge pending → clear → set COMPLETED → update_job → return
        # INTERRUPTED:   merge pending → clear → set INTERRUPTED → update_job → return
        # FAILED:        merge pending → clear → set FAILED → update_job → return
        #
        # Note: reprocess uses direct `new_version.completed_modules.update()`
        # instead of `_flush_pending_completions_into_version_anchor` because
        # `new_version` is the explicit version sink. The _execute_module_loop
        # already flushed checkpoint via the sink within the loop; this finalize
        # block persists the run status separately.
        if outcome == ModuleLoopOutcome.ALL_COMPLETED:
            new_version.completed_modules.update(pending_completions)
            pending_completions.clear()
            # T-08: Bulk stage promotion (replaces per-paper promote_state_to writes)
            self._promote_stages_after_run(
                job_id,
                completed_modules=new_version.completed_modules,
            )
            run_record.status = RunStatusEnum.COMPLETED
            run_record.ended_at = datetime.now(timezone.utc)
            self.ctx.job_repo.update_job(job_doc)
            self.logger.info(f"Job {job_id} reprocessing completed successfully")
            return 0
        if outcome == ModuleLoopOutcome.INTERRUPTED:
            new_version.completed_modules.update(pending_completions)
            pending_completions.clear()
            run_record.status = RunStatusEnum.INTERRUPTED
            run_record.ended_at = datetime.now(timezone.utc)
            self.ctx.job_repo.update_job(job_doc)
            self.logger.warning(
                "Job %s reprocess interrupted (cooperative shutdown)", job_id
            )
            return self._cooperative_shutdown_exit_code()
        new_version.completed_modules.update(pending_completions)
        pending_completions.clear()
        run_record.status = RunStatusEnum.FAILED
        run_record.ended_at = datetime.now(timezone.utc)
        self.ctx.job_repo.update_job(job_doc)
        self.logger.error(f"Job {job_id} reprocessing failed")
        return 1

    # --- Internal Helpers ---

    def _execute_module_loop(
        self,
        modules: list[ModuleEnum],
        job_id: str,
        run_id: str,
        run_record: PipelineRunRecord,
        job_doc: PipelineJobDocument,
        collectors_config: dict,
        pending_completions: dict[str, ModuleVersionRecord],
        *,
        job_version_sink: JobVersion | None,
    ) -> ModuleLoopOutcome:
        """Execute modules in sequence, checkpointing before and after each.

        Shared across all three scenarios (Scenario A, B, C).

        Args:
            modules: List of modules to execute in order
            job_id: The job ID
            run_id: The run ID
            run_record: The mutable PipelineRunRecord to track progress
            job_doc: The mutable PipelineJobDocument to persist state
            collectors_config: Module-specific config dict
            pending_completions: Accumulator dict populated with results
                                (keyed by module.value)
            job_version_sink: During reprocess, flush partial completions here; else ``None``.

        Returns:
            ModuleLoopOutcome summarizing cooperative interrupt vs fatal vs full success.
        """
        # PESSM-02 §4.1: Use module_completion aggregation for stage promotion.
        # Extract already-completed modules from the job version for the
        # aggregation check: a module counts as terminal if it is either in
        # the current modules list OR already in completed_modules.
        completed_modules: dict[str, ModuleVersionRecord] = (
            job_doc.versions[-1].completed_modules if job_doc.versions else {}
        )
        self._inject_stage_promotion_targets(
            modules=modules,
            collectors_config=collectors_config,
            completed_modules=completed_modules,
        )
        # Transition PENDING → RUNNING: set run status before entering dispatch loop.
        # Per data-model.md §1.3: run record is created with PENDING, now we mark it
        # as actively running. This ensures that if the engine crashes between record
        # creation and here, the record stays PENDING (correctly indicating "never started").
        run_record.status = RunStatusEnum.RUNNING
        self.ctx.job_repo.update_job(job_doc)
        for module in modules:
            # PESSM-04 §4.1 (I15): Poll shutdown coordinator before each module dispatch
            if self._shutdown_requested():
                self._flush_pending_completions_into_version_anchor(
                    job_doc=job_doc,
                    run_id=run_id,
                    pending_completions=pending_completions,
                    job_version_sink=job_version_sink,
                )
                self.ctx.job_repo.update_job(job_doc)
                return ModuleLoopOutcome.INTERRUPTED

            # PESSM-03 §4.1 (I9): Skip already-completed modules
            if job_doc.versions:
                existing_record = job_doc.versions[-1].completed_modules.get(module.value)
                if existing_record is not None and existing_record.status in (
                    RunStatusEnum.COMPLETED,
                    RunStatusEnum.SKIPPED,
                ):
                    pending_completions[module.value] = existing_record
                    self.logger.info(
                        "Skipping %s (already %s in version %d)",
                        module.value,
                        existing_record.status.value,
                        job_doc.versions[-1].version,
                    )
                    continue

            # (a) Empty corpus guard: skip if no matching papers for this job
            # Skip guard for Stage 1 modules (paper-creating collectors like
            # OPENREVIEW_COLLECTION — they CREATE papers, so 0 papers is expected).
            module_stage = MODULE_STAGE_MAP.get(module, "")
            if module_stage != "Stage1":
                try:
                    paper_count = self.ctx.paper_repo.count_documents(
                        {"audit.job_id": job_id},
                    )
                except Exception:
                    paper_count = None  # Skip guard if counting fails
                if paper_count is not None and paper_count == 0:
                    module_version_record = ModuleVersionRecord(
                        module_name=module,
                        run_id=run_id,
                        status=RunStatusEnum.SKIPPED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=0,
                        failed_count=0,
                    )
                    pending_completions[module.value] = module_version_record
                    self.logger.info(
                        "Skipping module %s for job %s — 0 papers match query filter",
                        module.value,
                        job_id,
                    )
                    continue

            # (b) Create ModuleRunExecution with RUNNING status
            module_exec = ModuleRunExecution(
                module_name=module,
                status=RunStatusEnum.RUNNING,
                start_time=datetime.now(timezone.utc),
            )
            run_record.execution_history.append(module_exec)
            # Persist checkpoint
            self.ctx.job_repo.update_job(job_doc)
            self.logger.info(f"Started module {module.value} for job {job_id}")

            # (c) Dispatch the module
            try:
                result = self._dispatch_module(
                    module,
                    job_id,
                    run_id,
                    collectors_config.get(module.value, {}),
                )

                if result.get("interrupted"):
                    module_exec.status = RunStatusEnum.INTERRUPTED
                    module_exec.end_time = datetime.now(timezone.utc)
                    module_exec.processed_count = int(result.get("processed_count") or 0)
                    module_exec.failed_count = int(result.get("failed_count") or 0)
                    module_exec.message = result.get("message", "")
                    self._flush_pending_completions_into_version_anchor(
                        job_doc=job_doc,
                        run_id=run_id,
                        pending_completions=pending_completions,
                        job_version_sink=job_version_sink,
                    )
                    self.ctx.job_repo.update_job(job_doc)
                    self.logger.warning(
                        "Module %s interrupted for job %s (cooperative shutdown)",
                        module.value,
                        job_id,
                    )
                    return ModuleLoopOutcome.INTERRUPTED

                # (c) On success: mark COMPLETED and write to pending_completions
                module_exec.status = RunStatusEnum.COMPLETED
                module_exec.end_time = datetime.now(timezone.utc)
                module_exec.processed_count = result.get("processed_count", 0)
                module_exec.failed_count = result.get("failed_count", 0)
                module_exec.message = result.get("message", "")

                # Transform raw result dict into ModuleVersionRecord for JobVersion storage
                module_version_record = ModuleVersionRecord(
                    module_name=module,
                    run_id=run_id,
                    status=RunStatusEnum.COMPLETED,
                    finished_at=datetime.now(timezone.utc),
                    processed_count=result.get("processed_count", 0),
                    failed_count=result.get("failed_count", 0),
                )
                pending_completions[module.value] = module_version_record

                # Persist checkpoint
                self.ctx.job_repo.update_job(job_doc)
                self.logger.info(
                    f"Completed module {module.value} for job {job_id}. "
                    f"Processed: {result.get('processed_count', 0)}, "
                    f"Failed: {result.get('failed_count', 0)}"
                )

            except FatalPipelineError as e:
                # (d) On fatal error: mark run as FAILED and break
                self._flush_pending_completions_into_version_anchor(
                    job_doc=job_doc,
                    run_id=run_id,
                    pending_completions=pending_completions,
                    job_version_sink=job_version_sink,
                )
                module_exec.status = RunStatusEnum.FAILED
                module_exec.message = f"[{e.error_code}] {e.message}"
                module_exec.end_time = datetime.now(timezone.utc)
                run_record.status = RunStatusEnum.FAILED

                # Persist checkpoint
                self.ctx.job_repo.update_job(job_doc)
                self.logger.critical(
                    f"FATAL [{e.error_code}] in module {module.value}: {e.message}"
                )
                return ModuleLoopOutcome.FAILED

        return ModuleLoopOutcome.ALL_COMPLETED

    @staticmethod
    def _inject_stage_promotion_targets(
        modules: list[ModuleEnum],
        collectors_config: dict,
        *,
        completed_modules: dict[str, ModuleVersionRecord],
    ) -> None:
        """Log deferred stage promotions when not all stage modules are terminal.

        Stage promotion itself is now handled by ``_promote_stages_after_run``
        via bulk update in Phase D (T-08). This method only performs the
        aggregation check and logs when a stage cannot yet be promoted.

        Uses module_completion aggregation per PESSM-02 §4.1 (Invariant I10):
            Promote(S_i → S_{i+1}) ⇔ ∀m ∈ M(S_i): m ∈ completed_modules

        Args:
            modules: List of modules to execute in this run (in order).
            collectors_config: Unused; kept for backward compatibility.
            completed_modules: Existing completed modules from the job version.
        """
        # Group modules by stage for aggregation check
        stage_modules_in_run: dict[str, list[ModuleEnum]] = {}
        for module in modules:
            stage_name = MODULE_STAGE_MAP.get(module)
            if stage_name:
                stage_modules_in_run.setdefault(stage_name, []).append(module)

        # Get ALL modules belonging to each stage from MODULE_STAGE_MAP
        all_stage_modules: dict[str, list[ModuleEnum]] = {}
        for module_enum in ModuleEnum:
            stage_name = MODULE_STAGE_MAP.get(module_enum)
            if stage_name:
                all_stage_modules.setdefault(stage_name, []).append(module_enum)

        for stage_name, stage_mods in all_stage_modules.items():
            target_state = STAGE_TARGET_STATE_MAP.get(stage_name)
            if target_state is None:
                continue

            # PESSM-02 §4.1: ALL stage modules must be terminal.
            # A module counts as terminal if it is EITHER:
            #   (a) in the current modules list (will run this execution), OR
            #   (b) already in completed_modules from a prior run.
            all_terminal = all(
                m in stage_modules_in_run.get(stage_name, [])
                or (
                    m.value in completed_modules
                    and completed_modules[m.value].status != RunStatusEnum.FAILED
                )
                for m in stage_mods
            )
            if not all_terminal:
                # Log deferred promotion — not all stage modules are terminal
                missing = [
                    m.value
                    for m in stage_mods
                    if m not in stage_modules_in_run.get(stage_name, [])
                    and m.value not in completed_modules
                ]
                _logger = logging.getLogger(__name__)
                _logger.info(
                    "Stage %s promotion deferred: modules %s not yet terminal",
                    stage_name,
                    missing,
                )

    def _promote_stages_after_run(
        self,
        job_id: str,
        completed_modules: dict[str, ModuleVersionRecord],
    ) -> None:
        """Bulk-promote governance.state for stages where ALL modules are terminal.

        Called in Phase D after all modules complete. Uses the in-memory
        ``completed_modules`` dict from ``job_doc.versions[-1]`` — does NOT
        re-read from MongoDB (which would miss unpersisted version data).

        Replaces per-paper ``promote_state_to`` writes in workflows (T-08).

        Uses module_completion aggregation per PESSM-02 §4.1 (Invariant I10):
            Promote(S_i → S_{i+1}) ⇔ ∀m ∈ M(S_i): m ∈ completed_modules

        Args:
            job_id: The job ID whose papers to promote.
            completed_modules: Completed modules from the job version (in-memory).
        """
        if not completed_modules:
            self.logger.debug(
                "No completed modules to evaluate for stage promotion (job=%s)",
                job_id,
            )
            return

        for stage_name, target_state in STAGE_TARGET_STATE_MAP.items():
            # Get ALL modules belonging to this stage
            all_stage_mods = [
                m for m, s in MODULE_STAGE_MAP.items() if s == stage_name
            ]

            # Check if ALL stage modules are in completed_modules with COMPLETED or SKIPPED status
            all_terminal = all(
                m.value in completed_modules
                and completed_modules[m.value].status in (
                    RunStatusEnum.COMPLETED,
                    RunStatusEnum.SKIPPED,
                )
                for m in all_stage_mods
            )

            if all_terminal:
                self.ctx.paper_repo.set_job_blocks(
                    job_id=job_id,
                    payload={"governance.state": target_state.value},
                )
                self.logger.info(
                    "Promoted stage %s to %s for job %s",
                    stage_name, target_state.value, job_id,
                )
            else:
                self.logger.info(
                    "Stage %s promotion deferred (not all modules terminal) for job %s",
                    stage_name, job_id,
                )

    def _dispatch_module(
        self,
        module: ModuleEnum,
        job_id: str,
        run_id: str,
        module_config: dict,
    ) -> dict:
        """Dispatch a module to its workflow factory.

        Instantiates the workflow from the module registry, executes it,
        and translates exceptions to the FATAL error taxonomy.

        Args:
            module: The module to dispatch
            job_id: The job ID
            run_id: The run ID
            module_config: Module-specific config

        Returns:
            dict: Metrics dict with at minimum:
                  {"processed_count": int, "failed_count": int, "message": str}

        Raises:
            FatalPipelineError: Translated from any exception during execution
        """
        # 1. Look up factory
        factory = MODULE_REGISTRY.get(module)
        if factory is None:
            raise FatalConfigError(
                error_code="MODULE_NOT_FOUND",
                message=f"Module {module.value} not found in registry",
            )

        # 2. Instantiate workflow
        try:
            workflow = factory(self.ctx)
        except Exception as e:
            raise FatalConfigError(
                error_code="CONFIG_INVALID",
                message=f"Failed to instantiate workflow for {module.value}: {e}",
            ) from e

        # 3. Execute
        try:
            return workflow.execute(job_id=job_id, run_id=run_id, config=module_config)
        except FatalPipelineError:
            # Already typed, propagate as-is
            raise
        except ConfigurationError as e:
            raise FatalConfigError(
                error_code="CONFIG_INVALID",
                message=str(e),
            ) from e
        except MissingRequiredSecretsError as e:
            raise FatalAuthError(
                error_code="AUTH_FAILED",
                message=str(e),
            ) from e
        except pymongo.errors.PyMongoError as e:
            raise FatalInfrastructureError(
                error_code="INFRA_ERROR",
                message=f"Database error in {module.value}: {e}",
            ) from e
        except Exception as e:
            # Unknown exception → treat as fatal infrastructure error
            raise FatalInfrastructureError(
                error_code="INFRA_ERROR",
                message=f"Unexpected error in {module.value}: {type(e).__name__}: {e}",
            ) from e
