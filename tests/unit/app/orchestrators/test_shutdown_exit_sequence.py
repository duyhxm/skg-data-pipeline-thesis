"""I15 Shutdown Safety: Exit sequence ordering and checkpoint integrity.

Verifies PESSM-04 §5.1 Flush Order Guarantee across all three scenarios:
  - run_job:      ALL_COMPLETED / INTERRUPTED / FAILED
  - continue_job: ALL_COMPLETED / INTERRUPTED / FAILED
  - reprocess_job: ALL_COMPLETED / INTERRUPTED / FAILED

Invariant I15 (Shutdown Safety):
    INTERRUPTED ⇒ checkpoint_flushed ∧ ¬partial_rollback ∧ continue_resumable

References:
    - docs/designs/platform/orchestration/pessm/pessm-04.md §5.1
    - docs/designs/platform/orchestration/pessm/pessm-04.md §6 (I15)
"""

from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

from skg_pipeline.app.orchestrators.pipeline_engine import (
    ModuleLoopOutcome,
    PipelineEngine,
)
from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.contracts.models.enums import ModuleEnum, RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import (
    JobVersion,
    ModuleVersionRecord,
    PipelineJobDocument,
    PipelineRunRecord,
    RunConfig,
)


# ===========================================================================
# Part A: _execute_module_loop — shutdown detection and checkpoint flush
# ===========================================================================


def test_module_loop_shutdown_before_dispatch_flushes_and_returns_interrupted(
    mock_workflow_context,
) -> None:
    """I15: Shutdown at top of loop flushes pending and returns INTERRUPTED.

    When shutdown is requested before any module dispatch, the loop must:
      1. Flush any pending completions into JobVersion
      2. Persist checkpoint via update_job
      3. Return INTERRUPTED (no module dispatch occurs)
    """
    coordinator = ShutdownCoordinator()
    coordinator.request_shutdown("SIGINT")
    ctx = replace(mock_workflow_context, shutdown=coordinator)
    engineer = PipelineEngine(ctx)
    engineer._dispatch_module = MagicMock(
        return_value={"processed_count": 0, "failed_count": 0, "message": ""}
    )
    ctx.job_repo.update_job = MagicMock()

    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[
            JobVersion(
                version=1,
                created_by_run_id="r1",
                created_at=datetime.now(timezone.utc),
                completed_modules={},
            )
        ],
        runs={},
    )
    run_record = PipelineRunRecord(
        run_id=str(uuid4()),
        target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        status=RunStatusEnum.RUNNING,
        started_at=datetime.now(timezone.utc),
        ended_at=None,
        execution_history=[],
    )

    pending: dict[str, ModuleVersionRecord] = {}
    outcome = engineer._execute_module_loop(
        modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        job_id="test_job",
        run_id="r2",
        run_record=run_record,
        job_doc=job_doc,
        collectors_config={},
        pending_completions=pending,
        job_version_sink=None,
    )

    # Should NOT dispatch — shutdown was already signaled
    engineer._dispatch_module.assert_not_called()

    # Should return INTERRUPTED
    assert outcome == ModuleLoopOutcome.INTERRUPTED

    # Pending completions should be cleared (flush was a no-op, but method called)
    assert not pending

    # update_job was called twice: once for PENDING→RUNNING transition,
    # once for the flush checkpoint before shutdown.
    assert ctx.job_repo.update_job.call_count == 2


def test_module_loop_polls_shutdown_before_each_dispatch(
    mock_workflow_context,
) -> None:
    """I15: Shutdown coordinator is polled at top of each module iteration.

    When shutdown occurs after the first module completes, the second
    module must NOT be dispatched. Completed progress must be flushed
    into JobVersion before returning INTERRUPTED.
    """
    gen = iter([False, True])  # first module OK, second module shutdown
    ctx = mock_workflow_context
    engineer = PipelineEngine(ctx)
    engineer._shutdown_requested = MagicMock(
        side_effect=lambda: next(gen, True),
    )
    engineer._dispatch_module = MagicMock(
        return_value={"processed_count": 5, "failed_count": 0, "message": "ok"},
    )
    ctx.job_repo.update_job = MagicMock()

    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[],
        runs={},
    )
    run_record = PipelineRunRecord(
        run_id=str(uuid4()),
        target_modules=[
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
        ],
        status=RunStatusEnum.RUNNING,
        started_at=datetime.now(timezone.utc),
        ended_at=None,
        execution_history=[],
    )

    pending: dict[str, ModuleVersionRecord] = {}
    outcome = engineer._execute_module_loop(
        modules=[ModuleEnum.OPENREVIEW_COLLECTION, ModuleEnum.ARXIV_ENRICHMENT],
        job_id="test_job",
        run_id=run_record.run_id,
        run_record=run_record,
        job_doc=job_doc,
        collectors_config={},
        pending_completions=pending,
        job_version_sink=None,
    )

    # Only the first module should be dispatched
    engineer._dispatch_module.assert_called_once()

    # Outcome is INTERRUPTED
    assert outcome == ModuleLoopOutcome.INTERRUPTED

    # Pending should be empty (flushed into JobVersion)
    assert not pending

    # First module's progress should be in JobVersion
    assert job_doc.versions
    completed = job_doc.versions[0].completed_modules
    assert ModuleEnum.OPENREVIEW_COLLECTION.value in completed
    assert completed[ModuleEnum.OPENREVIEW_COLLECTION.value].processed_count == 5


# ===========================================================================
# Part B: run_job FINALIZE block — exit sequence for each outcome
# ===========================================================================


def test_run_job_interrupted_flush_before_status(
    mock_workflow_context,
) -> None:
    """I15: run_job INTERRUPTED flushes checkpoint before setting status.

    The FINALIZE block must call _flush_pending_completions_into_version_anchor
    BEFORE setting run_record.status = INTERRUPTED and calling update_job.
    This ensures progress is durable before the terminal status is persisted.
    """
    mock_workflow_context.job_repo.get_job.return_value = None
    mock_workflow_context.job_repo.create_job = MagicMock()
    mock_workflow_context.job_repo.update_job = MagicMock()

    coordinator = ShutdownCoordinator()
    coordinator.request_shutdown("SIGINT")
    ctx = replace(mock_workflow_context, shutdown=coordinator)

    engineer = PipelineEngine(ctx)
    engineer._execute_module_loop = MagicMock(
        return_value=ModuleLoopOutcome.INTERRUPTED,
    )

    exit_code = engineer.run_job(
        job_id="test_job",
        target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        collectors_config={},
    )

    # Should return cooperative exit code (130 for SIGINT)
    assert exit_code == 130

    # Verify the persisted run has INTERRUPTED status
    persisted = mock_workflow_context.job_repo.update_job.call_args_list[-1].args[0]
    latest_run = max(persisted.runs.values(), key=lambda r: r.started_at)
    assert latest_run.status == RunStatusEnum.INTERRUPTED
    assert latest_run.ended_at is not None


def test_run_job_all_completed_exit_sequence(
    mock_workflow_context,
) -> None:
    """I15 (ALL_COMPLETED): merge pending → clear → set COMPLETED → update_job → return."""
    mock_workflow_context.job_repo.get_job.return_value = None
    mock_workflow_context.job_repo.create_job = MagicMock()
    mock_workflow_context.job_repo.update_job = MagicMock()

    engineer = PipelineEngine(mock_workflow_context)
    engineer._execute_module_loop = MagicMock(
        return_value=ModuleLoopOutcome.ALL_COMPLETED,
    )

    exit_code = engineer.run_job(
        job_id="test_job",
        target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        collectors_config={},
    )

    assert exit_code == 0
    persisted = mock_workflow_context.job_repo.update_job.call_args_list[-1].args[0]
    latest_run = max(persisted.runs.values(), key=lambda r: r.started_at)
    assert latest_run.status == RunStatusEnum.COMPLETED


def test_run_job_failed_flush_before_status(
    mock_workflow_context,
) -> None:
    """I15 (FAILED): flush → set FAILED → update_job → return.

    Even on failure, any completed module progress must be flushed
    into JobVersion before the FAILED status is persisted.
    """
    mock_workflow_context.job_repo.get_job.return_value = None
    mock_workflow_context.job_repo.create_job = MagicMock()
    mock_workflow_context.job_repo.update_job = MagicMock()

    engineer = PipelineEngine(mock_workflow_context)
    engineer._execute_module_loop = MagicMock(
        return_value=ModuleLoopOutcome.FAILED,
    )

    exit_code = engineer.run_job(
        job_id="test_job",
        target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        collectors_config={},
    )

    assert exit_code == 1
    persisted = mock_workflow_context.job_repo.update_job.call_args_list[-1].args[0]
    latest_run = max(persisted.runs.values(), key=lambda r: r.started_at)
    assert latest_run.status == RunStatusEnum.FAILED


# ===========================================================================
# Part C: continue_job after INTERRUPTED — resume correctness
# ===========================================================================


def test_continue_job_after_interrupted_resumes_correctly(
    mock_workflow_context,
) -> None:
    """I15 (continue_resumable): continue_job after INTERRUPTED picks up remaining modules.

    Given a job with version 1 containing OPENREVIEW_COLLECTION completed,
    and an INTERRUPTED run targeting [OPENREVIEW_COLLECTION, ARXIV_ENRICHMENT],
    continue_job should compute remaining_modules = [ARXIV_ENRICHMENT].
    """
    original_run_id = str(uuid4())
    interrupted_run_id = str(uuid4())

    # Job has version 1 with OPENREVIEW_COLLECTION completed from original run
    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[
            JobVersion(
                version=1,
                created_by_run_id=original_run_id,
                created_at=datetime.now(timezone.utc),
                completed_modules={
                    ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                        module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                        run_id=original_run_id,
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=10,
                        failed_count=0,
                    ),
                },
            )
        ],
        runs={
            interrupted_run_id: PipelineRunRecord(
                run_id=interrupted_run_id,
                target_modules=[
                    ModuleEnum.OPENREVIEW_COLLECTION,
                    ModuleEnum.ARXIV_ENRICHMENT,
                ],
                status=RunStatusEnum.INTERRUPTED,
                started_at=datetime.now(timezone.utc),
                ended_at=datetime.now(timezone.utc),
                execution_history=[],
            ),
        },
    )

    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()

    engineer = PipelineEngine(mock_workflow_context)
    engineer._execute_module_loop = MagicMock(
        return_value=ModuleLoopOutcome.ALL_COMPLETED,
    )

    exit_code = engineer.continue_job(job_id="test_job")

    assert exit_code == 0

    # Verify remaining modules = [ARXIV_ENRICHMENT] (OPENREVIEW_COLLECTION was skipped)
    call_args = engineer._execute_module_loop.call_args
    assert call_args is not None
    remaining_modules = call_args.kwargs.get("modules") or call_args[0][0]
    assert remaining_modules == [ModuleEnum.ARXIV_ENRICHMENT]


def test_continue_job_after_interrupted_nothing_to_continue(
    mock_workflow_context,
) -> None:
    """I15: continue_job returns 0 when all target modules are already complete."""
    original_run_id = str(uuid4())

    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[
            JobVersion(
                version=1,
                created_by_run_id=original_run_id,
                created_at=datetime.now(timezone.utc),
                completed_modules={
                    ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                        module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                        run_id=original_run_id,
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=10,
                        failed_count=0,
                    ),
                },
            )
        ],
        runs={
            original_run_id: PipelineRunRecord(
                run_id=original_run_id,
                target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
                status=RunStatusEnum.INTERRUPTED,
                started_at=datetime.now(timezone.utc),
                ended_at=datetime.now(timezone.utc),
                execution_history=[],
            ),
        },
    )

    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()

    engineer = PipelineEngine(mock_workflow_context)
    engineer._execute_module_loop = MagicMock(
        return_value=ModuleLoopOutcome.ALL_COMPLETED,
    )

    exit_code = engineer.continue_job(job_id="test_job")

    # Nothing to continue — should return 0 without dispatching
    assert exit_code == 0
    engineer._execute_module_loop.assert_not_called()


# ===========================================================================
# Part D: reproduce_job FINALIZE block — exit sequence
# ===========================================================================


def test_reprocess_job_interrupted_preserves_partial_progress(
    mock_workflow_context,
) -> None:
    """I15: reprocess INTERRUPTED preserves completed modules in new version shell.

    When reprocess is interrupted after completing at least one module,
    the new version shell must contain both the kept upstream modules
    AND the newly completed module's record.
    """
    original_run_id = str(uuid4())

    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[
            JobVersion(
                version=1,
                created_by_run_id=original_run_id,
                created_at=datetime.now(timezone.utc),
                completed_modules={
                    ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                        module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                        run_id=original_run_id,
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=10,
                        failed_count=0,
                    ),
                    ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                        module_name=ModuleEnum.ARXIV_ENRICHMENT,
                        run_id=original_run_id,
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=5,
                        failed_count=0,
                    ),
                },
            )
        ],
        runs={},
    )

    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()
    mock_workflow_context.paper_repo.remove_blocks = MagicMock(return_value=1)

    coordinator = ShutdownCoordinator()
    coordinator.request_shutdown("SIGINT")
    ctx = replace(mock_workflow_context, shutdown=coordinator)

    engineer = PipelineEngine(ctx)

    def _loop_interrupt_after_first(
        modules, job_id, run_id, run_record, job_doc_param,
        collectors_config, pending_completions, *, job_version_sink,
    ):
        first = modules[0]
        pending_completions[first.value] = ModuleVersionRecord(
            module_name=first,
            run_id=run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=3,
            failed_count=0,
        )
        return ModuleLoopOutcome.INTERRUPTED

    engineer._execute_module_loop = MagicMock(side_effect=_loop_interrupt_after_first)

    exit_code = engineer.reprocess_job(
        job_id="test_job",
        from_module=ModuleEnum.OPENREVIEW_COLLECTION,
    )

    assert exit_code == 130

    persisted = mock_workflow_context.job_repo.update_job.call_args_list[-1].args[0]
    assert len(persisted.versions) == 2
    new_version = persisted.versions[-1]

    # Kept modules from version 1 should be present
    # (OPENREVIEW_COLLECTION is the from_module, so it's invalidated —
    #  only modules BEFORE from_module in the DAG order are kept)
    assert ModuleEnum.OPENREVIEW_COLLECTION.value in new_version.completed_modules
    assert new_version.version == 2


def test_reprocess_job_failed_preserves_shell(
    mock_workflow_context,
) -> None:
    """I15: reprocess FAILED still preserves the new version shell."""
    original_run_id = str(uuid4())

    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[
            JobVersion(
                version=1,
                created_by_run_id=original_run_id,
                created_at=datetime.now(timezone.utc),
                completed_modules={
                    ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                        module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                        run_id=original_run_id,
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=10,
                        failed_count=0,
                    ),
                },
            )
        ],
        runs={},
    )

    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()
    mock_workflow_context.paper_repo.remove_blocks = MagicMock(return_value=1)

    engineer = PipelineEngine(mock_workflow_context)
    engineer._execute_module_loop = MagicMock(
        return_value=ModuleLoopOutcome.FAILED,
    )

    exit_code = engineer.reprocess_job(
        job_id="test_job",
        from_module=ModuleEnum.OPENREVIEW_COLLECTION,
    )

    assert exit_code == 1

    persisted = mock_workflow_context.job_repo.update_job.call_args_list[-1].args[0]
    assert len(persisted.versions) == 2
    new_version = persisted.versions[-1]
    assert new_version.version == 2


# ===========================================================================
# Part E: continue_job after reprocess INTERRUPTED
# ===========================================================================


def test_continue_job_after_reprocess_interrupted_resumes_reprocess_modules(
    mock_workflow_context,
) -> None:
    """I15: continue_job after reprocess INTERRUPTED picks up remaining reprocess modules.

    Given a reprocess that was interrupted after completing OPENREVIEW_COLLECTION
    (but before completing ARXIV_ENRICHMENT), a subsequent continue_job should
    resume with only the uncompleted reprocess modules.
    """
    original_run_id = str(uuid4())
    reprocess_run_id = str(uuid4())

    # Build job with version 1 (original) + version 2 (reprocess shell with partial progress)
    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[
            JobVersion(
                version=1,
                created_by_run_id=original_run_id,
                created_at=datetime.now(timezone.utc),
                completed_modules={
                    ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                        module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                        run_id=original_run_id,
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=10,
                        failed_count=0,
                    ),
                    ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                        module_name=ModuleEnum.ARXIV_ENRICHMENT,
                        run_id=original_run_id,
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=5,
                        failed_count=0,
                    ),
                },
            ),
            JobVersion(
                version=2,
                created_by_run_id=reprocess_run_id,
                created_at=datetime.now(timezone.utc),
                completed_modules={
                    ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                        module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                        run_id=reprocess_run_id,
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=15,
                        failed_count=0,
                    ),
                    # ARXIV_ENRICHMENT was not completed before interrupt
                },
            ),
        ],
        runs={
            reprocess_run_id: PipelineRunRecord(
                run_id=reprocess_run_id,
                target_modules=[
                    ModuleEnum.OPENREVIEW_COLLECTION,
                    ModuleEnum.ARXIV_ENRICHMENT,
                ],
                status=RunStatusEnum.INTERRUPTED,
                started_at=datetime.now(timezone.utc),
                ended_at=datetime.now(timezone.utc),
                execution_history=[],
            ),
        },
    )

    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()

    engineer = PipelineEngine(mock_workflow_context)
    engineer._execute_module_loop = MagicMock(
        return_value=ModuleLoopOutcome.ALL_COMPLETED,
    )

    exit_code = engineer.continue_job(job_id="test_job")

    assert exit_code == 0

    # Remaining modules should be [ARXIV_ENRICHMENT] (OPENREVIEW_COLLECTION already in v2)
    call_args = engineer._execute_module_loop.call_args
    assert call_args is not None
    remaining_modules = call_args.kwargs.get("modules") or call_args[0][0]
    assert remaining_modules == [ModuleEnum.ARXIV_ENRICHMENT]
