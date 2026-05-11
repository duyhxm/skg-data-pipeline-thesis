"""Graceful shutdown: coordinator semantics and engine module-loop integration."""

from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

from skg_pipeline.app.orchestrators.pipeline_engine import (
    ModuleLoopOutcome,
    PipelineEngine,
)
from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.app.orchestrators.error_taxonomy import FatalPipelineError
from skg_pipeline.contracts.models.enums import ModuleEnum, RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import (
    JobVersion,
    ModuleVersionRecord,
    PipelineJobDocument,
    PipelineRunRecord,
    RunConfig,
)


def test_shutdown_coordinator_idempotent_sigint_exit() -> None:
    c = ShutdownCoordinator()
    assert not c.is_shutdown_requested()
    c.request_shutdown("SIGINT")
    assert c.is_shutdown_requested()
    c.request_shutdown("SIGINT")  # idempotent
    assert c.reason == "SIGINT"
    assert c.preferred_exit_code() == 130


def test_shutdown_coordinator_sigterm_prefers_exit_143() -> None:
    c = ShutdownCoordinator()
    c.request_shutdown("SIGTERM")
    assert c.preferred_exit_code() == 143


def test_between_modules_shutdown_flushes_completed_into_job_version(
    mock_workflow_context,
) -> None:
    """G-1: partial completion must snapshot into JobVersion when loop exits early."""
    gen = iter([False, True])
    ctx = mock_workflow_context
    engineer = PipelineEngine(ctx)
    engineer._shutdown_requested = MagicMock(
        side_effect=lambda: next(gen, True),
    )

    engineer._dispatch_module = MagicMock(
        return_value={
            "processed_count": 1,
            "failed_count": 0,
            "message": "ok",
        }
    )

    job_doc = PipelineJobDocument(
        job_id="j1",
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
        [ModuleEnum.OPENREVIEW_COLLECTION, ModuleEnum.ARXIV_ENRICHMENT],
        "j1",
        run_record.run_id,
        run_record,
        job_doc,
        {},
        pending,
        job_version_sink=None,
    )

    assert outcome == ModuleLoopOutcome.INTERRUPTED
    assert not pending
    assert job_doc.versions
    assert (
        ModuleEnum.OPENREVIEW_COLLECTION.value in job_doc.versions[0].completed_modules
    )
    engineer._dispatch_module.assert_called_once()


def test_workflow_interrupt_result_marks_interrupted_execution(
    mock_workflow_context,
) -> None:
    engineer = PipelineEngine(mock_workflow_context)

    engineer._dispatch_module = MagicMock(
        return_value={
            "interrupted": True,
            "processed_count": 1,
            "failed_count": 0,
            "message": "cooperative_shutdown",
        }
    )

    job_doc = PipelineJobDocument(
        job_id="j1",
        config=RunConfig(collectors_config={}),
        versions=[],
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
        [ModuleEnum.OPENREVIEW_COLLECTION],
        "j1",
        run_record.run_id,
        run_record,
        job_doc,
        {},
        pending,
        job_version_sink=None,
    )

    assert outcome == ModuleLoopOutcome.INTERRUPTED
    assert not pending
    assert job_doc.versions == []
    assert len(run_record.execution_history) == 1
    assert run_record.execution_history[0].status == RunStatusEnum.INTERRUPTED
    assert run_record.execution_history[0].message == "cooperative_shutdown"


def test_run_job_returns_shutdown_exit_when_cooperative_interrupt(
    mock_workflow_context,
) -> None:
    mock_workflow_context.job_repo.get_job.return_value = None
    mock_workflow_context.job_repo.create_job = MagicMock()
    mock_workflow_context.job_repo.update_job = MagicMock()
    coordinator = ShutdownCoordinator()

    ctx = replace(mock_workflow_context, shutdown=coordinator)

    coordinator.request_shutdown("SIGTERM")
    engineer = PipelineEngine(ctx)

    engineer._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.INTERRUPTED)

    code = engineer.run_job(
        job_id="j1",
        target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        collectors_config={"openreview_collection": {}},
    )
    assert code == 143
    persisted_job_doc = mock_workflow_context.job_repo.update_job.call_args_list[-1].args[0]
    latest_run = max(persisted_job_doc.runs.values(), key=lambda r: r.started_at)
    assert latest_run.status == RunStatusEnum.INTERRUPTED


def test_run_job_failed_path_merges_completed_modules_into_version(
    mock_workflow_context,
) -> None:
    """G-1 invariant: fatal failure after partial progress still snapshots completions."""
    mock_workflow_context.job_repo.get_job.return_value = None
    mock_workflow_context.job_repo.create_job = MagicMock()
    mock_workflow_context.job_repo.update_job = MagicMock()

    engineer = PipelineEngine(mock_workflow_context)
    engineer._dispatch_module = MagicMock(
        side_effect=[
            {"processed_count": 3, "failed_count": 0, "message": "ok"},
            FatalPipelineError(error_code="FATAL_X", message="boom"),
        ]
    )

    exit_code = engineer.run_job(
        job_id="job-failed-after-one",
        target_modules=[
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
        ],
        collectors_config={},
    )

    assert exit_code == 1
    persisted_job_doc = mock_workflow_context.job_repo.update_job.call_args_list[-1].args[0]
    assert persisted_job_doc.versions
    completed = persisted_job_doc.versions[-1].completed_modules
    assert ModuleEnum.OPENREVIEW_COLLECTION.value in completed
    assert ModuleEnum.ARXIV_ENRICHMENT.value not in completed


def test_reprocess_interrupt_appends_partial_new_version_only(
    mock_workflow_context,
) -> None:
    """G-6 invariant: interrupted reprocess appends shell only when progress exists."""
    original_run_id = str(uuid4())
    job_doc = PipelineJobDocument(
        job_id="job-reprocess-int",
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
                        processed_count=1,
                        failed_count=0,
                    ),
                    ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                        module_name=ModuleEnum.ARXIV_ENRICHMENT,
                        run_id=original_run_id,
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=1,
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
        modules,
        job_id,
        run_id,
        run_record,
        job_doc_param,
        collectors_config,
        pending_completions,
        *,
        job_version_sink,
    ):
        first = modules[0]
        pending_completions[first.value] = ModuleVersionRecord(
            module_name=first,
            run_id=run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=2,
            failed_count=0,
        )
        return ModuleLoopOutcome.INTERRUPTED

    engineer._execute_module_loop = MagicMock(side_effect=_loop_interrupt_after_first)

    exit_code = engineer.reprocess_job(
        job_id="job-reprocess-int",
        from_module=ModuleEnum.OPENREVIEW_COLLECTION,
    )
    assert exit_code == 130

    persisted_job_doc = mock_workflow_context.job_repo.update_job.call_args_list[-1].args[0]
    assert len(persisted_job_doc.versions) == 2
    new_version = persisted_job_doc.versions[-1]
    assert ModuleEnum.OPENREVIEW_COLLECTION.value in new_version.completed_modules
    assert ModuleEnum.ARXIV_ENRICHMENT.value not in new_version.completed_modules


def test_reprocess_interrupt_before_any_completion_still_persists_new_version(
    mock_workflow_context,
) -> None:
    """Rollback metadata must remain durable even when interruption happens immediately."""
    original_run_id = str(uuid4())
    job_doc = PipelineJobDocument(
        job_id="job-reprocess-zero-progress",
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
                        processed_count=1,
                        failed_count=0,
                    ),
                    ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                        module_name=ModuleEnum.ARXIV_ENRICHMENT,
                        run_id=original_run_id,
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=1,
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
    engineer._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.INTERRUPTED)

    exit_code = engineer.reprocess_job(
        job_id="job-reprocess-zero-progress",
        from_module=ModuleEnum.OPENREVIEW_COLLECTION,
    )
    assert exit_code == 130

    persisted_job_doc = mock_workflow_context.job_repo.update_job.call_args_list[-1].args[0]
    assert len(persisted_job_doc.versions) == 2
    new_version = persisted_job_doc.versions[-1]
    assert new_version.version == 2
    # zero-progress interrupt keeps only upstream kept modules (none for from_module=openreview).
    assert new_version.completed_modules == {}


def test_reprocess_failed_before_any_completion_still_persists_new_version(
    mock_workflow_context,
) -> None:
    """Rollback metadata must remain durable even on immediate FAILED outcome."""
    original_run_id = str(uuid4())
    job_doc = PipelineJobDocument(
        job_id="job-reprocess-zero-progress-failed",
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
                        processed_count=1,
                        failed_count=0,
                    ),
                    ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                        module_name=ModuleEnum.ARXIV_ENRICHMENT,
                        run_id=original_run_id,
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=1,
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
    engineer._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.FAILED)

    exit_code = engineer.reprocess_job(
        job_id="job-reprocess-zero-progress-failed",
        from_module=ModuleEnum.OPENREVIEW_COLLECTION,
    )
    assert exit_code == 1

    persisted_job_doc = mock_workflow_context.job_repo.update_job.call_args_list[-1].args[0]
    assert len(persisted_job_doc.versions) == 2
    new_version = persisted_job_doc.versions[-1]
    assert new_version.version == 2
    assert new_version.completed_modules == {}
