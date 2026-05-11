from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

from skg_pipeline.app.orchestrators.pipeline_engine import ModuleLoopOutcome, PipelineEngine
from skg_pipeline.contracts.models.enums import ModuleEnum, RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import (
    JobVersion,
    ModuleVersionRecord,
    PipelineJobDocument,
    PipelineRunRecord,
    RunConfig,
)


def _make_completed_record(module: ModuleEnum, run_id: str) -> ModuleVersionRecord:
    return ModuleVersionRecord(
        module_name=module,
        run_id=run_id,
        status=RunStatusEnum.COMPLETED,
        finished_at=datetime.now(timezone.utc),
        processed_count=1,
        failed_count=0,
    )


def _make_reprocess_job(
    completed_modules: list[ModuleEnum],
    target_modules: list[ModuleEnum],
) -> PipelineJobDocument:
    run_id = str(uuid4())
    completed_map = {
        module.value: _make_completed_record(module, run_id)
        for module in completed_modules
    }
    return PipelineJobDocument(
        job_id="job_1",
        config=RunConfig(collectors_config={}),
        versions=[
            JobVersion(
                version=1,
                created_by_run_id=run_id,
                completed_modules=completed_map,
                created_at=datetime.now(timezone.utc),
            )
        ],
        runs={
            run_id: PipelineRunRecord(
                run_id=run_id,
                target_modules=target_modules,
                status=RunStatusEnum.COMPLETED,
                started_at=datetime.now(timezone.utc),
                ended_at=datetime.now(timezone.utc),
                execution_history=[],
            )
        },
        created_at=datetime.now(timezone.utc),
        last_updated_at=datetime.now(timezone.utc),
    )


def test_reprocess_persists_checkpoint_before_execute_loop(mock_workflow_context):
    job_doc = _make_reprocess_job(
        completed_modules=[
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
            ModuleEnum.CSO_ENRICHMENT,
        ],
        target_modules=[
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
            ModuleEnum.CSO_ENRICHMENT,
        ],
    )
    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()
    mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock(return_value=1)

    engine = PipelineEngine(mock_workflow_context)

    def _execute_assert_checkpoint(*args, **kwargs):
        assert mock_workflow_context.job_repo.update_job.call_count >= 1
        first_persisted_job = mock_workflow_context.job_repo.update_job.call_args_list[0].args[0]
        assert len(first_persisted_job.versions) == 2
        return ModuleLoopOutcome.ALL_COMPLETED

    engine._execute_module_loop = MagicMock(side_effect=_execute_assert_checkpoint)

    with patch(
        "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY",
        {
            ModuleEnum.ARXIV_ENRICHMENT: MagicMock(),
            ModuleEnum.CSO_ENRICHMENT: MagicMock(),
        },
    ):
        result = engine.reprocess_job(
            job_id="job_1",
            from_module=ModuleEnum.ARXIV_ENRICHMENT,
        )

    assert result == 0


def test_reprocess_continues_when_remove_blocks_raises(mock_workflow_context):
    job_doc = _make_reprocess_job(
        completed_modules=[
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
            ModuleEnum.CSO_ENRICHMENT,
        ],
        target_modules=[
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
            ModuleEnum.CSO_ENRICHMENT,
        ],
    )
    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()
    mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock(
        side_effect=RuntimeError("rollback failure")
    )

    engine = PipelineEngine(mock_workflow_context)
    engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

    with patch(
        "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY",
        {
            ModuleEnum.ARXIV_ENRICHMENT: MagicMock(),
            ModuleEnum.CSO_ENRICHMENT: MagicMock(),
        },
    ):
        result = engine.reprocess_job(
            job_id="job_1",
            from_module=ModuleEnum.ARXIV_ENRICHMENT,
        )

    assert result == 0
    assert engine._execute_module_loop.called


def test_reprocess_rolls_back_quality_gate_owned_fields(mock_workflow_context):
    job_doc = _make_reprocess_job(
        completed_modules=[ModuleEnum.QUALITY_GATE],
        target_modules=[ModuleEnum.QUALITY_GATE],
    )
    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()
    mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock(return_value=1)

    engine = PipelineEngine(mock_workflow_context)
    engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

    with patch(
        "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY",
        {ModuleEnum.QUALITY_GATE: MagicMock()},
    ):
        result = engine.reprocess_job(
            job_id="job_1",
            from_module=ModuleEnum.QUALITY_GATE,
        )

    assert result == 0
    mock_workflow_context.paper_repo.remove_blocks_atomic.assert_called_once_with(
        job_id="job_1",
        block_names=[
            "governance.qc_issues",
            "governance.qc_checked_at",
            "dedup_key",
            "audit.last_updated_at",
            "audit.last_updated_by_run_id",
        ],
        stage_name=ModuleEnum.QUALITY_GATE.value,
    )
