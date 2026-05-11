from datetime import datetime, timezone
from unittest.mock import MagicMock, call, patch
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


def test_reprocess_only_reexecutes_completed_modules_from_from_module(
    mock_workflow_context,
):
    v1_run_id = str(uuid4())
    completed_modules = {
        ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
            module_name=ModuleEnum.OPENREVIEW_COLLECTION,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=10,
            failed_count=0,
        ),
        ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
            module_name=ModuleEnum.ARXIV_ENRICHMENT,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=10,
            failed_count=0,
        ),
        ModuleEnum.CSO_ENRICHMENT.value: ModuleVersionRecord(
            module_name=ModuleEnum.CSO_ENRICHMENT,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=10,
            failed_count=0,
        ),
        ModuleEnum.QUALITY_GATE.value: ModuleVersionRecord(
            module_name=ModuleEnum.QUALITY_GATE,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=10,
            failed_count=0,
        ),
    }
    job_doc = PipelineJobDocument(
        job_id="job_1",
        config=RunConfig(collectors_config={}),
        versions=[
            JobVersion(
                version=1,
                created_by_run_id=v1_run_id,
                completed_modules=completed_modules,
                created_at=datetime.now(timezone.utc),
            )
        ],
        runs={
            v1_run_id: PipelineRunRecord(
                run_id=v1_run_id,
                target_modules=[
                    ModuleEnum.OPENREVIEW_COLLECTION,
                    ModuleEnum.ARXIV_ENRICHMENT,
                    ModuleEnum.CSO_ENRICHMENT,
                    ModuleEnum.QUALITY_GATE,
                    ModuleEnum.PDF_DOWNLOAD,
                ],
                status=RunStatusEnum.COMPLETED,
                started_at=datetime.now(timezone.utc),
                ended_at=datetime.now(timezone.utc),
                execution_history=[],
            )
        },
        created_at=datetime.now(timezone.utc),
        last_updated_at=datetime.now(timezone.utc),
    )

    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()
    mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock(return_value=1)

    engine = PipelineEngine(mock_workflow_context)
    engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

    # quality_gate intentionally not registered for re-execution.
    mock_registry = {
        ModuleEnum.CSO_ENRICHMENT: MagicMock(),
    }
    with patch("skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry):
        result = engine.reprocess_job(
            job_id="job_1",
            from_module=ModuleEnum.CSO_ENRICHMENT,
        )

    assert result == 0
    modules_to_reexecute = engine._execute_module_loop.call_args[0][0]
    assert modules_to_reexecute == [ModuleEnum.CSO_ENRICHMENT]
    mock_workflow_context.paper_repo.remove_blocks_atomic.assert_has_calls(
        [
            call(
                job_id="job_1",
                block_names=[
                    "semantics.cso_topics",
                    "semantics.raw_references.cso_enrichment",
                    "audit.last_updated_at",
                    "audit.last_updated_by_run_id",
                ],
                stage_name=ModuleEnum.CSO_ENRICHMENT.value,
            ),
            call(
                job_id="job_1",
                block_names=[
                    "governance.qc_issues",
                    "governance.qc_checked_at",
                    "dedup_key",
                    "audit.last_updated_at",
                    "audit.last_updated_by_run_id",
                ],
                stage_name=ModuleEnum.QUALITY_GATE.value,
            ),
        ],
        any_order=False,
    )


def test_reprocess_pdf_download_rollback_stays_in_ownership_scope(
    mock_workflow_context,
):
    v1_run_id = str(uuid4())
    completed_modules = {
        ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
            module_name=ModuleEnum.OPENREVIEW_COLLECTION,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=10,
            failed_count=0,
        ),
        ModuleEnum.PDF_DOWNLOAD.value: ModuleVersionRecord(
            module_name=ModuleEnum.PDF_DOWNLOAD,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=9,
            failed_count=1,
        ),
    }
    job_doc = PipelineJobDocument(
        job_id="job_pdf",
        config=RunConfig(collectors_config={}),
        versions=[
            JobVersion(
                version=1,
                created_by_run_id=v1_run_id,
                completed_modules=completed_modules,
                created_at=datetime.now(timezone.utc),
            )
        ],
        runs={
            v1_run_id: PipelineRunRecord(
                run_id=v1_run_id,
                target_modules=[
                    ModuleEnum.OPENREVIEW_COLLECTION,
                    ModuleEnum.PDF_DOWNLOAD,
                ],
                status=RunStatusEnum.COMPLETED,
                started_at=datetime.now(timezone.utc),
                ended_at=datetime.now(timezone.utc),
                execution_history=[],
            )
        },
        created_at=datetime.now(timezone.utc),
        last_updated_at=datetime.now(timezone.utc),
    )

    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()
    mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock(return_value=1)

    engine = PipelineEngine(mock_workflow_context)
    engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

    mock_registry = {ModuleEnum.PDF_DOWNLOAD: MagicMock()}
    with patch("skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry):
        result = engine.reprocess_job(
            job_id="job_pdf",
            from_module=ModuleEnum.PDF_DOWNLOAD,
        )

    assert result == 0
    rollback_call = mock_workflow_context.paper_repo.remove_blocks_atomic.call_args
    block_names = rollback_call.kwargs["block_names"]
    assert "artifacts.pdf" in block_names
    assert "artifacts.raw_references.pdf_download" in block_names
    assert "governance.state" not in block_names
    assert "governance.is_valid" not in block_names
    assert "artifacts.markdown" not in block_names
    assert rollback_call.kwargs["stage_name"] == ModuleEnum.PDF_DOWNLOAD.value


def test_reprocess_pdf_parsing_rollback_preserves_pdf_artifact(
    mock_workflow_context,
):
    v1_run_id = str(uuid4())
    completed_modules = {
        ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
            module_name=ModuleEnum.OPENREVIEW_COLLECTION,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=10,
            failed_count=0,
        ),
        ModuleEnum.PDF_DOWNLOAD.value: ModuleVersionRecord(
            module_name=ModuleEnum.PDF_DOWNLOAD,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=9,
            failed_count=1,
        ),
        ModuleEnum.PDF_PARSING.value: ModuleVersionRecord(
            module_name=ModuleEnum.PDF_PARSING,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=9,
            failed_count=1,
        ),
    }
    job_doc = PipelineJobDocument(
        job_id="job_pdf_parsing",
        config=RunConfig(collectors_config={}),
        versions=[
            JobVersion(
                version=1,
                created_by_run_id=v1_run_id,
                completed_modules=completed_modules,
                created_at=datetime.now(timezone.utc),
            )
        ],
        runs={
            v1_run_id: PipelineRunRecord(
                run_id=v1_run_id,
                target_modules=[
                    ModuleEnum.OPENREVIEW_COLLECTION,
                    ModuleEnum.PDF_DOWNLOAD,
                    ModuleEnum.PDF_PARSING,
                ],
                status=RunStatusEnum.COMPLETED,
                started_at=datetime.now(timezone.utc),
                ended_at=datetime.now(timezone.utc),
                execution_history=[],
            )
        },
        created_at=datetime.now(timezone.utc),
        last_updated_at=datetime.now(timezone.utc),
    )

    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()
    mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock(return_value=1)

    engine = PipelineEngine(mock_workflow_context)
    engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

    mock_registry = {ModuleEnum.PDF_PARSING: MagicMock()}
    with patch("skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry):
        result = engine.reprocess_job(
            job_id="job_pdf_parsing",
            from_module=ModuleEnum.PDF_PARSING,
        )

    assert result == 0
    rollback_call = mock_workflow_context.paper_repo.remove_blocks_atomic.call_args
    block_names = rollback_call.kwargs["block_names"]
    assert "artifacts.markdown" in block_names
    assert "artifacts.raw_references.pdf_parsing" in block_names
    assert "artifacts.pdf" not in block_names
    assert "artifacts.raw_references.pdf_download" not in block_names
    assert rollback_call.kwargs["stage_name"] == ModuleEnum.PDF_PARSING.value
