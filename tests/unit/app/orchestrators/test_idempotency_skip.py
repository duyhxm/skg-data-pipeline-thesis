"""Unit tests for idempotency skip in PipelineEngine._execute_module_loop.

Tests verify PESSM-03 §4.1 (I9): modules already COMPLETED or SKIPPED in
the latest JobVersion are skipped during dispatch. Modules with FAILED
status are NOT skipped (they need retry).
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock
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


class TestIdempotencySkip:
    """Unit tests for _execute_module_loop idempotency skip behavior."""

    def test_completed_module_is_skipped(self, mock_workflow_context):
        """I9: Module COMPLETED in version → skipped, no dispatch.

        Purpose: When a module already has COMPLETED status in the latest
        JobVersion, the idempotency check should skip dispatch entirely.
        The existing record is preserved in pending_completions.

        Logic:
          - Create job_doc with a version containing a COMPLETED module
          - Mock _dispatch_module to assert it is NOT called
          - Call _execute_module_loop with the same module
          - Assert result is ALL_COMPLETED, dispatch NOT called
          - Assert module preserved in pending_completions
          - Assert no execution records created
        """
        engine = PipelineEngine(mock_workflow_context)

        # Arrange: job with version containing COMPLETED module
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={}),
            versions=[JobVersion(
                version=1,
                created_by_run_id="r1",
                created_at=datetime.now(timezone.utc),
                completed_modules={
                    ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                        module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                        run_id="r1",
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=10,
                        failed_count=0,
                    ),
                },
            )],
        )
        run_record = PipelineRunRecord(
            run_id=str(uuid4()),
            target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
            status=RunStatusEnum.RUNNING,
            started_at=datetime.now(timezone.utc),
            ended_at=None,
            execution_history=[],
        )

        # Setup: mock _dispatch_module (should NOT be called)
        engine._dispatch_module = MagicMock(
            return_value={"processed_count": 0, "failed_count": 0, "message": ""}
        )
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Execute
        pending = {}
        result = engine._execute_module_loop(
            modules=[ModuleEnum.OPENREVIEW_COLLECTION],
            job_id="test_job",
            run_id="r2",
            run_record=run_record,
            job_doc=job_doc,
            collectors_config={},
            pending_completions=pending,
            job_version_sink=None,
        )

        # Assert
        assert result == ModuleLoopOutcome.ALL_COMPLETED
        engine._dispatch_module.assert_not_called()  # Should NOT dispatch
        assert ModuleEnum.OPENREVIEW_COLLECTION.value in pending  # Preserved in pending
        assert len(run_record.execution_history) == 0  # No execution record created

    def test_failed_module_is_not_skipped(self, mock_workflow_context):
        """I9: Module FAILED in version → dispatched (retry).

        Purpose: A FAILED module must NOT be skipped by the idempotency
        check — it needs to be retried. The check only skips COMPLETED
        and SKIPPED modules.

        Logic:
          - Create job_doc with a version containing a FAILED module
          - Mock _dispatch_module to return success (retry success)
          - Call _execute_module_loop with the same module
          - Assert _dispatch_module IS called exactly once
          - Assert result is ALL_COMPLETED
        """
        engine = PipelineEngine(mock_workflow_context)

        # Arrange: job with version containing FAILED module
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={}),
            versions=[JobVersion(
                version=1,
                created_by_run_id="r1",
                created_at=datetime.now(timezone.utc),
                completed_modules={
                    ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                        module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                        run_id="r1",
                        status=RunStatusEnum.FAILED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=5,
                        failed_count=2,
                    ),
                },
            )],
        )
        run_record = PipelineRunRecord(
            run_id=str(uuid4()),
            target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
            status=RunStatusEnum.RUNNING,
            started_at=datetime.now(timezone.utc),
            ended_at=None,
            execution_history=[],
        )

        # Setup: mock _dispatch_module to return success
        engine._dispatch_module = MagicMock(
            return_value={"processed_count": 5, "failed_count": 0, "message": "ok"}
        )
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Execute
        pending = {}
        result = engine._execute_module_loop(
            modules=[ModuleEnum.OPENREVIEW_COLLECTION],
            job_id="test_job",
            run_id="r2",
            run_record=run_record,
            job_doc=job_doc,
            collectors_config={},
            pending_completions=pending,
            job_version_sink=None,
        )

        # Assert
        assert result == ModuleLoopOutcome.ALL_COMPLETED
        engine._dispatch_module.assert_called_once()  # SHOULD dispatch
        assert ModuleEnum.OPENREVIEW_COLLECTION.value in pending  # Completed in pending

    def test_skipped_module_is_skipped(self, mock_workflow_context):
        """I9: Module SKIPPED in version → skipped, no dispatch.

        Purpose: Same as COMPLETED — a module with SKIPPED status should
        be skipped by the idempotency check. Only COMPLETED and SKIPPED
        trigger the skip; FAILED and others proceed.

        Logic:
          - Create job_doc with a version containing a SKIPPED module
          - Mock _dispatch_module to assert it is NOT called
          - Call _execute_module_loop with the same module
          - Assert result is ALL_COMPLETED, dispatch NOT called
          - Assert module preserved in pending_completions
        """
        engine = PipelineEngine(mock_workflow_context)

        # Arrange: job with version containing SKIPPED module
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={}),
            versions=[JobVersion(
                version=1,
                created_by_run_id="r1",
                created_at=datetime.now(timezone.utc),
                completed_modules={
                    ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                        module_name=ModuleEnum.ARXIV_ENRICHMENT,
                        run_id="r1",
                        status=RunStatusEnum.SKIPPED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=0,
                        failed_count=0,
                    ),
                },
            )],
        )
        run_record = PipelineRunRecord(
            run_id=str(uuid4()),
            target_modules=[ModuleEnum.ARXIV_ENRICHMENT],
            status=RunStatusEnum.RUNNING,
            started_at=datetime.now(timezone.utc),
            ended_at=None,
            execution_history=[],
        )

        # Setup: mock _dispatch_module (should NOT be called)
        engine._dispatch_module = MagicMock(
            return_value={"processed_count": 0, "failed_count": 0, "message": ""}
        )
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Execute
        pending = {}
        result = engine._execute_module_loop(
            modules=[ModuleEnum.ARXIV_ENRICHMENT],
            job_id="test_job",
            run_id="r2",
            run_record=run_record,
            job_doc=job_doc,
            collectors_config={},
            pending_completions=pending,
            job_version_sink=None,
        )

        # Assert
        assert result == ModuleLoopOutcome.ALL_COMPLETED
        engine._dispatch_module.assert_not_called()  # Should NOT dispatch
        assert ModuleEnum.ARXIV_ENRICHMENT.value in pending  # Preserved in pending
        assert len(run_record.execution_history) == 0  # No execution record created

    def test_missing_module_is_dispatched(self, mock_workflow_context):
        """I9: Module NOT in completed_modules → dispatched normally.

        Purpose: When a module is not present in completed_modules at all,
        it should be dispatched normally regardless of whether it appears
        in other entries.

        Logic:
          - Create job_doc with a version containing a DIFFERENT completed module
          - Mock _dispatch_module for a module that is NOT in completed_modules
          - Assert _dispatch_module IS called
        """
        engine = PipelineEngine(mock_workflow_context)

        # Arrange: version with COMPLETED module A, but we dispatch module B
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={}),
            versions=[JobVersion(
                version=1,
                created_by_run_id="r1",
                created_at=datetime.now(timezone.utc),
                completed_modules={
                    ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                        module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                        run_id="r1",
                        status=RunStatusEnum.COMPLETED,
                        finished_at=datetime.now(timezone.utc),
                        processed_count=10,
                        failed_count=0,
                    ),
                },
            )],
        )
        run_record = PipelineRunRecord(
            run_id=str(uuid4()),
            target_modules=[ModuleEnum.ARXIV_ENRICHMENT],
            status=RunStatusEnum.RUNNING,
            started_at=datetime.now(timezone.utc),
            ended_at=None,
            execution_history=[],
        )

        # Setup: mock _dispatch_module for ARXIV_ENRICHMENT
        engine._dispatch_module = MagicMock(
            return_value={"processed_count": 5, "failed_count": 0, "message": "ok"}
        )
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Execute
        pending = {}
        result = engine._execute_module_loop(
            modules=[ModuleEnum.ARXIV_ENRICHMENT],
            job_id="test_job",
            run_id="r2",
            run_record=run_record,
            job_doc=job_doc,
            collectors_config={},
            pending_completions=pending,
            job_version_sink=None,
        )

        # Assert
        assert result == ModuleLoopOutcome.ALL_COMPLETED
        engine._dispatch_module.assert_called_once()  # SHOULD dispatch
        assert ModuleEnum.ARXIV_ENRICHMENT.value in pending  # Completed in pending

    def test_empty_versions_does_not_skip(self, mock_workflow_context):
        """I9: No versions → idempotency check is skipped, module dispatched.

        Purpose: When job_doc.versions is empty (e.g. first run), the
        idempotency check is guarded and does not execute. The module
        proceeds to dispatch normally.

        Logic:
          - Create job_doc with empty versions list
          - Mock _dispatch_module to return success
          - Assert _dispatch_module IS called
        """
        engine = PipelineEngine(mock_workflow_context)

        # Arrange: no versions
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={}),
            versions=[],
        )
        run_record = PipelineRunRecord(
            run_id=str(uuid4()),
            target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
            status=RunStatusEnum.RUNNING,
            started_at=datetime.now(timezone.utc),
            ended_at=None,
            execution_history=[],
        )

        # Setup: mock _dispatch_module
        engine._dispatch_module = MagicMock(
            return_value={"processed_count": 5, "failed_count": 0, "message": "ok"}
        )
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Execute
        pending = {}
        result = engine._execute_module_loop(
            modules=[ModuleEnum.OPENREVIEW_COLLECTION],
            job_id="test_job",
            run_id="r2",
            run_record=run_record,
            job_doc=job_doc,
            collectors_config={},
            pending_completions=pending,
            job_version_sink=None,
        )

        # Assert
        assert result == ModuleLoopOutcome.ALL_COMPLETED
        engine._dispatch_module.assert_called_once()  # SHOULD dispatch
        assert ModuleEnum.OPENREVIEW_COLLECTION.value in pending
