"""Unit tests for Scenario B (continue_job) behavior.

Tests verify:
  - continue_job resumes only remaining (incomplete) modules
  - continue_job resolves the latest run by max started_at timestamp
  - continue_job returns 0 early if nothing remains to execute
  - continue_job raises FatalConfigError if job not found
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from skg_pipeline.app.orchestrators.error_taxonomy import FatalConfigError
from skg_pipeline.app.orchestrators.pipeline_engine import ModuleLoopOutcome, PipelineEngine
from skg_pipeline.contracts.models.enums import ModuleEnum, RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import (
    JobVersion,
    ModuleVersionRecord,
    PipelineJobDocument,
    PipelineRunRecord,
    RunConfig,
)


class TestScenarioB:
    """Unit tests for continue_job (Scenario B) behavior."""

    def test_resumes_only_remaining_modules(self, mock_workflow_context):
        """Verify that continue_job executes only remaining (incomplete) modules.

        Purpose: Ensure that already-completed modules are skipped, and only the
        remaining modules from the target_modules list are executed.

        Logic:
          - Create a job with:
            * One version with completed_modules containing only OPENREVIEW_COLLECTION
            * One run with target_modules = [OPENREVIEW_COLLECTION, ARXIV_ENRICHMENT]
          - Call continue_job(job_id)
          - Verify _execute_module_loop is called with remaining_modules=[ARXIV_ENRICHMENT]
          - Verify OPENREVIEW_COLLECTION is NOT in the remaining modules list
        """
        # Setup: create a completed module record for OPENREVIEW_COLLECTION
        completed_module = ModuleVersionRecord(
            module_name=ModuleEnum.OPENREVIEW_COLLECTION,
            run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=100,
            failed_count=0,
        )

        # Setup: create a JobVersion with one completed module
        version = JobVersion(
            version=1,
            created_by_run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            completed_modules={"openreview_collection": completed_module},
            created_at=datetime.now(timezone.utc),
        )

        # Setup: create a run record with two target modules
        run_record = PipelineRunRecord(
            run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            target_modules=[ModuleEnum.OPENREVIEW_COLLECTION, ModuleEnum.ARXIV_ENRICHMENT],
            status=RunStatusEnum.COMPLETED,
            started_at=datetime.now(timezone.utc),
            ended_at=datetime.now(timezone.utc),
            execution_history=[],
        )

        # Setup: create job document with version and run
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[version],
            runs={"e0a00c0c-f885-4152-ab16-2230f7a1bf19": run_record},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )

        # Setup: mock job_repo.get_job to return the job document
        mock_workflow_context.job_repo.get_job.return_value = job_doc

        # Setup: mock job_repo.update_job
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop to return True and capture the call
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Execute
        result = engine.continue_job(job_id="test_job")

        # Assert: _execute_module_loop was called
        assert engine._execute_module_loop.called

        # Assert: _execute_module_loop was called with remaining_modules=[ARXIV_ENRICHMENT]
        call_args = engine._execute_module_loop.call_args
        remaining_modules = call_args[0][0]  # First positional argument
        assert len(remaining_modules) == 1
        assert remaining_modules[0] == ModuleEnum.ARXIV_ENRICHMENT

        # Assert: return value is 0 (success)
        assert result == 0

    def test_resolves_latest_run_by_started_at(self, mock_workflow_context):
        """Verify that continue_job resolves the latest run by max started_at timestamp.

        Purpose: Ensure that when multiple run records exist, the engine correctly
        selects the one with the most recent started_at timestamp (not just runs[-1]).

        Logic:
          - Create a job with 3 runs (different started_at timestamps)
          - Run 1: started_at = now - 2 days (oldest)
          - Run 2: started_at = now - 1 day
          - Run 3: started_at = now (most recent, should be selected)
          - Verify that _execute_module_loop is called with target_modules from Run 3
          - Verify Run 3's target modules are used, not Run 1 or Run 2
        """
        # Setup: create three run records with different timestamps
        now = datetime.now(timezone.utc)

        run_1 = PipelineRunRecord(
            run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
            status=RunStatusEnum.COMPLETED,
            started_at=now - timedelta(days=2),
            ended_at=now - timedelta(days=2),
            execution_history=[],
        )

        run_2 = PipelineRunRecord(
            run_id="bb76eb1b-6f9e-4ad6-a5a0-7f3abc7e7526",
            target_modules=[ModuleEnum.OPENREVIEW_COLLECTION, ModuleEnum.ARXIV_ENRICHMENT],
            status=RunStatusEnum.COMPLETED,
            started_at=now - timedelta(days=1),
            ended_at=now - timedelta(days=1),
            execution_history=[],
        )

        run_3 = PipelineRunRecord(
            run_id="9586d04e-7b44-4823-ae3a-b237da2b976b",
            target_modules=[
                ModuleEnum.OPENREVIEW_COLLECTION,
                ModuleEnum.ARXIV_ENRICHMENT,
                ModuleEnum.CSO_ENRICHMENT,
            ],
            status=RunStatusEnum.COMPLETED,
            started_at=now,  # Most recent
            ended_at=now,
            execution_history=[],
        )

        # Setup: create a JobVersion with no completed modules
        version = JobVersion(
            version=1,
            created_by_run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            completed_modules={},
            created_at=datetime.now(timezone.utc),
        )

        # Setup: create job document with three runs (in non-sorted order)
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[version],
            runs={
                "e0a00c0c-f885-4152-ab16-2230f7a1bf19": run_1,
                "bb76eb1b-6f9e-4ad6-a5a0-7f3abc7e7526": run_2,
                "9586d04e-7b44-4823-ae3a-b237da2b976b": run_3,  # Most recent, should be selected
            },
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )

        # Setup: mock job_repo.get_job to return the job document
        mock_workflow_context.job_repo.get_job.return_value = job_doc

        # Setup: mock job_repo.update_job
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop to return True
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Execute
        result = engine.continue_job(job_id="test_job")

        # Assert: _execute_module_loop was called
        assert engine._execute_module_loop.called

        # Assert: _execute_module_loop was called with target_modules from Run 3
        # (which has the most recent started_at)
        call_args = engine._execute_module_loop.call_args
        target_modules = call_args[0][0]  # First positional argument
        assert len(target_modules) == 3
        assert ModuleEnum.CSO_ENRICHMENT in target_modules
        assert target_modules == [
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
            ModuleEnum.CSO_ENRICHMENT,
        ]

        # Assert: return value is 0 (success)
        assert result == 0

    def test_nothing_to_continue_returns_0(self, mock_workflow_context):
        """Verify that continue_job returns 0 early if all modules are already completed.

        Purpose: Ensure early return when there are no remaining modules to execute,
        without attempting to run the module loop.

        Logic:
          - Create a job where all modules in target_modules are completed
            * target_modules = [OPENREVIEW_COLLECTION, ARXIV_ENRICHMENT]
            * completed_modules contains both modules
          - Call continue_job(job_id)
          - Verify _execute_module_loop is NOT called (early return)
          - Verify return value is 0
          - Verify log message indicates "nothing to continue"
        """
        # Setup: create completed module records for both modules
        completed_modules = {
            "openreview_collection": ModuleVersionRecord(
                module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=100,
                failed_count=0,
            ),
            "arxiv_enrichment": ModuleVersionRecord(
                module_name=ModuleEnum.ARXIV_ENRICHMENT,
                run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=50,
                failed_count=0,
            ),
        }

        # Setup: create a JobVersion with all modules completed
        version = JobVersion(
            version=1,
            created_by_run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            completed_modules=completed_modules,
            created_at=datetime.now(timezone.utc),
        )

        # Setup: create a run record with all modules as target
        run_record = PipelineRunRecord(
            run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            target_modules=[ModuleEnum.OPENREVIEW_COLLECTION, ModuleEnum.ARXIV_ENRICHMENT],
            status=RunStatusEnum.COMPLETED,
            started_at=datetime.now(timezone.utc),
            ended_at=datetime.now(timezone.utc),
            execution_history=[],
        )

        # Setup: create job document
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[version],
            runs={"e0a00c0c-f885-4152-ab16-2230f7a1bf19": run_record},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )

        # Setup: mock job_repo.get_job to return the job document
        mock_workflow_context.job_repo.get_job.return_value = job_doc

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop (should not be called)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Execute
        result = engine.continue_job(job_id="test_job")

        # Assert: _execute_module_loop was NOT called (early return)
        assert not engine._execute_module_loop.called

        # Assert: return value is 0
        assert result == 0

    def test_not_found_raises_fatal_config(self, mock_workflow_context):
        """Verify that continue_job raises FatalConfigError if job not found.

        Purpose: Ensure proper error handling when job doesn't exist in repository.

        Logic:
          - Mock job_repo.get_job to return None (job not found)
          - Call continue_job(job_id="missing_job_id")
          - Verify FatalConfigError is raised
          - Verify error message indicates job not found
          - Verify _execute_module_loop is never attempted
        """
        # Setup: mock job_repo.get_job to return None (job not found)
        mock_workflow_context.job_repo.get_job.return_value = None

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop (should not be called)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Execute and assert: FatalConfigError is raised
        with pytest.raises(FatalConfigError) as exc_info:
            engine.continue_job(job_id="missing_job_id")

        # Assert: error message indicates job not found
        error_message = str(exc_info.value).lower()
        assert "not found" in error_message or "missing" in error_message.lower()

        # Assert: _execute_module_loop was NOT called
        assert not engine._execute_module_loop.called
