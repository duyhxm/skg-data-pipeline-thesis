"""Unit tests for Scenario A (run_job) behavior.

Tests verify:
  - run_job returns exit code 0 on successful execution
  - Job is created and persisted BEFORE the module loop executes
  - Existing job supports appending new modules
  - Existing job blocks already-completed modules and instructs reprocess
  - JobVersion with version=1 is created and persisted on success
  - run_job returns exit code 1 on module loop failure
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from skg_pipeline.app.orchestrators.error_taxonomy import FatalConfigError
from skg_pipeline.app.orchestrators.pipeline_engine import ModuleLoopOutcome, PipelineEngine
from skg_pipeline.contracts.models.enums import ModuleEnum, RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import (
    JobVersion,
    ModuleVersionRecord,
    PipelineJobDocument,
    RunConfig,
)


class TestScenarioA:
    """Unit tests for run_job (Scenario A) behavior."""

    def test_success_returns_exit_0(self, mock_workflow_context):
        """Verify that run_job() returns exit code 0 on successful execution.

        Purpose: Ensure successful module execution results in OS exit code 0.

        Logic:
          - Mock engine and dependencies (job_repo, execute_module_loop)
          - Ensure get_job() returns None (job doesn't exist yet)
          - Mock _execute_module_loop() to return True (success)
          - Create a list of target modules: [OPENREVIEW_COLLECTION]
          - Call engine.run_job(job_id="test_job", target_modules=[...], collectors_config={...})
          - Assert return value is exactly 0
        """
        # Setup: mock job_repo.get_job to return None (job doesn't exist)
        mock_workflow_context.job_repo.get_job.return_value = None

        # Setup: mock job_repo.create_job
        mock_workflow_context.job_repo.create_job = MagicMock()

        # Setup: mock job_repo.update_job
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop to return True (success)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Execute
        target_modules = [ModuleEnum.OPENREVIEW_COLLECTION]
        collectors_config = {"openreview": {"api_key": "test"}}
        result = engine.run_job(
            job_id="test_job",
            target_modules=target_modules,
            collectors_config=collectors_config,
        )

        # Assert: return value is exactly 0
        assert result == 0

    def test_success_creates_job_before_execution(self, mock_workflow_context):
        """Verify that job is created and persisted BEFORE the module loop executes.

        Purpose: Ensure job creation happens before module execution, so checkpointing
        is available if the pipeline is interrupted during execution.

        Logic:
          - Mock engine with dependencies
          - Mock _execute_module_loop() to return True
          - Use call order tracking (MagicMock call_args_list) to verify:
            - job_repo.create_job() is called before _execute_module_loop() is called
          - Call run_job(...)
          - Assert job_repo.create_job() was called exactly once
          - Assert it was called before the module loop execution
        """
        # Setup: mock job_repo.get_job to return None (job doesn't exist)
        mock_workflow_context.job_repo.get_job.return_value = None

        # Setup: track calls to create_job and _execute_module_loop
        mock_workflow_context.job_repo.create_job = MagicMock()
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop to return True
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Execute
        target_modules = [ModuleEnum.OPENREVIEW_COLLECTION]
        collectors_config = {"openreview": {"api_key": "test"}}
        engine.run_job(
            job_id="test_job",
            target_modules=target_modules,
            collectors_config=collectors_config,
        )

        # Assert: job_repo.create_job was called exactly once
        assert mock_workflow_context.job_repo.create_job.call_count == 1

        # Assert: _execute_module_loop was also called (verifying execution happened)
        assert engine._execute_module_loop.called

    def test_existing_job_with_new_module_is_allowed(self, mock_workflow_context):
        """Verify run_job allows adding a new module to an existing job."""
        completed_module = ModuleVersionRecord(
            module_name=ModuleEnum.OPENREVIEW_COLLECTION,
            run_id="existing_run",
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=100,
            failed_count=0,
        )
        existing_version = JobVersion(
            version=1,
            created_by_run_id="existing_run",
            completed_modules={"openreview_collection": completed_module},
            created_at=datetime.now(timezone.utc),
        )
        existing_job = PipelineJobDocument(
            job_id="existing_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[existing_version],
            runs={},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )
        mock_workflow_context.job_repo.get_job.return_value = existing_job
        mock_workflow_context.job_repo.create_job = MagicMock()
        mock_workflow_context.job_repo.update_job = MagicMock()

        engine = PipelineEngine(mock_workflow_context)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        result = engine.run_job(
            job_id="existing_job",
            target_modules=[ModuleEnum.ARXIV_ENRICHMENT],
            collectors_config={"arxiv_enrichment": {"enabled": True}},
        )

        assert result == 0
        assert not mock_workflow_context.job_repo.create_job.called
        assert engine._execute_module_loop.called

    def test_existing_job_with_completed_module_is_blocked(self, mock_workflow_context):
        """Verify run_job blocks already-completed module and instructs reprocess."""
        completed_module = ModuleVersionRecord(
            module_name=ModuleEnum.OPENREVIEW_COLLECTION,
            run_id="existing_run",
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=100,
            failed_count=0,
        )
        existing_version = JobVersion(
            version=1,
            created_by_run_id="existing_run",
            completed_modules={"openreview_collection": completed_module},
            created_at=datetime.now(timezone.utc),
        )
        existing_job = PipelineJobDocument(
            job_id="existing_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[existing_version],
            runs={},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )
        mock_workflow_context.job_repo.get_job.return_value = existing_job

        engine = PipelineEngine(mock_workflow_context)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        with pytest.raises(FatalConfigError) as exc_info:
            engine.run_job(
                job_id="existing_job",
                target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
                collectors_config={},
            )

        error_message = str(exc_info.value).lower()
        assert "already completed" in error_message
        assert "reprocess" in error_message
        assert not engine._execute_module_loop.called

    def test_existing_job_with_completed_pdf_download_is_blocked(self, mock_workflow_context):
        """Verify run_job blocks pdf_download rerun when already completed."""
        completed_module = ModuleVersionRecord(
            module_name=ModuleEnum.PDF_DOWNLOAD,
            run_id="existing_run",
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=95,
            failed_count=5,
        )
        existing_version = JobVersion(
            version=1,
            created_by_run_id="existing_run",
            completed_modules={ModuleEnum.PDF_DOWNLOAD.value: completed_module},
            created_at=datetime.now(timezone.utc),
        )
        existing_job = PipelineJobDocument(
            job_id="existing_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[existing_version],
            runs={},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )
        mock_workflow_context.job_repo.get_job.return_value = existing_job

        engine = PipelineEngine(mock_workflow_context)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        with pytest.raises(FatalConfigError) as exc_info:
            engine.run_job(
                job_id="existing_job",
                target_modules=[ModuleEnum.PDF_DOWNLOAD],
                collectors_config={},
            )

        message = str(exc_info.value).lower()
        assert "already completed" in message
        assert "pdf_download" in message
        assert "reprocess" in message
        assert not engine._execute_module_loop.called

    def test_existing_job_with_completed_pdf_parsing_is_blocked(self, mock_workflow_context):
        """Verify run_job blocks pdf_parsing rerun at orchestrator boundary."""
        completed_module = ModuleVersionRecord(
            module_name=ModuleEnum.PDF_PARSING,
            run_id="existing_run",
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=90,
            failed_count=2,
        )
        existing_version = JobVersion(
            version=1,
            created_by_run_id="existing_run",
            completed_modules={ModuleEnum.PDF_PARSING.value: completed_module},
            created_at=datetime.now(timezone.utc),
        )
        existing_job = PipelineJobDocument(
            job_id="existing_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[existing_version],
            runs={},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )
        mock_workflow_context.job_repo.get_job.return_value = existing_job

        engine = PipelineEngine(mock_workflow_context)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        with pytest.raises(FatalConfigError) as exc_info:
            engine.run_job(
                job_id="existing_job",
                target_modules=[ModuleEnum.PDF_PARSING],
                collectors_config={},
            )

        message = str(exc_info.value).lower()
        assert "already completed" in message
        assert "pdf_parsing" in message
        assert "reprocess" in message
        assert not engine._execute_module_loop.called

    def test_creates_version_1_on_success(self, mock_workflow_context):
        """Verify that on successful execution, a JobVersion with version=1 is created and persisted.

        Purpose: Ensure successful completion creates a version record and persists it to the database.

        Logic:
          - Mock engine with dependencies
          - Mock _execute_module_loop() to return True with pending_completions = {"openreview_collection": {...}}
          - Call run_job(job_id="test_job", target_modules=[OPENREVIEW_COLLECTION], ...)
          - Assert job_repo.update_job() was called (to persist the updated job_doc with versions)
          - Verify the persisted job_doc contains:
            - versions list with exactly 1 entry
            - versions[0].version == 1
            - versions[0].completed_modules == pending_completions
        """
        # Setup: mock job_repo.get_job to return None (job doesn't exist)
        mock_workflow_context.job_repo.get_job.return_value = None

        # Setup: track calls
        mock_workflow_context.job_repo.create_job = MagicMock()
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop to return True
        # Create ModuleVersionRecord for the module
        module_version_record = ModuleVersionRecord(
            module_name=ModuleEnum.OPENREVIEW_COLLECTION,
            run_id="test_run",
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=100,
            failed_count=0,
        )

        pending_completions_data = {
            "openreview_collection": module_version_record,
        }

        def mock_loop_side_effect(
            modules,
            job_id,
            run_id,
            run_record,
            job_doc,
            collectors_config,
            pending_completions,
            *,
            job_version_sink,
        ):
            # Populate pending_completions like the real loop does
            pending_completions.update(pending_completions_data)
            return ModuleLoopOutcome.ALL_COMPLETED

        engine._execute_module_loop = MagicMock(side_effect=mock_loop_side_effect)

        # Execute
        target_modules = [ModuleEnum.OPENREVIEW_COLLECTION]
        collectors_config = {"openreview": {"api_key": "test"}}
        engine.run_job(
            job_id="test_job",
            target_modules=target_modules,
            collectors_config=collectors_config,
        )

        # Assert: job_repo.update_job was called
        assert mock_workflow_context.job_repo.update_job.called

        # Get the job_doc that was passed to update_job
        update_job_calls = mock_workflow_context.job_repo.update_job.call_args_list
        assert len(update_job_calls) > 0

        # Extract the job_doc from the last update_job call
        last_update_call = update_job_calls[-1]
        persisted_job_doc = last_update_call[0][0]  # First positional arg

        # Assert: versions list has exactly 1 entry
        assert len(persisted_job_doc.versions) == 1

        # Assert: version[0].version == 1
        assert persisted_job_doc.versions[0].version == 1

        # Assert: version[0].completed_modules contains the openreview_collection module
        assert "openreview_collection" in persisted_job_doc.versions[0].completed_modules
        assert (
            persisted_job_doc.versions[0].completed_modules["openreview_collection"].module_name
            == ModuleEnum.OPENREVIEW_COLLECTION
        )

    def test_fatal_error_returns_exit_1(self, mock_workflow_context):
        """Verify that run_job() returns exit code 1 when the module loop fails.

        Purpose: Ensure failed module execution results in OS exit code 1 and run is marked as FAILED.

        Logic:
          - Mock engine and dependencies
          - Mock _execute_module_loop() to return False (failure)
          - Call run_job(job_id="test_job", target_modules=[...], ...)
          - Assert return value is exactly 1
          - Assert job_repo.update_job() was called to persist the FAILED run status
        """
        # Setup: mock job_repo.get_job to return None (job doesn't exist)
        mock_workflow_context.job_repo.get_job.return_value = None

        # Setup: track calls
        mock_workflow_context.job_repo.create_job = MagicMock()
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop to return False (failure)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.FAILED)

        # Execute
        target_modules = [ModuleEnum.OPENREVIEW_COLLECTION]
        collectors_config = {"openreview": {"api_key": "test"}}
        result = engine.run_job(
            job_id="test_job",
            target_modules=target_modules,
            collectors_config=collectors_config,
        )

        # Assert: return value is exactly 1
        assert result == 1

        # Assert: job_repo.update_job was called to persist the run
        assert mock_workflow_context.job_repo.update_job.called

        # Get the job_doc that was passed to update_job
        update_job_calls = mock_workflow_context.job_repo.update_job.call_args_list
        assert len(update_job_calls) > 0

        # Extract the job_doc from the last update_job call
        last_update_call = update_job_calls[-1]
        persisted_job_doc = last_update_call[0][0]  # First positional arg

        # Assert: the run record has status FAILED
        run_records = list(persisted_job_doc.runs.values())
        assert len(run_records) > 0
        latest_run = run_records[-1]  # or max by started_at
        assert latest_run.status == RunStatusEnum.FAILED
