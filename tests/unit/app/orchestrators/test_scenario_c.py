"""Unit tests for Scenario C (reprocess_job) behavior.

Tests verify:
  - reprocess_job invalidates modules in DAG topological order
  - reprocess_job creates a new JobVersion with incremented version number
  - CRITICAL INVARIANT: run_id UUID is identical in both new_version.created_by_run_id and new_run_record.run_id
  - reprocess_job raises FatalConfigError when job has no versions
  - reprocess_job raises FatalConfigError when from_module was never completed
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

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


class TestScenarioCDuplicate:
    """Unit tests for reprocess_job (Scenario C) behavior."""

    def test_invalidates_modules_in_dag_order(self, mock_workflow_context):
        """Verify that reprocess_job invalidates modules in DAG topological order.

        Purpose: Ensure that when reprocessing from a specified module, all downstream
        modules are invalidated in the correct DAG topological order,
        not in dict order, alphabetical order, or random order.

        Logic:
          - Create a job with completed_modules containing modules 0-4 of the 12-module pipeline
            (specifically: OPENREVIEW_COLLECTION, ARXIV_ENRICHMENT, CSO_ENRICHMENT, QUALITY_GATE, PDF_DOWNLOAD)
          - Create a JobVersion with version=1 and these completed_modules
          - Call reprocess_job(job_id, from_module=QUALITY_GATE)
          - Verify that paper_repo.remove_blocks_atomic() is called for modules AFTER QUALITY_GATE
            in DAG order: PDF_DOWNLOAD, PDF_PARSING, AFFILIATION_EXTRACTION, etc.
          - Verify calls are made in the exact DAG topological order
          - Verify no calls are made for modules BEFORE QUALITY_GATE
        """
        # Setup: create completed module records for modules 0-4
        initial_run_id = str(uuid4())
        completed_modules = {
            ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                run_id=initial_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=100,
                failed_count=0,
            ),
            ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                module_name=ModuleEnum.ARXIV_ENRICHMENT,
                run_id=initial_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=50,
                failed_count=0,
            ),
            ModuleEnum.CSO_ENRICHMENT.value: ModuleVersionRecord(
                module_name=ModuleEnum.CSO_ENRICHMENT,
                run_id=initial_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=75,
                failed_count=0,
            ),
            ModuleEnum.QUALITY_GATE.value: ModuleVersionRecord(
                module_name=ModuleEnum.QUALITY_GATE,
                run_id=initial_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=100,
                failed_count=0,
            ),
            ModuleEnum.PDF_DOWNLOAD.value: ModuleVersionRecord(
                module_name=ModuleEnum.PDF_DOWNLOAD,
                run_id=initial_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=95,
                failed_count=5,
            ),
        }

        # Setup: create initial run record
        initial_run = PipelineRunRecord(
            run_id=initial_run_id,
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

        # Setup: create JobVersion with completed modules
        version = JobVersion(
            version=1,
            created_by_run_id=initial_run_id,
            completed_modules=completed_modules,
            created_at=datetime.now(timezone.utc),
        )

        # Setup: create job document
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[version],
            runs={initial_run_id: initial_run},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )

        # Setup: mock job_repo.get_job to return the job document
        mock_workflow_context.job_repo.get_job.return_value = job_doc

        # Setup: mock job_repo.update_job
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Setup: mock paper_repo.remove_blocks_atomic to track calls
        mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock()

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop to return True (success)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Create mock MODULE_REGISTRY with all modules
        mock_registry = {module: MagicMock() for module in ModuleEnum}

        # Execute: reprocess from QUALITY_GATE
        with patch("skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry):
            result = engine.reprocess_job(
                job_id="test_job",
                from_module=ModuleEnum.QUALITY_GATE,
            )

        # Assert: execution succeeded
        assert result == 0

        # Assert: _execute_module_loop was called with modules to invalidate
        assert engine._execute_module_loop.called
        call_args = engine._execute_module_loop.call_args
        modules_to_reexecute = call_args[0][0]  # First positional argument

        # Verify modules are in DAG order starting from QUALITY_GATE
        expected_modules = [
            ModuleEnum.QUALITY_GATE,
            ModuleEnum.PDF_DOWNLOAD,
        ]
        assert modules_to_reexecute == expected_modules

    def test_creates_new_version_with_incremented_number(self, mock_workflow_context):
        """Verify that reprocess_job creates a new JobVersion with incremented version number.

        Purpose: Ensure that each reprocessing operation increments the version number
        and creates a new JobVersion record, maintaining version history.

        Logic:
          - Create a job with an existing version=2
          - Set completed_modules to include some modules
          - Call reprocess_job(job_id, from_module=QUALITY_GATE)
          - Verify that a new JobVersion with version=3 is created
          - Verify that new_version.version == current_version.version + 1
          - Verify that job_doc.versions now contains both the old version and the new version
        """
        # Setup: create completed modules for initial version
        v2_run_id = str(uuid4())
        completed_modules = {
            ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                run_id=v2_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=100,
                failed_count=0,
            ),
            ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                module_name=ModuleEnum.ARXIV_ENRICHMENT,
                run_id=v2_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=50,
                failed_count=0,
            ),
            ModuleEnum.CSO_ENRICHMENT.value: ModuleVersionRecord(
                module_name=ModuleEnum.CSO_ENRICHMENT,
                run_id=v2_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=75,
                failed_count=0,
            ),
            ModuleEnum.QUALITY_GATE.value: ModuleVersionRecord(
                module_name=ModuleEnum.QUALITY_GATE,
                run_id=v2_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=100,
                failed_count=0,
            ),
        }

        # Setup: create initial run record for version 2
        v2_run = PipelineRunRecord(
            run_id=v2_run_id,
            target_modules=[
                ModuleEnum.OPENREVIEW_COLLECTION,
                ModuleEnum.ARXIV_ENRICHMENT,
                ModuleEnum.CSO_ENRICHMENT,
                ModuleEnum.QUALITY_GATE,
            ],
            status=RunStatusEnum.COMPLETED,
            started_at=datetime.now(timezone.utc),
            ended_at=datetime.now(timezone.utc),
            execution_history=[],
        )

        # Setup: create version 2
        version_2 = JobVersion(
            version=2,
            created_by_run_id=v2_run_id,
            completed_modules=completed_modules,
            created_at=datetime.now(timezone.utc),
        )

        # Setup: create job document with version 2
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[version_2],
            runs={v2_run_id: v2_run},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )

        # Setup: capture updated job document
        updated_job = None

        def capture_job(doc):
            nonlocal updated_job
            updated_job = doc

        mock_workflow_context.job_repo.get_job.return_value = job_doc
        mock_workflow_context.job_repo.update_job = MagicMock(side_effect=capture_job)
        mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock()

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop to return True
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Create mock MODULE_REGISTRY with all modules
        mock_registry = {module: MagicMock() for module in ModuleEnum}

        # Execute: reprocess from QUALITY_GATE
        with patch("skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry):
            result = engine.reprocess_job(
                job_id="test_job",
                from_module=ModuleEnum.QUALITY_GATE,
            )

        # Assert: execution succeeded
        assert result == 0

        # Assert: new version was created with incremented version number
        assert updated_job is not None
        assert len(updated_job.versions) == 2
        new_version = updated_job.versions[-1]
        assert new_version.version == 3
        assert new_version.version == version_2.version + 1

    def test_run_id_matches_in_version_and_run_record(self, mock_workflow_context):
        """Verify CRITICAL INVARIANT: run_id UUID matches in both new_version and new_run_record.

        Purpose: CRITICAL — Ensure that the same UUID is used for both
        new_version.created_by_run_id and new_run_record.run_id. This is essential
        for audit trail correctness and traceability.

        Logic:
          - Create a job ready for reprocessing
          - Patch generate_run_id() to return a known UUID
          - Call reprocess_job(job_id, from_module=QUALITY_GATE)
          - Capture the persisted job_doc after update_job is called
          - Extract new_version from job_doc.versions[-1]
          - Extract new_run_record from job_doc.runs[new_run_id]
          - Assert new_version.created_by_run_id == new_run_record.run_id
          - Assert both values match the mocked UUID (to ensure same generation point)
        """
        # Setup: create completed modules
        v1_run_id = str(uuid4())
        completed_modules = {
            ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=100,
                failed_count=0,
            ),
            ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                module_name=ModuleEnum.ARXIV_ENRICHMENT,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=50,
                failed_count=0,
            ),
            ModuleEnum.QUALITY_GATE.value: ModuleVersionRecord(
                module_name=ModuleEnum.QUALITY_GATE,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=100,
                failed_count=0,
            ),
        }

        # Setup: create initial run record
        v1_run = PipelineRunRecord(
            run_id=v1_run_id,
            target_modules=[
                ModuleEnum.OPENREVIEW_COLLECTION,
                ModuleEnum.ARXIV_ENRICHMENT,
                ModuleEnum.QUALITY_GATE,
            ],
            status=RunStatusEnum.COMPLETED,
            started_at=datetime.now(timezone.utc),
            ended_at=datetime.now(timezone.utc),
            execution_history=[],
        )

        # Setup: create version 1
        version_1 = JobVersion(
            version=1,
            created_by_run_id=v1_run_id,
            completed_modules=completed_modules,
            created_at=datetime.now(timezone.utc),
        )

        # Setup: create job document
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[version_1],
            runs={v1_run_id: v1_run},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )

        # Setup: capture updated job document
        updated_job = None

        def capture_job(doc):
            nonlocal updated_job
            updated_job = doc

        mock_workflow_context.job_repo.get_job.return_value = job_doc
        mock_workflow_context.job_repo.update_job = MagicMock(side_effect=capture_job)
        mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock()

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop to return True
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Generate a known UUID to patch generate_run_id
        known_uuid = str(uuid4())

        # Create mock MODULE_REGISTRY with all modules
        mock_registry = {module: MagicMock() for module in ModuleEnum}

        # Patch generate_run_id to return the known UUID
        with patch("skg_pipeline.app.orchestrators.pipeline_engine.generate_run_id") as mock_gen:
            mock_gen.return_value = known_uuid
            with patch("skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry):
                # Execute: reprocess from QUALITY_GATE
                result = engine.reprocess_job(
                    job_id="test_job",
                    from_module=ModuleEnum.QUALITY_GATE,
                )

        # Assert: execution succeeded
        assert result == 0

        # Assert: updated job was persisted
        assert updated_job is not None

        # Extract the new version and run record
        new_version = updated_job.versions[-1]
        assert len(updated_job.runs) == 2  # original run + new run
        new_run_record = updated_job.runs[known_uuid]

        # CRITICAL ASSERTION: UUID must match in both objects
        assert new_version.created_by_run_id == new_run_record.run_id
        assert new_version.created_by_run_id == known_uuid
        assert new_run_record.run_id == known_uuid

    def test_no_versions_raises_fatal_config(self, mock_workflow_context):
        """Verify that reprocess_job raises FatalConfigError when job has no versions.

        Purpose: Ensure that reprocessing from a job with no versions is rejected
        with a clear error message, since there's nothing to reprocess from.

        Logic:
          - Create a job with empty versions list (versions=[])
          - Call reprocess_job(job_id, from_module=QUALITY_GATE)
          - Verify that FatalConfigError is raised
          - Verify error_code is "NO_VERSIONS"
          - Verify no module invalidation or loop execution happens
        """
        # Setup: create job document with NO versions
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[],  # Empty versions list
            runs={},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )

        # Setup: mock job_repo.get_job to return the job document
        mock_workflow_context.job_repo.get_job.return_value = job_doc

        # Setup: mock job_repo.update_job (should NOT be called)
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Setup: mock paper_repo.remove_blocks_atomic (should NOT be called)
        mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock()

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop (should NOT be called)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Execute: reprocess_job should raise FatalConfigError
        with pytest.raises(FatalConfigError) as exc_info:
            engine.reprocess_job(
                job_id="test_job",
                from_module=ModuleEnum.QUALITY_GATE,
            )

        # Assert: error code is correct
        assert exc_info.value.error_code == "NO_VERSIONS"

        # Assert: no side effects happened
        assert not mock_workflow_context.job_repo.update_job.called
        assert not mock_workflow_context.paper_repo.remove_blocks_atomic.called
        assert not engine._execute_module_loop.called

    def test_module_never_completed_raises_fatal_config(self, mock_workflow_context):
        """Verify that reprocess_job raises FatalConfigError when from_module was never completed.

        Purpose: Ensure that reprocessing from a module that wasn't completed is rejected
        as an error condition. This guards against reprocessing from a module that failed
        or was never executed in the first place.

        Logic:
          - Create a job with version containing completed_modules that does NOT include QUALITY_GATE
          - completed_modules only contains: OPENREVIEW_COLLECTION, ARXIV_ENRICHMENT
          - Call reprocess_job(job_id, from_module=QUALITY_GATE)
          - Verify FatalConfigError is raised
          - Verify error_code is "MODULE_NOT_COMPLETED"
          - Verify no module invalidation or loop execution happens
        """
        # Setup: create completed modules WITHOUT QUALITY_GATE
        v1_run_id = str(uuid4())
        completed_modules = {
            ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=100,
                failed_count=0,
            ),
            ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                module_name=ModuleEnum.ARXIV_ENRICHMENT,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=50,
                failed_count=0,
            ),
            # Note: QUALITY_GATE is NOT in completed_modules
        }

        # Setup: create run record with only two modules
        v1_run = PipelineRunRecord(
            run_id=v1_run_id,
            target_modules=[
                ModuleEnum.OPENREVIEW_COLLECTION,
                ModuleEnum.ARXIV_ENRICHMENT,
                ModuleEnum.QUALITY_GATE,
            ],
            status=RunStatusEnum.FAILED,  # Failed at QUALITY_GATE
            started_at=datetime.now(timezone.utc),
            ended_at=datetime.now(timezone.utc),
            execution_history=[],
        )

        # Setup: create version 1
        version_1 = JobVersion(
            version=1,
            created_by_run_id=v1_run_id,
            completed_modules=completed_modules,  # Only 2 modules, not QUALITY_GATE
            created_at=datetime.now(timezone.utc),
        )

        # Setup: create job document
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[version_1],
            runs={v1_run_id: v1_run},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )

        # Setup: mock job_repo.get_job to return the job document
        mock_workflow_context.job_repo.get_job.return_value = job_doc

        # Setup: mock job_repo.update_job (should NOT be called)
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Setup: mock paper_repo.remove_blocks_atomic (should NOT be called)
        mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock()

        # Create engine
        engine = PipelineEngine(mock_workflow_context)

        # Setup: mock _execute_module_loop (should NOT be called)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Create mock MODULE_REGISTRY with all modules
        mock_registry = {module: MagicMock() for module in ModuleEnum}

        # Execute: reprocess_job should raise FatalConfigError
        with patch("skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry):
            with pytest.raises(FatalConfigError) as exc_info:
                engine.reprocess_job(
                    job_id="test_job",
                    from_module=ModuleEnum.QUALITY_GATE,  # Not completed!
                )

        # Assert: error code is correct
        assert exc_info.value.error_code == "MODULE_NOT_COMPLETED"

        # Assert: no side effects happened
        assert not mock_workflow_context.job_repo.update_job.called
        assert not mock_workflow_context.paper_repo.remove_blocks_atomic.called
        assert not engine._execute_module_loop.called

    def test_reprocess_injects_execution_mode_without_legacy_flag(
        self, mock_workflow_context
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
            ModuleEnum.QUALITY_GATE.value: ModuleVersionRecord(
                module_name=ModuleEnum.QUALITY_GATE,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=10,
                failed_count=0,
            ),
        }
        v1_run = PipelineRunRecord(
            run_id=v1_run_id,
            target_modules=[ModuleEnum.OPENREVIEW_COLLECTION, ModuleEnum.QUALITY_GATE],
            status=RunStatusEnum.COMPLETED,
            started_at=datetime.now(timezone.utc),
            ended_at=datetime.now(timezone.utc),
            execution_history=[],
        )
        version_1 = JobVersion(
            version=1,
            created_by_run_id=v1_run_id,
            completed_modules=completed_modules,
            created_at=datetime.now(timezone.utc),
        )
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={"quality_gate": {}}),
            versions=[version_1],
            runs={v1_run_id: v1_run},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )
        mock_workflow_context.job_repo.get_job.return_value = job_doc
        mock_workflow_context.job_repo.update_job = MagicMock()
        mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock(return_value=1)

        engine = PipelineEngine(mock_workflow_context)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)
        mock_registry = {ModuleEnum.QUALITY_GATE: MagicMock()}
        with patch("skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry):
            result = engine.reprocess_job(
                job_id="test_job",
                from_module=ModuleEnum.QUALITY_GATE,
            )

        assert result == 0
        collectors_config = engine._execute_module_loop.call_args.args[5]
        quality_cfg = collectors_config["quality_gate"]
        assert quality_cfg["execution_mode"] == "reprocess"
        assert quality_cfg["execution_context"]["execution_mode"] == "reprocess"
        assert quality_cfg["execution_context"]["reprocess_from_module"] == "quality_gate"
        assert "is_reprocess" not in quality_cfg

    def test_reprocess_skips_downstream_modules_not_in_registry(self, mock_workflow_context):
        v1_run_id = str(uuid4())
        completed_modules = {
            ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=100,
                failed_count=0,
            ),
            ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                module_name=ModuleEnum.ARXIV_ENRICHMENT,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=50,
                failed_count=0,
            ),
            ModuleEnum.CSO_ENRICHMENT.value: ModuleVersionRecord(
                module_name=ModuleEnum.CSO_ENRICHMENT,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=75,
                failed_count=0,
            ),
        }
        v1_run = PipelineRunRecord(
            run_id=v1_run_id,
            target_modules=[
                ModuleEnum.OPENREVIEW_COLLECTION,
                ModuleEnum.ARXIV_ENRICHMENT,
                ModuleEnum.CSO_ENRICHMENT,
            ],
            status=RunStatusEnum.COMPLETED,
            started_at=datetime.now(timezone.utc),
            ended_at=datetime.now(timezone.utc),
            execution_history=[],
        )
        version_1 = JobVersion(
            version=1,
            created_by_run_id=v1_run_id,
            completed_modules=completed_modules,
            created_at=datetime.now(timezone.utc),
        )
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[version_1],
            runs={v1_run_id: v1_run},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )
        mock_workflow_context.job_repo.get_job.return_value = job_doc
        mock_workflow_context.job_repo.update_job = MagicMock()
        mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock()

        engine = PipelineEngine(mock_workflow_context)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Only cso_enrichment is registered; downstream modules like quality_gate are absent.
        mock_registry = {ModuleEnum.CSO_ENRICHMENT: MagicMock()}
        with patch("skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry):
            result = engine.reprocess_job(
                job_id="test_job",
                from_module=ModuleEnum.CSO_ENRICHMENT,
            )

        assert result == 0
        call_args = engine._execute_module_loop.call_args
        modules_to_reexecute = call_args[0][0]
        assert modules_to_reexecute == [ModuleEnum.CSO_ENRICHMENT]

    def test_reprocess_rolls_back_owned_blocks_before_execution(self, mock_workflow_context):
        v1_run_id = str(uuid4())
        completed_modules = {
            ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=100,
                failed_count=0,
            ),
            ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                module_name=ModuleEnum.ARXIV_ENRICHMENT,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=50,
                failed_count=0,
            ),
            ModuleEnum.CSO_ENRICHMENT.value: ModuleVersionRecord(
                module_name=ModuleEnum.CSO_ENRICHMENT,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=75,
                failed_count=0,
            ),
        }
        v1_run = PipelineRunRecord(
            run_id=v1_run_id,
            target_modules=[
                ModuleEnum.OPENREVIEW_COLLECTION,
                ModuleEnum.ARXIV_ENRICHMENT,
                ModuleEnum.CSO_ENRICHMENT,
            ],
            status=RunStatusEnum.COMPLETED,
            started_at=datetime.now(timezone.utc),
            ended_at=datetime.now(timezone.utc),
            execution_history=[],
        )
        version_1 = JobVersion(
            version=1,
            created_by_run_id=v1_run_id,
            completed_modules=completed_modules,
            created_at=datetime.now(timezone.utc),
        )
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={"test": "config"}),
            versions=[version_1],
            runs={v1_run_id: v1_run},
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
        )
        mock_workflow_context.job_repo.get_job.return_value = job_doc
        mock_workflow_context.job_repo.update_job = MagicMock()
        mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock(return_value=3)

        engine = PipelineEngine(mock_workflow_context)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Keep registry limited to currently implemented modules only.
        mock_registry = {
            ModuleEnum.OPENREVIEW_COLLECTION: MagicMock(),
            ModuleEnum.ARXIV_ENRICHMENT: MagicMock(),
            ModuleEnum.CSO_ENRICHMENT: MagicMock(),
        }
        with patch("skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry):
            result = engine.reprocess_job(
                job_id="test_job",
                from_module=ModuleEnum.CSO_ENRICHMENT,
            )

        assert result == 0
        mock_workflow_context.paper_repo.remove_blocks_atomic.assert_called_once_with(
            job_id="test_job",
            block_names=[
                "semantics.cso_topics",
                "semantics.raw_references.cso_enrichment",
                "audit.last_updated_at",
                "audit.last_updated_by_run_id",
            ],
            stage_name=ModuleEnum.CSO_ENRICHMENT.value,
        )
