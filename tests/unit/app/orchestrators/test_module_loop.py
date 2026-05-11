"""Unit tests for PipelineEngine._execute_module_loop behavior.

Tests verify:
  - Checkpointing happens before and after each module execution
  - Fatal errors stop remaining modules from executing
  - Failed modules mark the run record status as FAILED
  - Empty corpus guard correctly handles Stage 1 vs non-Stage-1 modules
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from skg_pipeline.app.orchestrators.error_taxonomy import FatalPipelineError
from skg_pipeline.app.orchestrators.module_dag import MODULE_STAGE_MAP
from skg_pipeline.app.orchestrators.pipeline_engine import ModuleLoopOutcome, PipelineEngine
from skg_pipeline.contracts.models.enums import ModuleEnum, RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import (
    PipelineJobDocument,
    PipelineRunRecord,
    RunConfig,
)


class TestModuleLoop:
    """Unit tests for _execute_module_loop behavior."""

    def test_checkpoints_before_and_after_each_module(self, mock_workflow_context):
        """Verify that job_repo.update_job() is called before and after each module.

        Purpose: Ensure checkpointing happens at the right times to preserve state
        if the pipeline is interrupted.

        Logic:
          - Create a list of 2 modules: [OPENREVIEW_COLLECTION, ARXIV_ENRICHMENT]
          - Mock _dispatch_module() to return success for all modules
          - Call _execute_module_loop(modules=[...], ...)
          - Assert job_repo.update_job() was called at least 4 times
          - Verify the checkpoints happen in the correct order
        """
        engine = PipelineEngine(mock_workflow_context)

        # Setup: create concrete job document and run record for snapshot assertions
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={}),
            versions=[],
            runs={},
        )
        run_record = PipelineRunRecord(
            run_id=str(uuid4()),
            target_modules=[],
            status=RunStatusEnum.RUNNING,
            started_at=datetime.now(timezone.utc),
            ended_at=None,
            execution_history=[],
        )

        # Setup: 2 modules
        modules = [ModuleEnum.OPENREVIEW_COLLECTION, ModuleEnum.ARXIV_ENRICHMENT]

        # Setup: mock _dispatch_module to return success
        engine._dispatch_module = MagicMock(
            return_value={
                "processed_count": 10,
                "failed_count": 0,
                "message": "ok",
            }
        )

        # Setup: mock job_repo.update_job and capture checkpoint progression markers
        checkpoint_markers: list[tuple[int, str | None, str | None]] = []

        def _capture_checkpoint(doc):
            history = run_record.execution_history
            if not history:
                checkpoint_markers.append((0, None, None))
                return doc
            last = history[-1]
            checkpoint_markers.append(
                (
                    len(history),
                    last.status.value,
                    last.message,
                )
            )
            return doc

        mock_workflow_context.job_repo.update_job = MagicMock(
            side_effect=_capture_checkpoint
        )

        # Execute
        pending_completions = {}
        result = engine._execute_module_loop(
            modules=modules,
            job_id="test_job",
            run_id="test_run",
            run_record=run_record,
            job_doc=job_doc,
            collectors_config={},
            pending_completions=pending_completions,
            job_version_sink=None,
        )

        # Assert: result is ALL_COMPLETED (success)
        assert result == ModuleLoopOutcome.ALL_COMPLETED

        # Assert: before/after checkpoints preserve meaningful progression markers.
        # First call is PENDING→RUNNING transition (0 history entries), followed by
        # before/after checkpoints for each of the 2 modules.
        assert checkpoint_markers[:5] == [
            (0, None, None),  # PENDING→RUNNING transition
            (1, RunStatusEnum.RUNNING.value, None),
            (1, RunStatusEnum.COMPLETED.value, "ok"),
            (2, RunStatusEnum.RUNNING.value, None),
            (2, RunStatusEnum.COMPLETED.value, "ok"),
        ]

        # Assert: both modules added to pending_completions
        assert len(pending_completions) == 2
        assert ModuleEnum.OPENREVIEW_COLLECTION.value in pending_completions
        assert ModuleEnum.ARXIV_ENRICHMENT.value in pending_completions
        assert [m.message for m in run_record.execution_history] == ["ok", "ok"]

    def test_fatal_error_stops_remaining_modules(self, mock_workflow_context):
        """Verify that FatalPipelineError stops the loop and doesn't execute remaining modules.

        Purpose: Ensure that when a module fails with FatalPipelineError, the loop
        breaks immediately and doesn't try to execute downstream modules.

        Logic:
          - Create a list of 3 modules: [OPENREVIEW_COLLECTION, ARXIV_ENRICHMENT, CSO_ENRICHMENT]
          - Mock _dispatch_module() to:
            - Succeed for first module
            - Raise FatalPipelineError for second module
            - (Third should never be called)
          - Call _execute_module_loop(modules=[...], ...)
          - Assert result is False (failure)
          - Assert _dispatch_module was called exactly 2 times
          - Assert only first module completed in pending_completions
        """
        engine = PipelineEngine(mock_workflow_context)

        # Setup: create mock job document and run record
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={}),
            versions=[],
            runs={},
        )
        run_record = MagicMock(spec=PipelineRunRecord)
        run_record.execution_history = []

        # Setup: 3 modules
        modules = [
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
            ModuleEnum.CSO_ENRICHMENT,
        ]

        # Setup: mock _dispatch_module with side_effect to raise error on second call
        engine._dispatch_module = MagicMock(
            side_effect=[
                {"processed_count": 5, "failed_count": 0, "message": "ok"},  # First succeeds
                FatalPipelineError(error_code="FATAL", message="Fatal error"),  # Second fails
                # Third never called
            ]
        )

        # Setup: mock job_repo.update_job
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Execute
        pending_completions = {}
        result = engine._execute_module_loop(
            modules=modules,
            job_id="test_job",
            run_id="test_run",
            run_record=run_record,
            job_doc=job_doc,
            collectors_config={},
            pending_completions=pending_completions,
            job_version_sink=None,
        )

        # Assert: result is FAILED
        assert result == ModuleLoopOutcome.FAILED

        # Assert: _dispatch_module was called exactly 2 times (not 3)
        assert engine._dispatch_module.call_count == 2

        assert len(pending_completions) == 0
        assert ModuleEnum.OPENREVIEW_COLLECTION.value in job_doc.versions[0].completed_modules
        assert ModuleEnum.ARXIV_ENRICHMENT.value not in job_doc.versions[0].completed_modules
        assert ModuleEnum.CSO_ENRICHMENT.value not in job_doc.versions[0].completed_modules

    def test_failed_module_sets_run_status_failed(self, mock_workflow_context):
        """Verify that when a module fails with FatalPipelineError, run_record status is FAILED.

        Purpose: Ensure that when a module fails, the run record's status is
        properly updated to FAILED and persisted.

        Logic:
          - Create a run_record mock with status field
          - Create a list of 1 module
          - Mock _dispatch_module() to raise FatalPipelineError
          - Call _execute_module_loop(modules=[...], run_record=mock_run_record, ...)
          - Assert run_record.status was changed to RunStatusEnum.FAILED
          - Assert job_repo.update_job() was called to persist this change
          - Verify the module_exec in execution_history has FAILED status
        """
        engine = PipelineEngine(mock_workflow_context)

        # Setup: create mock job document and run record
        job_doc = MagicMock(spec=PipelineJobDocument)
        job_doc.versions = []  # PESSM-02 §4.1: _inject_stage_promotion_targets reads versions
        run_record = MagicMock(spec=PipelineRunRecord)
        run_record.execution_history = []
        run_record.status = RunStatusEnum.RUNNING  # Start with RUNNING

        # Setup: 1 module
        modules = [ModuleEnum.OPENREVIEW_COLLECTION]

        # Setup: mock _dispatch_module to raise FatalPipelineError
        engine._dispatch_module = MagicMock(
            side_effect=FatalPipelineError(error_code="FATAL", message="Fatal error")
        )

        # Setup: mock job_repo.update_job
        mock_workflow_context.job_repo.update_job = MagicMock()

        # Execute
        pending_completions = {}
        result = engine._execute_module_loop(
            modules=modules,
            job_id="test_job",
            run_id="test_run",
            run_record=run_record,
            job_doc=job_doc,
            collectors_config={},
            pending_completions=pending_completions,
            job_version_sink=None,
        )

        assert result == ModuleLoopOutcome.FAILED

        # Assert: run_record.status was changed to FAILED
        assert run_record.status == RunStatusEnum.FAILED

        # Assert: job_repo.update_job() was called (to persist the failure)
        assert mock_workflow_context.job_repo.update_job.call_count >= 2  # At least before + after

        # Assert: execution_history contains module exec with FAILED status
        assert len(run_record.execution_history) == 1
        module_exec = run_record.execution_history[0]
        assert module_exec.status == RunStatusEnum.FAILED
        assert "[FATAL]" in module_exec.message

    def test_execute_module_loop_completes_without_promote_state_injection(self, mock_workflow_context):
        """T-08: promote_state_to is no longer injected into config by _execute_module_loop."""
        engine = PipelineEngine(mock_workflow_context)
        job_doc = MagicMock(spec=PipelineJobDocument)
        job_doc.versions = []  # PESSM-02 §4.1: _inject_stage_promotion_targets reads versions
        run_record = MagicMock(spec=PipelineRunRecord)
        run_record.execution_history = []
        modules = [
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
            ModuleEnum.CSO_ENRICHMENT,
        ]
        collectors_config = {
            "arxiv_enrichment": {"batch_size": 10},
        }
        engine._dispatch_module = MagicMock(
            return_value={"processed_count": 1, "failed_count": 0, "message": "ok"}
        )
        mock_workflow_context.job_repo.update_job = MagicMock()

        pending_completions = {}
        result = engine._execute_module_loop(
            modules=modules,
            job_id="job_1",
            run_id="run_1",
            run_record=run_record,
            job_doc=job_doc,
            collectors_config=collectors_config,
            pending_completions=pending_completions,
            job_version_sink=None,
        )

        assert result == ModuleLoopOutcome.ALL_COMPLETED
        # T-08: promote_state_to is NO LONGER injected into config.
        assert "promote_state_to" not in collectors_config.get("openreview_collection", {})
        assert "promote_state_to" not in collectors_config.get("arxiv_enrichment", {})
        assert "promote_state_to" not in collectors_config.get("cso_enrichment", {})

    def test_injection_does_not_mutate_existing_config(self, mock_workflow_context):
        """T-08: _inject_stage_promotion_targets no longer mutates config."""
        engine = PipelineEngine(mock_workflow_context)
        modules = [ModuleEnum.ARXIV_ENRICHMENT, ModuleEnum.CSO_ENRICHMENT]
        collectors_config = {
            "cso_enrichment": {"custom_key": "custom_value", "workers": 4}
        }

        engine._inject_stage_promotion_targets(
            modules=modules,
            collectors_config=collectors_config,
            completed_modules={},
        )

        # Existing config must be preserved unchanged
        assert collectors_config["cso_enrichment"]["workers"] == 4
        # Existing keys remain as-is (method no longer overrides them)
        assert collectors_config["cso_enrichment"]["custom_key"] == "custom_value"


class TestEmptyCorpusGuard:
    """Tests for the empty corpus guard in _execute_module_loop.

    Covers:
      - Stage 1 modules (paper-creating) always dispatch regardless of paper count
      - Non-Stage-1 modules skip when 0 papers match
      - Non-Stage-1 modules dispatch normally when papers exist
      - Exception in count_documents bypasses guard
    """

    def _make_job_doc(self) -> PipelineJobDocument:
        return PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={}),
            versions=[],
            runs={},
        )

    def _make_run_record(self) -> PipelineRunRecord:
        return PipelineRunRecord(
            run_id=str(uuid4()),
            target_modules=[],
            status=RunStatusEnum.RUNNING,
            started_at=datetime.now(timezone.utc),
            ended_at=None,
            execution_history=[],
        )

    @pytest.mark.parametrize(
        ("module", "count_value", "expect_dispatch", "expect_skipped"),
        [
            # Stage 1 module (paper-creating) — always dispatches regardless of count
            pytest.param(
                ModuleEnum.OPENREVIEW_COLLECTION,
                0,
                True,   # should dispatch
                False,  # NOT skipped
                id="stage1_zero_papers_dispatches",
            ),
            # Non-Stage-1 module with 0 papers — skipped
            pytest.param(
                ModuleEnum.ARXIV_ENRICHMENT,  # Stage 2
                0,
                False,  # should NOT dispatch
                True,   # should be skipped
                id="non_stage1_zero_papers_skipped",
            ),
            # Non-Stage-1 module with papers — normal dispatch
            pytest.param(
                ModuleEnum.ARXIV_ENRICHMENT,
                5,
                True,   # should dispatch
                False,  # NOT skipped
                id="non_stage1_with_papers_dispatches",
            ),
        ],
    )
    def test_empty_corpus_guard_behavior(
        self,
        mock_workflow_context,
        module: ModuleEnum,
        count_value: int,
        expect_dispatch: bool,
        expect_skipped: bool,
    ):
        """Verify empty corpus guard correctly handles Stage 1 vs non-Stage-1 modules."""
        # Sanity: verify our understanding of which stage this module belongs to
        stage = MODULE_STAGE_MAP.get(module, "")
        if module == ModuleEnum.OPENREVIEW_COLLECTION:
            assert stage == "Stage1", "OPENREVIEW_COLLECTION must be Stage1 for test validity"
        else:
            assert stage != "Stage1", f"{module.value} should not be Stage1 for test validity"

        engine = PipelineEngine(mock_workflow_context)
        job_doc = self._make_job_doc()
        run_record = self._make_run_record()

        # Configure mocks
        mock_workflow_context.paper_repo.count_documents.return_value = count_value
        dispatch_mock = MagicMock(
            return_value={"processed_count": 1, "failed_count": 0, "message": "ok"},
        )
        engine._dispatch_module = dispatch_mock
        mock_workflow_context.job_repo.update_job = MagicMock()

        pending_completions: dict = {}
        result = engine._execute_module_loop(
            modules=[module],
            job_id="test_job",
            run_id="test_run",
            run_record=run_record,
            job_doc=job_doc,
            collectors_config={},
            pending_completions=pending_completions,
            job_version_sink=None,
        )

        assert result == ModuleLoopOutcome.ALL_COMPLETED

        if expect_dispatch:
            assert dispatch_mock.call_count == 1, (
                f"Expected {module.value} to dispatch, but it was not dispatched"
            )
        else:
            assert dispatch_mock.call_count == 0, (
                f"Expected {module.value} NOT to dispatch, but it was dispatched"
            )

        record = pending_completions.get(module.value)
        assert record is not None, f"No ModuleVersionRecord found for {module.value}"

        if expect_skipped:
            assert record.status == RunStatusEnum.SKIPPED, (
                f"Expected SKIPPED status for {module.value}, got {record.status}"
            )
            assert record.processed_count == 0
            assert record.failed_count == 0
        else:
            assert record.status == RunStatusEnum.COMPLETED, (
                f"Expected COMPLETED status for {module.value}, got {record.status}"
            )

    def test_empty_corpus_guard_bypass_on_count_exception(self, mock_workflow_context):
        """Exception in count_documents → bypass guard, dispatch normally."""
        engine = PipelineEngine(mock_workflow_context)
        job_doc = self._make_job_doc()
        run_record = self._make_run_record()

        # Make count_documents raise an exception
        mock_workflow_context.paper_repo.count_documents.side_effect = RuntimeError(
            "DB connection lost",
        )
        dispatch_mock = MagicMock(
            return_value={"processed_count": 1, "failed_count": 0, "message": "ok"},
        )
        engine._dispatch_module = dispatch_mock
        mock_workflow_context.job_repo.update_job = MagicMock()

        pending_completions: dict = {}
        result = engine._execute_module_loop(
            modules=[ModuleEnum.ARXIV_ENRICHMENT],  # Non-Stage-1 module
            job_id="test_job",
            run_id="test_run",
            run_record=run_record,
            job_doc=job_doc,
            collectors_config={},
            pending_completions=pending_completions,
            job_version_sink=None,
        )

        # Exception should bypass guard → dispatch normally
        assert result == ModuleLoopOutcome.ALL_COMPLETED
        assert dispatch_mock.call_count == 1, (
            "Expected dispatch even though count_documents raised"
        )
        record = pending_completions.get("arxiv_enrichment")
        assert record is not None
        assert record.status == RunStatusEnum.COMPLETED

