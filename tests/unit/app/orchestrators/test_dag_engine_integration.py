"""Integration-style tests for DAG resolver integration with PipelineEngine.

Tests verify:
- run_job uses DAG topological order when USE_DAG_RESOLVER=True
- run_job falls back to original order when USE_DAG_RESOLVER=False
- reprocess_job resets control-plane fields (module_completion, module_failures, state)
- continue_job cumulative merge of processed_count via _flush_pending_completions_into_version_anchor
- PipelineEngine startup validates DAG acyclicity
- Modules not in DAG edges are skipped gracefully
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from skg_pipeline.app.orchestrators.error_taxonomy import FatalConfigError
from skg_pipeline.app.orchestrators.module_dag import DAGValidationError
from skg_pipeline.app.orchestrators.pipeline_engine import (
    ModuleLoopOutcome,
    PipelineEngine,
)
from skg_pipeline.contracts.models.enums import ModuleEnum, PaperStateEnum, RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import (
    JobVersion,
    ModuleVersionRecord,
    PipelineJobDocument,
    PipelineRunRecord,
    RunConfig,
)


class TestRunJobDagOrder:
    """Tests for DAG-resolved execution order in run_job."""

    def test_run_job_uses_dag_resolved_order(self, mock_workflow_context):
        """Verify run_job uses get_execution_order() when USE_DAG_RESOLVER=True."""
        # Arrange
        mock_workflow_context.job_repo.get_job.return_value = None
        mock_workflow_context.job_repo.create_job = MagicMock()
        mock_workflow_context.job_repo.update_job = MagicMock()

        engine = PipelineEngine(mock_workflow_context)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Act: target_modules in reverse order, DAG should reorder them
        result = engine.run_job(
            job_id="test_job",
            target_modules=[ModuleEnum.PDF_PARSING, ModuleEnum.OPENREVIEW_COLLECTION],
            collectors_config={},
        )

        # Assert: _execute_module_loop called with DAG-resolved order
        assert result == 0
        call_args = engine._execute_module_loop.call_args
        executed_modules = call_args[0][0]  # first positional arg = modules list
        # The DAG order should have OPENREVIEW first, then PDF_PARSING
        assert executed_modules.index(ModuleEnum.OPENREVIEW_COLLECTION) < executed_modules.index(
            ModuleEnum.PDF_PARSING
        )

    @patch("skg_pipeline.app.orchestrators.pipeline_engine.USE_DAG_RESOLVER", False)
    def test_run_job_falls_back_to_legacy_order_when_flag_off(self, mock_workflow_context):
        """Verify run_job uses original target_modules order when USE_DAG_RESOLVER=False."""
        # Arrange
        mock_workflow_context.job_repo.get_job.return_value = None
        mock_workflow_context.job_repo.create_job = MagicMock()
        mock_workflow_context.job_repo.update_job = MagicMock()

        engine = PipelineEngine(mock_workflow_context)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Act: PDF_PARSING first then OPENREVIEW — legacy mode preserves this order
        result = engine.run_job(
            job_id="test_job",
            target_modules=[ModuleEnum.PDF_PARSING, ModuleEnum.OPENREVIEW_COLLECTION],
            collectors_config={},
        )

        # Assert
        assert result == 0
        call_args = engine._execute_module_loop.call_args
        executed_modules = call_args[0][0]
        # Legacy mode: original order preserved (PDF_PARSING first)
        assert executed_modules == [ModuleEnum.PDF_PARSING, ModuleEnum.OPENREVIEW_COLLECTION]

    def test_module_not_in_dag_is_skipped_gracefully(self, mock_workflow_context):
        """Verify modules not in DAG edges are logged and skipped without crash.

        Uses an empty DAG to simulate that no modules are known.
        """
        # Arrange
        mock_workflow_context.job_repo.get_job.return_value = None
        mock_workflow_context.job_repo.create_job = MagicMock()
        mock_workflow_context.job_repo.update_job = MagicMock()

        # An empty DAG still passes validation (0 nodes = acyclic)
        with patch(
            "skg_pipeline.app.orchestrators.pipeline_engine.DAG_EDGES", []
        ):
            engine = PipelineEngine(mock_workflow_context)
            engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

            # Act: AFFILIATION_EXTRACTION is not in the empty DAG
            result = engine.run_job(
                job_id="test_job",
                target_modules=[ModuleEnum.AFFILIATION_EXTRACTION],
                collectors_config={},
            )

        # Assert
        assert result == 0
        assert engine._execute_module_loop.called
        call_args = engine._execute_module_loop.call_args
        executed_modules = call_args[0][0]
        # The module should be absent from execution (filtered out as missing from DAG)
        # Actually get_execution_order returns unknown modules as-is, then
        # run_job filters them out via missing_from_dag logic.
        # Since AFFILIATION_EXTRACTION is the only target but not in DAG_EDGES,
        # it gets filtered out -> empty execution list -> ALL_COMPLETED immediately.
        assert executed_modules == []


class TestReprocessControlPlane:
    """Tests for control-plane reset during reprocess."""

    def test_reprocess_resets_governance_state_and_module_completion(
        self, mock_workflow_context
    ):
        """Verify reprocess resets module_completion, clears module_failures, downgrades state."""
        # Arrange: create job with completed modules
        v1_run_id = str(uuid4())
        completed_modules = {
            ModuleEnum.QUALITY_GATE.value: ModuleVersionRecord(
                module_name=ModuleEnum.QUALITY_GATE,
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
                processed_count=10,
                failed_count=0,
            ),
        }
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={}),
            versions=[
                JobVersion(
                    version=1,
                    created_by_run_id=v1_run_id,
                    created_at=datetime.now(timezone.utc),
                    completed_modules=completed_modules,
                )
            ],
            runs={
                v1_run_id: PipelineRunRecord(
                    run_id=v1_run_id,
                    target_modules=list(completed_modules.keys()),
                    status=RunStatusEnum.COMPLETED,
                    started_at=datetime.now(timezone.utc),
                    ended_at=datetime.now(timezone.utc),
                )
            },
        )
        mock_workflow_context.job_repo.get_job.return_value = job_doc
        mock_workflow_context.job_repo.update_job = MagicMock()
        mock_workflow_context.paper_repo.remove_blocks = MagicMock()
        mock_workflow_context.paper_repo.set_job_blocks = MagicMock()

        engine = PipelineEngine(mock_workflow_context)
        engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

        # Use a registry that only includes the modules we need
        mock_registry = {
            ModuleEnum.QUALITY_GATE: MagicMock(),
            ModuleEnum.PDF_DOWNLOAD: MagicMock(),
        }

        # Act: reprocess from QUALITY_GATE
        with patch(
            "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry
        ):
            result = engine.reprocess_job(
                job_id="test_job",
                from_module=ModuleEnum.QUALITY_GATE,
            )

        # Assert
        assert result == 0

        # Verify set_job_blocks was called for control-plane reset
        set_job_calls = mock_workflow_context.paper_repo.set_job_blocks.call_args_list
        assert len(set_job_calls) >= 1

        # Find calls that reset module_completion for one of the invalidated modules
        control_plane_calls = [
            call
            for call in set_job_calls
            if any(
                key.startswith("governance.module_completion")
                for key in call.kwargs.get("payload", {})
            )
        ]
        assert len(control_plane_calls) >= 1

        # Verify module_completion flag was set to False for PDF_DOWNLOAD
        pdf_download_payloads = [
            call.kwargs["payload"]
            for call in set_job_calls
            if "governance.module_completion.pdf_download" in call.kwargs.get("payload", {})
        ]
        assert len(pdf_download_payloads) >= 1
        assert pdf_download_payloads[0]["governance.module_completion.pdf_download"] is False

        # Verify module_failures was UNSET (not set to null) for PDF_DOWNLOAD
        remove_block_calls = mock_workflow_context.paper_repo.remove_blocks.call_args_list
        pdf_failure_calls = [
            call
            for call in remove_block_calls
            if any("module_failures.pdf_download" in bn for bn in call.kwargs.get("block_names", []))
        ]
        assert len(pdf_failure_calls) >= 1
        # Confirm it uses $unset (remove_blocks), not $set null
        pdf_failure_block_names = pdf_failure_calls[0].kwargs["block_names"]
        assert "governance.module_failures.pdf_download" in pdf_failure_block_names

        # Verify governance.state was downgraded to ENRICHED (prior stage of QUALITY_GATE)
        state_payloads = [
            call.kwargs["payload"]
            for call in set_job_calls
            if "governance.state" in call.kwargs.get("payload", {})
        ]
        assert len(state_payloads) >= 1
        assert state_payloads[0]["governance.state"] == PaperStateEnum.ENRICHED.value

    def test_control_plane_reset_also_runs_in_legacy_mode(self, mock_workflow_context):
        """Verify control-plane reset runs even when USE_DAG_RESOLVER=False.

        The reset is a PESSM-00 invariant, not a DAG-specific feature.
        """
        # Arrange: create job with completed modules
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
            ModuleEnum.QUALITY_GATE.value: ModuleVersionRecord(
                module_name=ModuleEnum.QUALITY_GATE,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=100,
                failed_count=0,
            ),
        }
        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={}),
            versions=[
                JobVersion(
                    version=1,
                    created_by_run_id=v1_run_id,
                    created_at=datetime.now(timezone.utc),
                    completed_modules=completed_modules,
                )
            ],
            runs={
                v1_run_id: PipelineRunRecord(
                    run_id=v1_run_id,
                    target_modules=list(completed_modules.keys()),
                    status=RunStatusEnum.COMPLETED,
                    started_at=datetime.now(timezone.utc),
                    ended_at=datetime.now(timezone.utc),
                )
            },
        )
        mock_workflow_context.job_repo.get_job.return_value = job_doc
        mock_workflow_context.job_repo.update_job = MagicMock()
        mock_workflow_context.paper_repo.remove_blocks = MagicMock()
        mock_workflow_context.paper_repo.set_job_blocks = MagicMock()

        mock_registry = {
            ModuleEnum.OPENREVIEW_COLLECTION: MagicMock(),
            ModuleEnum.QUALITY_GATE: MagicMock(),
        }

        with patch(
            "skg_pipeline.app.orchestrators.pipeline_engine.USE_DAG_RESOLVER", False
        ):
            engine = PipelineEngine(mock_workflow_context)
            engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

            with patch(
                "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry
            ):
                result = engine.reprocess_job(
                    job_id="test_job",
                    from_module=ModuleEnum.QUALITY_GATE,
                )

        # Assert
        assert result == 0

        # Verify set_job_blocks was called even in legacy mode
        set_job_calls = mock_workflow_context.paper_repo.set_job_blocks.call_args_list
        control_plane_calls = [
            call
            for call in set_job_calls
            if any(
                key.startswith("governance.module_completion")
                for key in call.kwargs.get("payload", {})
            )
        ]
        assert len(control_plane_calls) >= 1, (
            "Control-plane reset must also run in legacy mode (USE_DAG_RESOLVER=False)"
        )


class TestCumulativeMerge:
    """Tests for cumulative merge in _flush_pending_completions_into_version_anchor."""

    def test_continue_job_cumulative_merge_processed_count(self, mock_workflow_context):
        """Verify _flush_pending_completions_into_version_anchor sums counts for overlapping keys.

        When a module runs across 2 runs, processed_count and failed_count should
        be summed, not overwritten (PESSM-03 §8.5 cumulative merge).
        """
        # Arrange: create a job with an existing completed module (run 1)
        v1_run_id = str(uuid4())
        existing_completed = {
            ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                run_id=v1_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=100,
                failed_count=2,
            ),
        }

        job_doc = PipelineJobDocument(
            job_id="test_job",
            config=RunConfig(collectors_config={}),
            versions=[
                JobVersion(
                    version=1,
                    created_by_run_id=v1_run_id,
                    created_at=datetime.now(timezone.utc),
                    completed_modules=existing_completed,
                )
            ],
            runs={
                v1_run_id: PipelineRunRecord(
                    run_id=v1_run_id,
                    target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
                    status=RunStatusEnum.COMPLETED,
                    started_at=datetime.now(timezone.utc),
                    ended_at=datetime.now(timezone.utc),
                )
            },
        )

        # Create pending_completions with overlapping key (same module, run 2)
        v2_run_id = str(uuid4())
        pending = {
            ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                run_id=v2_run_id,
                status=RunStatusEnum.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                processed_count=50,
                failed_count=1,
            ),
        }

        engine = PipelineEngine(mock_workflow_context)

        # Act: call the flush method directly with overlapping key
        engine._flush_pending_completions_into_version_anchor(
            job_doc=job_doc,
            run_id=v2_run_id,
            pending_completions=pending,
            job_version_sink=None,
        )

        # Assert: counts are summed, not overwritten
        target = job_doc.versions[-1].completed_modules
        merged = target[ModuleEnum.OPENREVIEW_COLLECTION.value]
        assert merged.processed_count == 150  # 100 + 50
        assert merged.failed_count == 3  # 2 + 1
        # Latest run wins for metadata fields
        assert merged.run_id == v2_run_id


class TestStartupValidation:
    """Tests for DAG validation at engine startup."""

    @patch(
        "skg_pipeline.app.orchestrators.pipeline_engine.validate_dag_acyclic",
        side_effect=DAGValidationError("Cycle detected"),
    )
    def test_startup_dag_validation_raises_on_cycle(self, mock_validate, mock_workflow_context):
        """Verify PipelineEngine raises FatalConfigError when DAG has a cycle."""
        with pytest.raises(FatalConfigError) as exc_info:
            PipelineEngine(mock_workflow_context)

        assert exc_info.value.error_code == "DAG_CYCLE_DETECTED"
