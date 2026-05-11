"""Execution mode + I7 rollback-query compatibility tests for GraphdbLoaderWorkflow.

Verifies per the design spec (§7.3, §7.4, §11.2):

* ``run`` mode query filter shape — all 4 clauses present
* ``continue`` mode — identical filter to ``run``
* ``reprocess`` mode — only ``audit.job_id`` + ``rdf_converter`` completion
* I7 invariant — reprocess query fields ∩ ``MODULE_BLOCK_MAP[GRAPHDB_LOADER]`` = ∅
* ``enabled`` short-circuit — immediate return for all modes
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.orchestrators.module_registry import MODULE_BLOCK_MAP
from skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow import (
    GraphdbLoaderWorkflow,
)
from skg_pipeline.contracts.models.enums import ModuleEnum

# ==============================================================================
# Helpers
# ==============================================================================


def _make_workflow() -> GraphdbLoaderWorkflow:
    """Create a GraphdbLoaderWorkflow with mocked dependencies.

    Returns:
        A workflow instance suitable for testing static methods or
        calling ``execute()`` with ``enabled=False``.
    """
    return GraphdbLoaderWorkflow(
        runtime_config=MagicMock(),
        paper_repo=MagicMock(),
    )


# ==============================================================================
# 1. Run mode query filter  (§7.3)
# ==============================================================================


class TestRunModeFilter:
    """Verify that ``run`` mode builds the correct MongoDB query filter."""

    def test_run_skips_completed_paper(self) -> None:
        """Paper with ``module_completion.graphdb_loader=True`` is excluded by ``$ne: True``."""
        filt = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.RUN,
        )
        assert filt["governance.module_completion.graphdb_loader"] == {"$ne": True}

    def test_run_excludes_incomplete_rdf(self) -> None:
        """Paper **without** ``module_completion.rdf_converter=True`` is excluded."""
        filt = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.RUN,
        )
        assert filt["governance.module_completion.rdf_converter"] is True

    def test_run_skips_terminal_paper(self) -> None:
        """Paper with ``module_failures.graphdb_loader.error_type=TERMINAL`` is excluded."""
        filt = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.RUN,
        )
        assert filt["governance.module_failures.graphdb_loader.error_type"] == {
            "$ne": "TERMINAL",
        }

    def test_run_includes_unprocessed_paper(self) -> None:
        """Paper with **no** ``graphdb_loader`` fields is included (``$ne: True`` matches absent key).

        In MongoDB, ``{field: {$ne: value}}`` matches documents where the
        field does **not** exist **or** its value is not equal to *value*.
        A paper that was never touched by ``graphdb_loader`` will have neither
        ``module_completion`` nor ``module_failures`` for this module, so the
        ``$ne: True`` predicate correctly includes it.
        """
        filt = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.RUN,
        )
        assert filt["governance.module_completion.graphdb_loader"] == {"$ne": True}

    def test_run_query_filter_shape(self) -> None:
        """Full ``run`` mode filter contains all 4 required clauses.

        Expected shape::

            {
                "audit.job_id": job_id,
                "governance.module_completion.rdf_converter": True,
                "governance.module_completion.graphdb_loader": {"$ne": True},
                "governance.module_failures.graphdb_loader.error_type": {"$ne": "TERMINAL"},
            }
        """
        filt = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test-job",
            execution_mode=ExecutionMode.RUN,
        )
        assert filt["audit.job_id"] == "test-job"
        assert filt["governance.module_completion.rdf_converter"] is True
        assert filt["governance.module_completion.graphdb_loader"] == {"$ne": True}
        assert filt["governance.module_failures.graphdb_loader.error_type"] == {
            "$ne": "TERMINAL",
        }
        assert len(filt) == 4  # exactly four clauses


# ==============================================================================
# 2. Continue mode  (§7.3)
# ==============================================================================


class TestContinueModeFilter:
    """Verify that ``continue`` mode produces the **same** filter as ``run``."""

    def test_continue_mode_idempotent(self) -> None:
        """``continue`` has an identical eligibility filter to ``run``."""
        filt_run = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.RUN,
        )
        filt_cont = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.CONTINUE,
        )
        assert filt_run == filt_cont

    def test_continue_filter_shape(self) -> None:
        """``continue`` filter also contains all 4 clauses."""
        filt = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.CONTINUE,
        )
        assert "audit.job_id" in filt
        assert filt["governance.module_completion.graphdb_loader"] == {"$ne": True}
        assert filt["governance.module_failures.graphdb_loader.error_type"] == {
            "$ne": "TERMINAL",
        }


# ==============================================================================
# 3. Reprocess mode query filter  (§7.3)
# ==============================================================================


class TestReprocessModeFilter:
    """Verify that ``reprocess`` mode builds a minimal filter (I7)."""

    def test_reprocess_query_filter_shape(self) -> None:
        """``reprocess`` filter has only ``audit.job_id`` + ``rdf_converter`` completion — no graphdb_loader references.

        The engine already resets control-plane fields for scoped papers,
        so the filter must **not** reference any field owned by this module.
        """
        filt = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test-job",
            execution_mode=ExecutionMode.REPROCESS,
        )
        assert filt["audit.job_id"] == "test-job"
        assert filt["governance.module_completion.rdf_converter"] is True
        assert "governance.module_completion.graphdb_loader" not in filt
        assert "governance.module_failures.graphdb_loader" not in filt
        assert len(filt) == 2  # exactly two clauses

    def test_reprocess_i7_compatible(self) -> None:
        """**I7 invariant**: reprocess query fields ∩ ``MODULE_BLOCK_MAP[GRAPHDB_LOADER]`` = ∅.

        Proof from design spec §7.4::

            MODULE_BLOCK_MAP[GRAPHDB_LOADER] = []                    (1)
            reprocess query = {"audit.job_id": job_id,
                               "governance.module_completion.rdf_converter": True}   (2)

            Query fields referenced: {"audit.job_id",
                                      "governance.module_completion.rdf_converter"}
            MODULE_BLOCK_MAP fields:    {}

            query_fields ∩ rollback_targets = {}                     (3)
            ∴ I7 satisfied ✓
        """
        filt = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test-job",
            execution_mode=ExecutionMode.REPROCESS,
        )
        query_fields = set(filt.keys())
        block_fields = set(MODULE_BLOCK_MAP[ModuleEnum.GRAPHDB_LOADER])

        assert query_fields.isdisjoint(block_fields), (
            f"I7 violation: reprocess query references {query_fields & block_fields} "
            f"which are owned fields in MODULE_BLOCK_MAP[GRAPHDB_LOADER]"
        )

    def test_reprocess_without_job_id(self) -> None:
        """``reprocess`` with ``job_id=None`` produces a filter with only the ``rdf_converter`` predicate."""
        filt = GraphdbLoaderWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.REPROCESS,
        )
        assert "audit.job_id" not in filt
        assert filt["governance.module_completion.rdf_converter"] is True
        assert len(filt) == 1


# ==============================================================================
# 4. Unknown mode  (§7.3)
# ==============================================================================


class TestUnknownMode:
    """Verify that an unrecognised execution mode raises an error."""

    def test_unknown_mode_raises_value_error(self) -> None:
        """Unrecognised execution mode raises ``ValueError``."""
        with pytest.raises(ValueError, match="Unknown execution mode"):
            GraphdbLoaderWorkflow._build_query_filter(
                job_id="test",
                execution_mode="INVALID",  # type: ignore[arg-type]
            )


# ==============================================================================
# 5. Enabled short-circuit  (§6.1 Phase A3)
# ==============================================================================


class TestDisabledShortCircuit:
    """Verify that ``enabled=False`` causes an immediate return for all modes."""

    @pytest.mark.parametrize(
        "mode",
        ["run", "continue", "reprocess"],
    )
    def test_disabled_short_circuit_all_modes(self, mode: str) -> None:
        """``enabled=False`` in ``{mode}`` returns immediately with zero counters and no DB calls."""
        mock_repo = MagicMock()
        wf = GraphdbLoaderWorkflow(
            runtime_config=MagicMock(),
            paper_repo=mock_repo,
        )

        result = wf.execute(
            job_id="test",
            run_id="run1",
            config={"enabled": False, "execution_mode": mode},
        )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "disabled by config" in result["message"].lower()
        mock_repo.count_documents.assert_not_called()
        mock_repo.find_projections.assert_not_called()
        mock_repo.bulk_patch_blocks.assert_not_called()
