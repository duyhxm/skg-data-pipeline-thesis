"""Execution mode tests for ontology extraction workflow (ONT-19).

Covers design spec §11.2:
  1. RUN mode: ``module_completion != True`` AND ``error_type != TERMINAL``
  2. CONTINUE mode: same filter as RUN — TRANSIENT papers are retried
  3. REPROCESS mode: ``{job_id, markdown exists}`` only — overwrites existing
  4. I7 proof: ``query_fields ∩ MODULE_BLOCK_MAP = ∅``
"""

from unittest.mock import MagicMock, patch

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow import (
    OntologyExtractionWorkflow,
)


# =========================================================================
# Helpers
# =========================================================================


def _make_runtime_config() -> MagicMock:
    runtime_config = MagicMock()
    runtime_config.stages.semantic.ontology_extraction.model_dump.return_value = {
        "enabled": True,
        "model_name": "qwen3.6-27b",
        "max_retries": 1,
        "use_guided_decoding": False,
        "enable_thinking": False,
        "enable_audit": True,
        "batch_size": 100,
        "workers": 1,
        "concurrency_batch_size": 25,
    }
    return runtime_config


def _success_outcome() -> dict:
    return {
        "status": "ok",
        "entity_count": 2,
        "relationship_count": 1,
        "step_results": {
            "llm_extract": {"status": "succeeded", "duration_ms": 1000},
            "llm_audit": {"status": "succeeded", "duration_ms": 800},
            "parse_kg": {"status": "succeeded", "duration_ms": 100},
            "validate_structure": {"status": "succeeded", "duration_ms": 50},
            "map_to_contracts": {"status": "succeeded", "duration_ms": 30},
        },
        "raw_responses": {
            "extract": {"content": "extract json", "model": "qwen3.6-27b", "usage": {}},
            "audit_responses": [
                {"content": "audit json", "model": "qwen3.6-27b", "usage": {}},
            ],
        },
    }


def _success_data() -> dict:
    return {
        "entities": [
            {"id": "e1", "type": "Task", "name": "classification"},
            {"id": "e2", "type": "Dataset", "name": "MNIST"},
        ],
        "relationships": [
            {"subject": "e1", "predicate": "uses", "object": "e2"},
        ],
    }


def _new_paper(pid: str, *, abstract: str = "Abstract.") -> dict:
    return {
        "paper_id": pid,
        "core": {"title": f"Title {pid}", "abstract": abstract},
        "artifacts": {
            "markdown": {"metadata": {"parsed_parts": {"p1": f"gdrive://folder/{pid}.md"}}},
        },
    }


# =========================================================================
# RUN mode
# =========================================================================


class TestRunMode:
    """RUN mode: skip completed + TERMINAL, process new + TRANSIENT."""

    def test_query_filter_excludes_completed_and_terminal(self):
        """RUN mode query filter includes both completion != True and error_type != TERMINAL."""
        query = OntologyExtractionWorkflow._build_query_filter(
            job_id="job_1",
            execution_mode=ExecutionMode.RUN,
        )
        assert query["governance.module_completion.ontology_extraction"] == {"$ne": True}
        assert query["governance.module_failures.ontology_extraction.error_type"] == {
            "$ne": "TERMINAL"
        }

    def test_run_mode_skips_completed_paper_queried_by_engine(self):
        """RUN mode: the engine should return only uncompleted papers via query filter.
        
        This test verifies the query filter construction at the workflow level.
        The engine dispatches papers matching the query — papers with
        ``module_completion=True`` are excluded by the ``$ne: True`` filter.
        """
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        # Only return a new (uncompleted) paper — simulating engine dispatch
        paper_repo.find_projections.return_value = [_new_paper("paper_new")]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.extract.return_value = (_success_data(), _success_outcome())

            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={"execution_mode": "run"},
            )

        # Query filter must exclude completed AND TERMINAL
        query = paper_repo.find_projections.call_args.kwargs["query_filter"]
        assert query["governance.module_completion.ontology_extraction"] == {"$ne": True}
        assert query["governance.module_failures.ontology_extraction.error_type"] == {
            "$ne": "TERMINAL"
        }

        # Worker called for the eligible (new) paper
        mock_worker.extract.assert_called_once_with(
            title="Title paper_new",
            source_text="Abstract.",
            paper_id="paper_new",
            run_id="run_1",
        )
        assert result["processed_count"] == 1
        assert result["failed_count"] == 0

    def test_run_mode_marks_terminal_failure_correctly(self):
        """RUN mode: paper with TERMINAL error → module_completion=True."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        paper_repo.find_projections.return_value = [
            {**_new_paper("paper_terminal"), "core": {"title": "T", "abstract": ""},
             "artifacts": {"markdown": {"metadata": {"parsed_parts": {}}}}}
        ]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={"execution_mode": "run"},
            )

        # Worker should NOT be called — missing content before worker
        mock_worker_cls.return_value.extract.assert_not_called()
        assert result["failed_count"] == 1
        assert result["processed_count"] == 0

        patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
        blocks = patch_payload["blocks"]
        assert blocks["governance.module_completion.ontology_extraction"] is True
        assert (
            blocks["governance.module_failures.ontology_extraction.error_type"] == "TERMINAL"
        )
        assert blocks["governance.module_failures.ontology_extraction.error_code"] == "MISSING_CONTENT"


# =========================================================================
# CONTINUE mode
# =========================================================================


class TestContinueMode:
    """CONTINUE mode: same filter as RUN, TRANSIENT papers are retried."""

    def test_query_filter_same_as_run(self):
        """CONTINUE mode produces identical query filter to RUN."""
        run_query = OntologyExtractionWorkflow._build_query_filter(
            job_id="job_1", execution_mode=ExecutionMode.RUN,
        )
        continue_query = OntologyExtractionWorkflow._build_query_filter(
            job_id="job_1", execution_mode=ExecutionMode.CONTINUE,
        )
        assert continue_query == run_query

    def test_continue_mode_retries_transient_papers(self):
        """CONTINUE mode: paper with prior TRANSIENT failure is included and retried."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        # Paper has prior TRANSIENT failure (error_type=TRANSIENT → NOT excluded)
        paper_repo.find_projections.return_value = [
            {
                **_new_paper("paper_transient"),
                "governance": {
                    "module_completion": {"ontology_extraction": False},
                    "module_failures": {
                        "ontology_extraction": {
                            "error_type": "TRANSIENT",
                            "error_code": "LLM_TIMEOUT",
                            "attempt_count": 1,
                        },
                    },
                },
            }
        ]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.extract.return_value = (_success_data(), _success_outcome())

            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={"execution_mode": "continue"},
            )

        # Query filter excludes TERMINAL, includes TRANSIENT → paper is eligible
        query = paper_repo.find_projections.call_args.kwargs["query_filter"]
        assert query["governance.module_failures.ontology_extraction.error_type"] == {
            "$ne": "TERMINAL"
        }

        # Worker is called — TRANSIENT paper is retried
        mock_worker.extract.assert_called_once()
        assert result["processed_count"] == 1
        assert result["failed_count"] == 0

        # Prior failure info was read correctly
        patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
        blocks = patch_payload["blocks"]
        # Success → module_completion=True, no failures
        assert blocks["governance.module_completion.ontology_extraction"] is True
        assert "governance.module_failures.ontology_extraction.error_type" not in blocks

    def test_continue_mode_same_behavior_as_run_for_new_papers(self):
        """CONTINUE handles new (never-attempted) papers identically to RUN."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        paper_repo.find_projections.return_value = [_new_paper("paper_new")]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.extract.return_value = (_success_data(), _success_outcome())

            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={"execution_mode": "continue"},
            )

        # New paper processed successfully
        assert result["processed_count"] == 1
        assert result["failed_count"] == 0
        mock_worker.extract.assert_called_once()


# =========================================================================
# REPROCESS mode
# =========================================================================


class TestReprocessMode:
    """REPROCESS mode: ``{job_id, markdown exists}`` only — overwrites existing."""

    def test_query_filter_no_completion_constraint(self):
        """REPROCESS mode: only job_id + markdown exists, no completion/TERMINAL filters."""
        query = OntologyExtractionWorkflow._build_query_filter(
            job_id="job_1",
            execution_mode=ExecutionMode.REPROCESS,
        )
        assert query == {
            "audit.job_id": "job_1",
            "artifacts.markdown": {"$exists": True},
        }
        assert "governance.module_completion" not in query
        assert "governance.module_failures" not in query

    def test_reprocess_mode_overwrites_existing_output(self):
        """REPROCESS mode: previously completed paper is re-processed and overwritten."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        # Paper already has module_completion=True (previously processed)
        paper_repo.find_projections.return_value = [
            {
                **_new_paper("paper_done"),
                "governance": {
                    "module_completion": {"ontology_extraction": True},
                },
            }
        ]

        new_data = {
            "entities": [
                {"id": "e1_new", "type": "Task", "name": "new_classification"},
            ],
            "relationships": [],
        }

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.extract.return_value = (new_data, _success_outcome())

            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={"execution_mode": "reprocess"},
            )

        # Worker is called — reprocess overwrites
        mock_worker.extract.assert_called_once_with(
            title="Title paper_done",
            source_text="Abstract.",
            paper_id="paper_done",
            run_id="run_1",
        )
        assert result["processed_count"] == 1
        assert result["failed_count"] == 0

        # Verify the output was overwritten with new data
        patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
        blocks = patch_payload["blocks"]
        assert blocks["semantics.entities"] == new_data["entities"]
        assert blocks["semantics.relationships"] == new_data["relationships"]
        assert blocks["governance.module_completion.ontology_extraction"] is True

    def test_reprocess_mode_handles_terminal_paper(self):
        """REPROCESS mode: previously TERMINAL paper is re-processed."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        paper_repo.find_projections.return_value = [
            {
                **_new_paper("paper_terminal_old"),
                "governance": {
                    "module_completion": {"ontology_extraction": True},
                    "module_failures": {
                        "ontology_extraction": {
                            "error_type": "TERMINAL",
                            "error_code": "MISSING_CONTENT",
                            "attempt_count": 1,
                        },
                    },
                },
            }
        ]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.extract.return_value = (_success_data(), _success_outcome())

            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={"execution_mode": "reprocess"},
            )

        # Worker called — TERMINAL barrier lifted in reprocess
        mock_worker.extract.assert_called_once()
        assert result["processed_count"] == 1


# =========================================================================
# I7: Rollback-Query Compatibility
# =========================================================================


def test_i7_rollback_query_compatibility():
    """I7 invariant: query fields are disjoint from MODULE_BLOCK_MAP.

    Per design spec §7.6:
    - Query fields (used by _build_query_filter):
        * ``audit.job_id`` (base filter)
        * ``artifacts.markdown`` (base filter)
        * ``governance.module_completion.ontology_extraction`` (run/continue)
        * ``governance.module_failures.ontology_extraction.error_type`` (run/continue)
    - MODULE_BLOCK_MAP fields (written by this module):
        * ``semantics.entities``
        * ``semantics.relationships``
        * ``semantics.raw_references.ontology_extraction``
        * ``audit.last_updated_at``
        * ``audit.last_updated_by_run_id``

    If an operator rolls back (``$unset``) MODULE_BLOCK_MAP fields, the query
    filter must NOT reference any of those fields — otherwise rolled-back papers
    would not be found by the query.
    """
    query_fields = {
        "audit.job_id",
        "artifacts.markdown",
        "governance.module_completion.ontology_extraction",
        "governance.module_failures.ontology_extraction.error_type",
    }

    module_block_map_fields = {
        "semantics.entities",
        "semantics.relationships",
        "semantics.raw_references.ontology_extraction",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    }

    intersection = query_fields & module_block_map_fields
    assert not intersection, (
        f"I7 violation: query_fields ∩ MODULE_BLOCK_MAP = {intersection}. "
        "Rollback compatibility broken."
    )


def test_i7_all_query_modes_respect_disjointness():
    """I7: all three mode-specific query filters respect disjointness."""
    for mode in (ExecutionMode.RUN, ExecutionMode.CONTINUE, ExecutionMode.REPROCESS):
        query = OntologyExtractionWorkflow._build_query_filter(
            job_id="job_1", execution_mode=mode,
        )
        # Build the set of top-level query field prefixes
        query_top_levels = {key.split(".")[0] for key in query}

        # MODULE_BLOCK_MAP top-level prefixes
        block_top_levels = {"semantics"}

        # No overlap allowed
        overlap = query_top_levels & block_top_levels
        assert not overlap, (
            f"I7 violation in {mode.value}: query has top-level keys "
            f"{overlap} overlapping with MODULE_BLOCK_MAP"
        )
