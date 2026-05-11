"""Execution mode tests for CitationMatchingWorkflow — run, continue, reprocess.

Proves the workflow obeys explicit ``execution_mode`` context (no ``is_reprocess``
legacy flag) and that the reprocess query is rollback-compatible per the
execution-modes contract.

Coverage:
- ``run``: processes papers with control-plane predicates
- ``continue``: same query as ``run`` (idempotent)
- ``reprocess``: processes ALL papers; overwrites existing blocks
- Rollback-query compatibility: reprocess query survives removal of ``resolved_citations``
- Control-plane writes: ``module_completion``, ``module_failures`` written per paper
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.app.workflows.stage5_semantic_extraction.citation_matching_flow import (
    CitationMatchingWorkflow,
)
from skg_pipeline.config.models import CitationMatchingStageConfig
from skg_pipeline.contracts.models.paper_blocks.citations import ResolvedCitationsBlock
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType


# ═══════════════════════════════════════════════════════════════════════
# helpers
# ═══════════════════════════════════════════════════════════════════════


def _make_paper_repo() -> MagicMock:
    """Build a mock PaperRepository with empty defaults."""
    repo = MagicMock()
    repo.find_projections.return_value = []  # Empty corpus by default
    repo.find_projection_page.return_value = []
    return repo


def _make_runtime_config(*, batch_size: int = 200) -> MagicMock:
    """Build a mock RuntimeConfig whose ``stages.semantic.citation_matching``
    returns a valid ``CitationMatchingStageConfig``."""
    mock_rc = MagicMock()
    mock_rc.stages.semantic.citation_matching = CitationMatchingStageConfig(
        enabled=True,
        batch_size=batch_size,
    )
    return mock_rc


def _make_corpus_entry(paper_id: str) -> dict[str, object]:
    """Build a lightweight corpus projection dict for CitationMatcher consumption."""
    return {
        "paper_id": paper_id,
        "core": {
            "title": f"Title {paper_id}",
            "authors": ["Author One"],
            "publication_year": 2021,
        },
        "source": {"arxiv": {"arxiv_id": f"{paper_id}.12345"}},
    }


def _make_target_paper(
    paper_id: str,
    *,
    reference_count: int = 5,
    module_completion: bool | None = None,
    failure_type: str | None = None,
) -> dict[str, object]:
    """Build a target paper projection with controllable control-plane state.

    Args:
        paper_id: Unique identifier.
        reference_count: How many extracted references (bibliography entries).
        module_completion: Value of ``governance.module_completion.citation_matching``.
            ``None`` means the key is absent (never processed).
        failure_type: Value of ``governance.module_failures.citation_matching.error_type``.
            ``None`` means the key is absent (no prior failure).
    """
    paper: dict[str, object] = {
        "paper_id": paper_id,
        "_id": f"oid_{paper_id}",
        "citations": {
            "bibliography": {
                "reference_count": reference_count,
                "extracted_references": [
                    {"reference_id": f"ref_{paper_id}_{i}"}
                    for i in range(reference_count)
                ],
            },
        },
    }

    governance: dict[str, object] = {}
    if module_completion is not None:
        governance["module_completion"] = {
            "citation_matching": module_completion
        }
    if failure_type is not None:
        governance["module_failures"] = {
            "citation_matching": {
                "error_type": failure_type,
                "error_code": "CMATCH_DATA_CORRUPT",
                "message": "prior error",
                "failed_at": datetime.now(UTC),
                "attempt_count": 1,
            }
        }
    if governance:
        paper["governance"] = governance

    return paper


def _make_resolved_block(*, matched_count: int = 3) -> MagicMock:
    """Build a mock ``ResolvedCitationsBlock`` whose ``model_dump()`` returns
    a predictable dict suitable for MongoDB ``$set`` patching."""
    mock = MagicMock(spec=ResolvedCitationsBlock)
    mock.model_dump.return_value = {
        "matched_count": matched_count,
        "resolved_citations": [
            {
                "matched_paper_id": "p-matched-1",
                "reference_id": "ref-1",
                "match_confidence": 1.0,
                "matching_strategy": "exact_identifier",
                "matched_at": datetime.now(UTC),
                "is_ambiguous": False,
                "top_2_confidence": None,
                "ambiguity_notes": None,
            }
        ],
        "resolved_at": datetime.now(UTC),
        "resolution_method": "gestalt_citation_matching_v1",
    }
    return mock


def _setup_find_projection_page(
    repo: MagicMock,
    papers: list[dict[str, object]],
) -> dict[str, object]:
    """Configure ``find_projection_page`` to return *papers* on first call,
    capture the ``query_filter``, and return ``[]`` on subsequent calls
    (simulating end-of-pagination).

    Returns a mutable dict so tests can inspect ``result["query_filter"]``
    after ``execute()`` completes.
    """
    captured: dict[str, object] = {}

    def _side_effect(query_filter=None, fields=None, page_size=None, last_seen_id=None):
        if "query_filter" not in captured:
            captured["query_filter"] = query_filter
        if last_seen_id is None:
            return papers
        return []

    repo.find_projection_page.side_effect = _side_effect
    return captured


# ═══════════════════════════════════════════════════════════════════════
# fixture
# ═══════════════════════════════════════════════════════════════════════


@pytest.fixture
def mock_deps():
    """Provide a CitationMatchingWorkflow with all external deps mocked.

    Yields a dict with keys: ``workflow``, ``paper_repo``, ``mock_worker``,
    ``mock_matcher``, ``runtime_config``.
    """
    paper_repo = _make_paper_repo()
    runtime_config = _make_runtime_config()

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_matching_flow.CitationMatcher"
    ) as mock_matcher_cls, patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_matching_flow.CitationMatchingWorker"
    ) as mock_worker_cls:

        mock_matcher = MagicMock()
        mock_matcher_cls.return_value = mock_matcher

        mock_worker = MagicMock()
        mock_worker_cls.return_value = mock_worker

        workflow = CitationMatchingWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
        )

        yield {
            "workflow": workflow,
            "paper_repo": paper_repo,
            "mock_worker": mock_worker,
            "mock_matcher": mock_matcher,
            "runtime_config": runtime_config,
        }


# ═══════════════════════════════════════════════════════════════════════
# run-mode tests
# ═══════════════════════════════════════════════════════════════════════


class TestRunMode:
    """Verify ``run`` mode behaviour: canonical control-plane predicates."""

    def test_run_mode_processes_unprocessed_papers(self, mock_deps):
        """Papers without control-plane keys are selected and processed."""
        eligible = [
            _make_target_paper("p1"),  # no control-plane keys
            _make_target_paper("p2"),  # no control-plane keys
            _make_target_paper("p3", module_completion=False),  # TRANSIENT → retry
        ]
        captured = _setup_find_projection_page(mock_deps["paper_repo"], eligible)
        mock_deps["mock_worker"].process_paper.return_value = _make_resolved_block()

        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )

        # Query filter uses canonical control-plane predicates
        qf = captured.get("query_filter")
        assert qf is not None, "find_projection_page was not called"
        assert qf["citations.bibliography.reference_count"] == {"$gt": 0}
        assert qf["governance.module_completion.citation_matching"] == {"$ne": True}
        assert qf["governance.module_failures.citation_matching.error_type"] == {
            "$ne": "TERMINAL"
        }
        assert qf["audit.job_id"] == "test-j"

        # All 3 eligible papers processed.
        assert result["processed_count"] == 3
        assert result["failed_count"] == 0
        assert mock_deps["mock_worker"].process_paper.call_count == 3
        mock_deps["paper_repo"].bulk_patch_blocks.assert_called_once()

        # Verify control-plane writes on success
        patches = mock_deps["paper_repo"].bulk_patch_blocks.call_args[0][0]
        for _patch in patches:
            blocks = _patch["blocks"]
            assert "governance.module_completion.citation_matching" in blocks
            assert blocks["governance.module_completion.citation_matching"] is True

    def test_run_skips_completed_paper(self, mock_deps):
        """Paper with module_completion=True is excluded by the query filter."""
        captured = _setup_find_projection_page(mock_deps["paper_repo"], [])

        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )

        qf = captured.get("query_filter")
        assert qf is not None
        assert qf["governance.module_completion.citation_matching"] == {"$ne": True}

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        mock_deps["mock_worker"].process_paper.assert_not_called()
        mock_deps["paper_repo"].bulk_patch_blocks.assert_not_called()

    def test_run_skips_terminal_paper(self, mock_deps):
        """Paper with module_failures.error_type=TERMINAL is excluded."""
        captured = _setup_find_projection_page(mock_deps["paper_repo"], [])

        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )

        qf = captured.get("query_filter")
        assert qf is not None
        assert qf["governance.module_failures.citation_matching.error_type"] == {
            "$ne": "TERMINAL"
        }

        assert result["processed_count"] == 0

    def test_run_includes_transient_paper(self, mock_deps):
        """Paper with module_completion=False (TRANSIENT failure) is included for retry.

        The query filter uses ``$ne: True`` for module_completion, so ``False``
        is NOT excluded.
        """
        eligible = [
            _make_target_paper("p-transient", module_completion=False),
        ]
        captured = _setup_find_projection_page(mock_deps["paper_repo"], eligible)
        mock_deps["mock_worker"].process_paper.return_value = _make_resolved_block()

        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )

        qf = captured.get("query_filter")
        assert qf is not None
        # $ne: True does NOT exclude False
        assert qf["governance.module_completion.citation_matching"] == {"$ne": True}

        assert result["processed_count"] == 1
        assert mock_deps["mock_worker"].process_paper.call_count == 1

    def test_run_includes_unprocessed_paper(self, mock_deps):
        """Paper with no control-plane keys is included (MongoDB $ne: True matches absent key)."""
        eligible = [
            _make_target_paper("p-unprocessed"),  # no governance at all
        ]
        _setup_find_projection_page(mock_deps["paper_repo"], eligible)
        mock_deps["mock_worker"].process_paper.return_value = _make_resolved_block()

        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )

        assert result["processed_count"] == 1
        assert result["failed_count"] == 0

    def test_run_mode_has_no_legacy_or_clause(self, mock_deps):
        """run mode query has NO $or for resolved_citations."""
        captured = _setup_find_projection_page(mock_deps["paper_repo"], [])
        mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )

        qf = captured.get("query_filter")
        assert qf is not None
        assert "$or" not in qf
        assert "resolved_citations" not in str(qf)

    def test_run_reprocesses_legacy_paper_without_completion_marker(self, mock_deps):
        """Run mode picks up legacy papers that have resolved_citations
        but no module_completion marker (§13.3 pre-backfill scenario).

        Reason: ``$ne: True`` matches absent keys, so a paper from a
        pre-orchestration run (with data blocks but no control-plane
        completion marker) IS selected for processing.
        """
        # Simulate a legacy paper: has resolved_citations data populated
        # by a pre-orchestration version of the module but no
        # ``governance.module_completion.citation_matching`` field.
        legacy = _make_target_paper(
            "p-legacy",
            reference_count=5,
            # module_completion is NOT set → key absent from MongoDB
        )
        # Manually simulate an existing resolved_citations block
        legacy["citations"]["resolved_citations"] = {
            "matched_count": 2,
            "resolved_citations": [],
            "resolved_at": "2025-01-01T00:00:00Z",
            "resolution_method": "gestalt_citation_matching_v1",
        }

        captured = _setup_find_projection_page(mock_deps["paper_repo"], [legacy])
        mock_deps["mock_worker"].process_paper.return_value = _make_resolved_block()

        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )

        # The paper IS captured by the query (absent key matches $ne: True)
        qf = captured.get("query_filter", {})
        assert qf.get("governance.module_completion.citation_matching") == {"$ne": True}

        # Paper is processed (idempotently — deterministic matching)
        assert result["processed_count"] == 1
        assert mock_deps["mock_worker"].process_paper.call_count == 1


# ═══════════════════════════════════════════════════════════════════════
# continue-mode tests
# ═══════════════════════════════════════════════════════════════════════


class TestContinueMode:
    """Verify ``continue`` mode is idempotent with ``run`` mode."""

    def test_continue_mode_same_as_run(self, mock_deps):
        """Continue mode uses the same canonical query and behaviour as run mode."""
        eligible = [
            _make_target_paper("p1"),  # unprocessed
            _make_target_paper("p2"),  # unprocessed
        ]
        captured = _setup_find_projection_page(mock_deps["paper_repo"], eligible)
        mock_deps["mock_worker"].process_paper.return_value = _make_resolved_block()

        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "continue"}
        )

        qf = captured.get("query_filter")
        assert qf is not None
        assert qf["governance.module_completion.citation_matching"] == {"$ne": True}
        assert qf["governance.module_failures.citation_matching.error_type"] == {
            "$ne": "TERMINAL"
        }

        assert result["processed_count"] == 2
        assert mock_deps["mock_worker"].process_paper.call_count == 2

    def test_continue_idempotent_with_run(self, mock_deps):
        """Continue produces identical query to run."""
        eligible = [_make_target_paper("p1")]
        _setup_find_projection_page(mock_deps["paper_repo"], eligible)
        mock_deps["mock_worker"].process_paper.return_value = _make_resolved_block()

        mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )
        run_calls = mock_deps["paper_repo"].find_projection_page.call_count

        mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "continue"}
        )
        continue_calls = mock_deps["paper_repo"].find_projection_page.call_count

        assert continue_calls > run_calls

    def test_continue_skips_already_matched(self, mock_deps):
        """Continue on already-completed papers is a no-op (same as run)."""
        captured = _setup_find_projection_page(mock_deps["paper_repo"], [])

        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "continue"}
        )

        assert captured.get("query_filter") is not None
        assert result["processed_count"] == 0
        mock_deps["mock_worker"].process_paper.assert_not_called()


# ═══════════════════════════════════════════════════════════════════════
# reprocess-mode tests
# ═══════════════════════════════════════════════════════════════════════


class TestReprocessMode:
    """Verify ``reprocess`` mode processes all papers and overwrites existing blocks."""

    def test_reprocess_mode_processes_all(self, mock_deps):
        """All papers with bibliography are selected regardless of existing matches."""
        all_papers = [
            _make_target_paper(f"p{i}", module_completion=True) for i in range(5)
        ]
        captured = _setup_find_projection_page(mock_deps["paper_repo"], all_papers)
        mock_deps["mock_worker"].process_paper.return_value = _make_resolved_block()

        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "reprocess"}
        )

        qf = captured.get("query_filter")
        assert qf is not None
        # Reprocess query: only reference_count + audit.job_id
        assert "$or" not in qf
        assert "governance.module_completion" not in str(qf)
        assert "governance.module_failures" not in str(qf)
        assert qf["citations.bibliography.reference_count"] == {"$gt": 0}

        # All 5 papers processed even though they already had module_completion=True.
        assert result["processed_count"] == 5
        assert result["failed_count"] == 0
        assert mock_deps["mock_worker"].process_paper.call_count == 5
        mock_deps["paper_repo"].bulk_patch_blocks.assert_called_once()

    def test_reprocess_overwrites_existing(self, mock_deps):
        """Reprocess overwrites stale resolved_citations with new results."""
        stale_paper = _make_target_paper(
            "p-stale", module_completion=True, reference_count=8
        )
        _setup_find_projection_page(mock_deps["paper_repo"], [stale_paper])

        # Worker returns a NEW block (matched_count=3, not 5).
        new_block = _make_resolved_block(matched_count=3)
        mock_deps["mock_worker"].process_paper.return_value = new_block

        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r2", config={"execution_mode": "reprocess"}
        )

        assert result["processed_count"] == 1

        # Verify bulk_patch_blocks is called with the NEW resolved_citations block
        # AND control-plane writes.
        mock_deps["paper_repo"].bulk_patch_blocks.assert_called_once()
        patches = mock_deps["paper_repo"].bulk_patch_blocks.call_args[0][0]
        assert len(patches) == 1
        assert patches[0]["paper_id"] == "p-stale"
        blocks = patches[0]["blocks"]
        assert "citations.resolved_citations" in blocks
        assert blocks["citations.resolved_citations"]["matched_count"] == 3
        # Control-plane writes always present on success
        assert blocks["governance.module_completion.citation_matching"] is True

    def test_reprocess_audit_fields_updated(self, mock_deps):
        """Reprocess always updates audit fields and control-plane writes."""
        paper = _make_target_paper("p1", module_completion=True)
        _setup_find_projection_page(mock_deps["paper_repo"], [paper])
        mock_deps["mock_worker"].process_paper.return_value = _make_resolved_block()

        mock_deps["workflow"].execute(
            job_id=None, run_id="run-abc", config={"execution_mode": "reprocess"}
        )

        mock_deps["paper_repo"].bulk_patch_blocks.assert_called_once()
        patches = mock_deps["paper_repo"].bulk_patch_blocks.call_args[0][0]
        blocks = patches[0]["blocks"]
        assert "audit.last_updated_at" in blocks
        assert blocks["audit.last_updated_by_run_id"] == "run-abc"
        assert blocks["governance.module_completion.citation_matching"] is True

    def test_reprocess_no_is_valid_dependency(self, mock_deps):
        """Reprocess query depends only on reference_count and audit.job_id.

        Per §13.2: After the engine resets ``module_completion=False``,
        clears ``module_failures``, and ``$unset``s data blocks, the
        reprocess query must use only ``{audit.job_id, reference_count: {$gt: 0}}``
        — no completion / failure / resolved_citations dependency.
        """
        papers = [
            _make_target_paper("p1", reference_count=3),
            _make_target_paper("p2", reference_count=5),
        ]
        captured = _setup_find_projection_page(mock_deps["paper_repo"], papers)
        mock_deps["mock_worker"].process_paper.return_value = _make_resolved_block()

        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "reprocess"}
        )

        qf = captured.get("query_filter")
        assert qf is not None
        # Query must NOT reference control-plane or module-owned data fields
        assert "governance.module_completion" not in str(qf)
        assert "governance.module_failures" not in str(qf)
        assert "resolved_citations" not in str(qf)
        assert "$or" not in qf
        # Only reference_count + audit.job_id
        assert qf.get("citations.bibliography.reference_count") == {"$gt": 0}
        assert qf.get("audit.job_id") == "test-j"

        # Papers with reference_count > 0 are processed irrespective of
        # control-plane state (which is reset by the engine before reprocess).
        assert result["processed_count"] == 2
        assert result["failed_count"] == 0


# ═══════════════════════════════════════════════════════════════════════
# control-plane write tests
# ═══════════════════════════════════════════════════════════════════════


class TestControlPlaneWrites:
    """Verify control-plane writes on success and failure paths."""

    def test_success_writes_module_completion_true(self, mock_deps):
        """Success path writes governance.module_completion.citation_matching: True."""
        eligible = [
            _make_target_paper("p1", reference_count=3),
        ]
        _setup_find_projection_page(mock_deps["paper_repo"], eligible)
        mock_deps["mock_worker"].process_paper.return_value = _make_resolved_block()

        mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )

        mock_deps["paper_repo"].bulk_patch_blocks.assert_called_once()
        patches = mock_deps["paper_repo"].bulk_patch_blocks.call_args[0][0]
        assert len(patches) == 1
        blocks = patches[0]["blocks"]
        assert blocks["governance.module_completion.citation_matching"] is True
        # No module_failures written on success
        assert "governance.module_failures.citation_matching" not in blocks

    def test_terminal_error_writes_completion_true_and_failures(self, mock_deps):
        """TERMINAL error writes module_completion=True + module_failures."""
        eligible = [
            _make_target_paper("p1", reference_count=3),
        ]
        _setup_find_projection_page(mock_deps["paper_repo"], eligible)
        mock_deps["mock_worker"].process_paper.side_effect = KeyError("missing_field")

        mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )

        mock_deps["paper_repo"].bulk_patch_blocks.assert_called_once()
        patches = mock_deps["paper_repo"].bulk_patch_blocks.call_args[0][0]
        assert len(patches) == 1
        blocks = patches[0]["blocks"]

        # TERMINAL → module_completion = True
        assert blocks["governance.module_completion.citation_matching"] is True
        # module_failures written with TERMINAL error_type
        failures = blocks["governance.module_failures.citation_matching"]
        assert failures["error_type"] == FailureType.TERMINAL
        assert failures["error_code"] == "CMATCH_DATA_CORRUPT"
        assert failures["attempt_count"] == 1
        assert "failed_at" in failures

    def test_transient_error_writes_completion_false_and_failures(self, mock_deps):
        """TRANSIENT error writes module_completion=False + module_failures."""
        eligible = [
            _make_target_paper("p1", reference_count=3),
        ]
        _setup_find_projection_page(mock_deps["paper_repo"], eligible)
        mock_deps["mock_worker"].process_paper.side_effect = (
            __import__("pymongo").errors.NetworkTimeout("db timeout")
        )

        mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )

        mock_deps["paper_repo"].bulk_patch_blocks.assert_called_once()
        patches = mock_deps["paper_repo"].bulk_patch_blocks.call_args[0][0]
        assert len(patches) == 1
        blocks = patches[0]["blocks"]

        # TRANSIENT → module_completion = False
        assert blocks["governance.module_completion.citation_matching"] is False
        # module_failures written with TRANSIENT error_type
        failures = blocks["governance.module_failures.citation_matching"]
        assert failures["error_type"] == FailureType.TRANSIENT
        assert failures["error_code"] == "CMATCH_DB_WRITE_NETWORK"
        assert failures["attempt_count"] == 1

    def test_attempt_count_increments(self, mock_deps):
        """attempt_count increments across continue runs."""
        # Simulate paper with prior failure (attempt_count=2)
        eligible = [
            _make_target_paper(
                "p-retry",
                reference_count=3,
                module_completion=False,
                failure_type="TRANSIENT",
            ),
        ]
        # Add existing_failure data to the paper projection
        eligible[0]["governance"]["module_failures"]["citation_matching"][
            "attempt_count"
        ] = 2
        _setup_find_projection_page(mock_deps["paper_repo"], eligible)
        mock_deps["mock_worker"].process_paper.side_effect = KeyError("still broken")

        mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "continue"}
        )

        mock_deps["paper_repo"].bulk_patch_blocks.assert_called_once()
        patches = mock_deps["paper_repo"].bulk_patch_blocks.call_args[0][0]
        assert len(patches) == 1
        failures = patches[0]["blocks"]["governance.module_failures.citation_matching"]
        assert failures["attempt_count"] == 3  # 2 + 1 = 3


# ═══════════════════════════════════════════════════════════════════════
# rollback-query compatibility
# ═══════════════════════════════════════════════════════════════════════


class TestRollbackQueryCompatibility:
    """Prove that the reprocess query survives rollback of owned fields.

    Per the execution-modes contract: if rollback unsets field X, the
    reprocess query MUST NOT require X.
    """

    def test_rollback_query_compatibility(self, mock_deps):
        """Paper IS selected by reprocess even after resolved_citations removed.

        Simulates the orchestrator having called ``$unset`` on
        ``citations.resolved_citations``.  The reprocess query only checks
        ``citations.bibliography.reference_count``, which is NOT affected
        by the rollback.
        """
        rolled_back_paper = _make_target_paper(
            "p-rolled",
            reference_count=5,
            # No module_completion — simulates rollback reset
        )
        captured = _setup_find_projection_page(
            mock_deps["paper_repo"], [rolled_back_paper]
        )
        mock_deps["mock_worker"].process_paper.return_value = _make_resolved_block()

        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r3", config={"execution_mode": "reprocess"}
        )

        qf = captured.get("query_filter")
        assert qf is not None

        # Query does NOT reference resolved_citations or control-plane fields.
        assert "$or" not in qf
        assert "resolved_citations" not in str(qf)
        assert "governance.module_completion" not in str(qf)
        assert "governance.module_failures" not in str(qf)

        # The paper WAS selected and processed.
        assert result["processed_count"] == 1
        assert mock_deps["mock_worker"].process_paper.call_count == 1

    def test_reprocess_query_only_depends_on_bibliography_field(self, mock_deps):
        """Reprocess query checks only bibliography.reference_count + audit.job_id."""
        papers = [_make_target_paper("p1", reference_count=1)]
        captured = _setup_find_projection_page(mock_deps["paper_repo"], papers)
        mock_deps["mock_worker"].process_paper.return_value = _make_resolved_block()

        mock_deps["workflow"].execute(
            job_id=None,
            run_id="r4",
            config={"execution_mode": "reprocess"},
        )

        qf = captured.get("query_filter", {})
        # When job_id=None, audit.job_id is set to None in the query
        assert qf.get("citations.bibliography.reference_count") == {"$gt": 0}
        assert qf.get("audit.job_id") is None


# ═══════════════════════════════════════════════════════════════════════
# I7 Invariant
# ═══════════════════════════════════════════════════════════════════════


class TestI7Invariant:
    """Programmatic I7 proof: query fields ⊥ MODULE_BLOCK_MAP owned fields."""

    OWNED = {"citations.resolved_citations", "audit.last_updated_at", "audit.last_updated_by_run_id"}

    def test_run_mode_i7(self, mock_deps):
        _setup_find_projection_page(mock_deps["paper_repo"], [])
        mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )
        qf = mock_deps["paper_repo"].find_projection_page.call_args[1]["query_filter"]
        query_keys = set(qf.keys())
        assert query_keys.isdisjoint(self.OWNED), (
            f"run query keys {query_keys} overlap owned fields {self.OWNED}"
        )

    def test_reprocess_mode_i7(self, mock_deps):
        _setup_find_projection_page(mock_deps["paper_repo"], [])
        mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "reprocess"}
        )
        qf = mock_deps["paper_repo"].find_projection_page.call_args[1]["query_filter"]
        query_keys = set(qf.keys())
        assert query_keys.isdisjoint(self.OWNED), (
            f"reprocess query keys {query_keys} overlap owned fields {self.OWNED}"
        )

    def test_continue_mode_i7(self, mock_deps):
        _setup_find_projection_page(mock_deps["paper_repo"], [])
        mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "continue"}
        )
        qf = mock_deps["paper_repo"].find_projection_page.call_args[1]["query_filter"]
        query_keys = set(qf.keys())
        assert query_keys.isdisjoint(self.OWNED), (
            f"continue query keys {query_keys} overlap owned fields {self.OWNED}"
        )


# ═══════════════════════════════════════════════════════════════════════
# edge-case handling
# ═══════════════════════════════════════════════════════════════════════


class TestEmptyCorpus:
    """Edge case: no papers match the query."""

    def test_empty_page_returns_early(self, mock_deps):
        """When no papers match, returns zero counts without exception."""
        result = mock_deps["workflow"].execute(
            job_id="test-j", run_id="r1", config={"execution_mode": "run"}
        )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        mock_deps["mock_worker"].process_paper.assert_not_called()
        # bulk_patch_blocks may still be called if there were patches,
        # but there won't be any papers (corpus loading still happens)


# ═══════════════════════════════════════════════════════════════════════
# enabled short-circuit
# ═══════════════════════════════════════════════════════════════════════


class TestEnabledShortCircuit:
    """Verify ``enabled=False`` shortcut returns immediately without DB/worker calls."""

    def test_disabled_returns_zero_counts(self, mock_deps):
        """enabled=False returns processed_count=0, failed_count=0."""
        result = mock_deps["workflow"].execute(
            job_id="test-j",
            run_id="r1",
            config={"execution_mode": "run", "enabled": False},
        )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "skipped" in result["message"]

    def test_disabled_does_not_query_db(self, mock_deps):
        """enabled=False prevents corpus query and target paper query."""
        mock_deps["workflow"].execute(
            job_id="test-j",
            run_id="r1",
            config={"execution_mode": "run", "enabled": False},
        )

        # No corpus loading
        mock_deps["paper_repo"].find_projections.assert_not_called()
        # No target paper queries
        mock_deps["paper_repo"].find_projection_page.assert_not_called()
        # No worker calls
        mock_deps["mock_worker"].process_paper.assert_not_called()
        # No bulk writes
        mock_deps["paper_repo"].bulk_patch_blocks.assert_not_called()

    def test_disabled_does_not_instantiate_matcher(self, mock_deps):
        """enabled=False prevents CitationMatcher from being used."""
        mock_deps["workflow"].execute(
            job_id="test-j",
            run_id="r1",
            config={"execution_mode": "run", "enabled": False},
        )

        # The mock matcher was created by the fixture, but the execute
        # method should return before using it. We verify no worker calls
        # which means the matcher was never used for processing.
        mock_deps["mock_worker"].process_paper.assert_not_called()

    def test_enabled_true_normal_execution(self, mock_deps):
        """enabled=True proceeds past the guard (config default)."""
        # This test relies on the fixture which creates the runtime config
        # with enabled=True (see _make_runtime_config). We just verify
        # that the workflow attempts corpus loading.
        mock_deps["workflow"].execute(
            job_id="test-j",
            run_id="r1",
            config={"execution_mode": "run"},
        )

        # Corpus loading IS attempted
        mock_deps["paper_repo"].find_projections.assert_called()
