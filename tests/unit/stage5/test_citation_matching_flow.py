"""Unit tests for CitationMatchingWorkflow — query filters, config merge, modes, and error classification."""

from __future__ import annotations

import pymongo
import pytest

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.stage5_semantic_extraction.citation_matching_flow import (
    CitationMatchingWorkflow,
)
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType


# ═══════════════════════════════════════════════════════════════════════
# _build_query_filter — Canonical Control-Plane Predicates
# ═══════════════════════════════════════════════════════════════════════


class TestBuildQueryFilter:
    """Test _build_query_filter produces correct mode-aware MongoDB queries.

    T-04: Replaced legacy ``$or`` / ``resolved_citations`` pattern with
    canonical control-plane predicates:
    - ``governance.module_completion.citation_matching.$ne: True``
    - ``governance.module_failures.citation_matching.error_type.$ne: TERMINAL``
    - ``citations.bibliography.reference_count.$gt: 0``
    - ``audit.job_id`` always present.
    """

    # ── run / continue mode ───────────────────────────────────────────

    def test_run_mode_contains_canonical_predicates(self):
        """run mode includes module_completion + module_failures control-plane filters."""
        query = CitationMatchingWorkflow._build_query_filter(
            job_id="j1", execution_mode=ExecutionMode.RUN
        )

        assert query["citations.bibliography.reference_count"] == {"$gt": 0}
        assert query["governance.module_completion.citation_matching"] == {"$ne": True}
        assert query["governance.module_failures.citation_matching.error_type"] == {
            "$ne": "TERMINAL"
        }
        assert query["audit.job_id"] == "j1"

    def test_run_mode_has_no_legacy_or_clause(self):
        """run mode must NOT use legacy $or with resolved_citations."""
        query = CitationMatchingWorkflow._build_query_filter(
            job_id="j1", execution_mode=ExecutionMode.RUN
        )

        assert "$or" not in query
        assert "resolved_citations" not in str(query)

    def test_run_mode_always_includes_job_id(self):
        """run mode always includes audit.job_id (even when None)."""
        query = CitationMatchingWorkflow._build_query_filter(
            job_id=None, execution_mode=ExecutionMode.RUN
        )

        assert query["audit.job_id"] is None
        assert query["citations.bibliography.reference_count"] == {"$gt": 0}

    def test_continue_mode_same_as_run(self):
        """continue and run produce identical canonical queries."""
        run_query = CitationMatchingWorkflow._build_query_filter(
            job_id="j1", execution_mode=ExecutionMode.RUN
        )
        continue_query = CitationMatchingWorkflow._build_query_filter(
            job_id="j1", execution_mode=ExecutionMode.CONTINUE
        )

        assert run_query == continue_query

    # ── reprocess mode ────────────────────────────────────────────────

    def test_reprocess_mode_has_no_control_plane_predicates(self):
        """reprocess only uses reference_count + audit.job_id (engine reset control-plane)."""
        query = CitationMatchingWorkflow._build_query_filter(
            job_id="j1", execution_mode=ExecutionMode.REPROCESS
        )

        assert query["citations.bibliography.reference_count"] == {"$gt": 0}
        assert query["audit.job_id"] == "j1"
        assert "governance.module_completion" not in str(query)
        assert "governance.module_failures" not in str(query)
        assert "$or" not in query

    def test_reprocess_mode_without_job_id(self):
        """reprocess without job_id only has reference_count (audit.job_id still present, None)."""
        query = CitationMatchingWorkflow._build_query_filter(
            job_id=None, execution_mode=ExecutionMode.REPROCESS
        )

        assert query["citations.bibliography.reference_count"] == {"$gt": 0}
        assert query["audit.job_id"] is None
        assert "$or" not in query

    # ── edge cases ────────────────────────────────────────────────────

    def test_reprocess_differs_from_run(self):
        """reprocess query differs from run (run has control-plane predicates)."""
        run_query = CitationMatchingWorkflow._build_query_filter(
            job_id="j1", execution_mode=ExecutionMode.RUN
        )
        reprocess_query = CitationMatchingWorkflow._build_query_filter(
            job_id="j1", execution_mode=ExecutionMode.REPROCESS
        )

        assert run_query != reprocess_query
        # run has control-plane predicates; reprocess does not
        assert "governance.module_completion" in str(run_query)
        assert "governance.module_completion" not in str(reprocess_query)

    def test_invalid_mode_raises_value_error(self):
        """Unknown execution_mode raises ValueError."""
        with pytest.raises(ValueError, match="Unknown execution mode"):
            CitationMatchingWorkflow._build_query_filter(
                job_id="j1", execution_mode="invalid_mode"  # type: ignore[arg-type]
            )


# ═══════════════════════════════════════════════════════════════════════
# _merge_config_defaults
# ═══════════════════════════════════════════════════════════════════════


class TestMergeConfigDefaults:
    """Test _merge_config_defaults deep-merge behaviour."""

    def test_override_top_level_key(self):
        defaults = {"a": 1, "b": 2}
        overrides = {"b": 99}

        result = CitationMatchingWorkflow._merge_config_defaults(defaults, overrides)

        assert result == {"a": 1, "b": 99}

    def test_nested_merge_preserves_sibling_keys(self):
        defaults = {"inner": {"x": 1, "y": 2}, "outer": 10}
        overrides = {"inner": {"y": 20}}

        result = CitationMatchingWorkflow._merge_config_defaults(defaults, overrides)

        assert result == {"inner": {"x": 1, "y": 20}, "outer": 10}

    def test_override_nested_with_non_mapping(self):
        defaults = {"inner": {"x": 1, "y": 2}}
        overrides = {"inner": "replaced"}

        result = CitationMatchingWorkflow._merge_config_defaults(defaults, overrides)

        assert result == {"inner": "replaced"}

    def test_overrides_empty_still_returns_copy(self):
        defaults = {"a": 1}
        overrides: dict = {}

        result = CitationMatchingWorkflow._merge_config_defaults(defaults, overrides)

        assert result == {"a": 1}
        assert result is not defaults


# ═══════════════════════════════════════════════════════════════════════
# _materialize_stage_defaults
# ═══════════════════════════════════════════════════════════════════════


class TestMaterializeStageDefaults:
    """Test _materialize_stage_defaults converts Pydantic models to dicts."""

    def test_converts_base_model(self):
        from pydantic import BaseModel

        class TestConfig(BaseModel):
            enabled: bool = True
            batch_size: int = 100

        result = CitationMatchingWorkflow._materialize_stage_defaults(TestConfig())

        assert result == {"enabled": True, "batch_size": 100}

    def test_accepts_plain_dict(self):
        result = CitationMatchingWorkflow._materialize_stage_defaults({"enabled": False})

        assert result == {"enabled": False}

    def test_accepts_none_like(self):
        result = CitationMatchingWorkflow._materialize_stage_defaults(None)

        assert result == {}


# ═══════════════════════════════════════════════════════════════════════
# Rollback-query compatibility (I7 invariant)
# ═══════════════════════════════════════════════════════════════════════


class TestRollbackQueryCompatibility:
    """Prove reprocess query is rollback-compatible per the design spec.

    If the orchestrator rolls back ``citations.resolved_citations``,
    the ``reprocess`` query must still select the paper.
    """

    def test_reprocess_query_does_not_reference_module_owned_fields(self):
        """Reprocess query uses only reference_count and audit.job_id — not module-owned fields."""
        query = CitationMatchingWorkflow._build_query_filter(
            job_id=None, execution_mode=ExecutionMode.REPROCESS
        )

        # The only keys are reference_count and audit.job_id
        assert "citations.resolved_citations" not in str(query)
        assert "governance.module_completion" not in str(query)
        assert "governance.module_failures" not in str(query)

    def test_reprocess_query_survives_rollback_of_resolved_citations(self):
        """After rollback $unsets resolved_citations, query still matches papers."""
        query = CitationMatchingWorkflow._build_query_filter(
            job_id=None, execution_mode=ExecutionMode.REPROCESS
        )

        # Query depends on reference_count only — which is NOT rolled back
        assert "citations.bibliography.reference_count" in query
        assert "resolved_citations" not in str(query)

    def test_run_query_is_disjoint_from_module_block_map(self):
        """I7: run-mode query fields must be disjoint from MODULE_BLOCK_MAP owned fields.

        CITATION_MATCHING owns: citations.resolved_citations, audit.last_updated_at,
        audit.last_updated_by_run_id. The run query uses module_completion, module_failures,
        reference_count, and audit.job_id — none of which are owned.
        """
        query = CitationMatchingWorkflow._build_query_filter(
            job_id="j1", execution_mode=ExecutionMode.RUN
        )

        owned_fields = [
            "citations.resolved_citations",
            "audit.last_updated_at",
            "audit.last_updated_by_run_id",
        ]
        query_str = str(query)

        for field in owned_fields:
            assert field not in query_str, (
                f"run query must not depend on owned field '{field}' (I7)"
            )


# ═══════════════════════════════════════════════════════════════════════
# _classify_error — Error Classification Unit Tests
# ═══════════════════════════════════════════════════════════════════════


class TestClassifyError:
    """Verify _classify_error maps exceptions to correct (error_type, error_code, attempt_count)."""

    def test_classify_keyerror(self):
        result = CitationMatchingWorkflow._classify_error(
            KeyError("missing_key"), paper_id="p1"
        )
        assert result == (FailureType.TERMINAL, "CMATCH_DATA_CORRUPT", 1)

    def test_classify_typeerror(self):
        result = CitationMatchingWorkflow._classify_error(
            TypeError("not subscriptable"), paper_id="p1"
        )
        assert result == (FailureType.TERMINAL, "CMATCH_DATA_CORRUPT", 1)

    def test_classify_attributeerror(self):
        result = CitationMatchingWorkflow._classify_error(
            AttributeError("no attribute"), paper_id="p1"
        )
        assert result == (FailureType.TERMINAL, "CMATCH_DATA_CORRUPT", 1)

    def test_classify_memory_error(self):
        result = CitationMatchingWorkflow._classify_error(
            MemoryError("OOM"), paper_id="p1"
        )
        assert result == (FailureType.TERMINAL, "MEMORY_EXHAUSTION", 1)

    def test_classify_network_timeout(self):
        result = CitationMatchingWorkflow._classify_error(
            pymongo.errors.NetworkTimeout("timeout"), paper_id="p1"
        )
        assert result == (FailureType.TRANSIENT, "CMATCH_DB_WRITE_NETWORK", 1)

    def test_classify_connection_failure(self):
        result = CitationMatchingWorkflow._classify_error(
            pymongo.errors.ConnectionFailure("connection refused"), paper_id="p1"
        )
        assert result == (FailureType.TRANSIENT, "CMATCH_DB_WRITE_CONNECTION", 1)

    def test_classify_auto_reconnect(self):
        """AutoReconnect inherits from ConnectionFailure → CMATCH_DB_WRITE_CONNECTION."""
        result = CitationMatchingWorkflow._classify_error(
            pymongo.errors.AutoReconnect("auto reconnect"), paper_id="p1"
        )
        assert result == (FailureType.TRANSIENT, "CMATCH_DB_WRITE_CONNECTION", 1)

    def test_classify_not_primary(self):
        result = CitationMatchingWorkflow._classify_error(
            pymongo.errors.NotPrimaryError("not primary"), paper_id="p1"
        )
        assert result == (FailureType.TRANSIENT, "CMATCH_DB_WRITE_NOT_PRIMARY", 1)

    def test_classify_document_too_large(self):
        result = CitationMatchingWorkflow._classify_error(
            pymongo.errors.DocumentTooLarge("doc too large"), paper_id="p1"
        )
        assert result == (FailureType.TERMINAL, "CMATCH_DOC_TOO_LARGE", 1)

    def test_classify_bulk_write_error_doc_too_large(self):
        """BulkWriteError with code 10334 (DocumentTooLarge) → TERMINAL CMATCH_DOC_TOO_LARGE."""
        exc = pymongo.errors.BulkWriteError(
            {"writeErrors": [{"code": 10334, "errmsg": "doc too large"}]}
        )
        result = CitationMatchingWorkflow._classify_error(exc, paper_id="p1")
        assert result == (FailureType.TERMINAL, "CMATCH_DOC_TOO_LARGE", 1)

    def test_classify_bulk_write_error_other(self):
        """BulkWriteError with other codes → TRANSIENT CMATCH_DB_BULK_PARTIAL."""
        exc = pymongo.errors.BulkWriteError(
            {"writeErrors": [{"code": 11000, "errmsg": "duplicate key"}]}
        )
        result = CitationMatchingWorkflow._classify_error(exc, paper_id="p1")
        assert result == (FailureType.TRANSIENT, "CMATCH_DB_BULK_PARTIAL", 1)

    def test_classify_general_pymongo_error(self):
        class CustomPyMongoError(pymongo.errors.PyMongoError):
            pass

        result = CitationMatchingWorkflow._classify_error(
            CustomPyMongoError("some error"), paper_id="p1"
        )
        assert result == (FailureType.TRANSIENT, "CMATCH_DB_WRITE_GENERAL", 1)

    def test_classify_unknown_exception(self):
        result = CitationMatchingWorkflow._classify_error(
            RuntimeError("unexpected"), paper_id="p1"
        )
        assert result == (FailureType.TERMINAL, "CMATCH_INTERNAL_ERROR", 1)

    def test_classify_attempt_count_first_failure(self):
        """No existing_failure → attempt_count = 1."""
        result = CitationMatchingWorkflow._classify_error(
            KeyError("test"), paper_id="p1", existing_failure=None
        )
        assert result[2] == 1

    def test_classify_attempt_count_increments(self):
        """Existing failure with attempt_count=2 → new attempt_count = 3."""
        existing = {"attempt_count": 2}
        result = CitationMatchingWorkflow._classify_error(
            RuntimeError("again"), paper_id="p1", existing_failure=existing
        )
        assert result[2] == 3

    def test_classify_no_auto_upgrade_transient_to_terminal(self):
        """TRANSIENT stays TRANSIENT regardless of attempt_count (D-02)."""
        existing = {"attempt_count": 10}
        result = CitationMatchingWorkflow._classify_error(
            pymongo.errors.NetworkTimeout("persistent"),
            paper_id="p1",
            existing_failure=existing,
        )
        assert result[0] == FailureType.TRANSIENT
        assert result[1] == "CMATCH_DB_WRITE_NETWORK"
        assert result[2] == 11

    def test_classify_bulk_write_without_details(self):
        """BulkWriteError without writeErrors in details → TRANSIENT CMATCH_DB_BULK_PARTIAL."""
        exc = pymongo.errors.BulkWriteError({"note": "no writeErrors"})
        result = CitationMatchingWorkflow._classify_error(exc, paper_id="p1")
        assert result == (FailureType.TRANSIENT, "CMATCH_DB_BULK_PARTIAL", 1)


# ═══════════════════════════════════════════════════════════════════════
# I7 Invariant — Run-mode Query ⊥ MODULE_BLOCK_MAP
# ═══════════════════════════════════════════════════════════════════════


class TestI7Invariant:
    """Programmatic I7 proof: query fields must be disjoint from module-owned fields."""

    # Fields owned by CITATION_MATCHING in MODULE_BLOCK_MAP
    OWNED = {"citations.resolved_citations", "audit.last_updated_at", "audit.last_updated_by_run_id"}

    def test_run_mode_i7(self):
        query = CitationMatchingWorkflow._build_query_filter(
            job_id="j1", execution_mode=ExecutionMode.RUN
        )
        query_keys = set(query.keys())
        assert query_keys.isdisjoint(self.OWNED), (
            f"run query keys {query_keys} overlap owned fields {self.OWNED}"
        )

    def test_reprocess_mode_i7(self):
        query = CitationMatchingWorkflow._build_query_filter(
            job_id="j1", execution_mode=ExecutionMode.REPROCESS
        )
        query_keys = set(query.keys())
        assert query_keys.isdisjoint(self.OWNED), (
            f"reprocess query keys {query_keys} overlap owned fields {self.OWNED}"
        )

    def test_continue_mode_i7(self):
        query = CitationMatchingWorkflow._build_query_filter(
            job_id="j1", execution_mode=ExecutionMode.CONTINUE
        )
        query_keys = set(query.keys())
        assert query_keys.isdisjoint(self.OWNED), (
            f"continue query keys {query_keys} overlap owned fields {self.OWNED}"
        )
