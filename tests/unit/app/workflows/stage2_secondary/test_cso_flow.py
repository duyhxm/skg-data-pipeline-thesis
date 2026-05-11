from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pydantic
import pymongo.errors
import pytest

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.stage2_secondary.cso_flow import CsoEnrichmentWorkflow
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType


# ---------------------------------------------------------------------------
# Enabled guard — T-07
# ---------------------------------------------------------------------------


def test_cso_workflow_disabled_returns_early_no_db_calls():
    """enabled=False => immediate return with zero counts, no DB/worker calls."""
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": False,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={},
        )

    # Must return immediately with zero counts
    assert result == {
        "processed_count": 0,
        "failed_count": 0,
        "message": "Module disabled by config",
    }

    # No DB queries, no worker processes
    paper_repo.find_projections.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()
    raw_repo.insert_responses.assert_not_called()
    mock_process_batch.assert_not_called()


def test_cso_workflow_disabled_emits_skipped_event(caplog):
    """enabled=False => workflow_skipped log event emitted."""
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": False,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with (
        patch(
            "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
        ),
        caplog.at_level(
            "INFO", logger="skg_pipeline.app.workflows.stage2_secondary.cso_flow"
        ),
    ):
        workflow.execute(job_id="job_1", run_id="run_1", config={})

    events = {getattr(r, "event", None) for r in caplog.records}
    assert "stage2_cso_enrichment_workflow_skipped" in events
    assert "stage2_cso_enrichment_workflow_started" not in events

    # Verify reason field
    skipped_records = [
        r for r in caplog.records
        if getattr(r, "event", None) == "stage2_cso_enrichment_workflow_skipped"
    ]
    assert len(skipped_records) == 1
    assert getattr(skipped_records[0], "reason", None) == "disabled_by_config"
    assert getattr(skipped_records[0], "status", None) == "skipped"


def test_cso_workflow_disabled_via_override():
    """enabled=False in override (even if defaults say True) => short-circuit."""
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"enabled": False},
        )

    assert result == {
        "processed_count": 0,
        "failed_count": 0,
        "message": "Module disabled by config",
    }
    paper_repo.find_projections.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()
    raw_repo.insert_responses.assert_not_called()
    mock_process_batch.assert_not_called()


def test_cso_workflow_enabled_true_normal_flow():
    """enabled=True (or absent with truthy default) => normal execution."""
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([])

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={},
        )

    # Normal flow: DB query was made, worker was called
    paper_repo.find_projections.assert_called_once()
    mock_process_batch.assert_called_once()
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0


# ---------------------------------------------------------------------------
# Config merge, state promotion, metrics
# ---------------------------------------------------------------------------


def test_cso_workflow_config_merge_state_promotion_and_metrics():
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": 11,
        "workers": 4,
        "nested": {"a": 1, "b": 2},
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
            },
            {
                "paper_id": "paper_2",
                "core": {"title": "T2", "abstract": "A2", "keywords": ["k2"]},
                "audit": {"job_id": "job_1"},
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    batch_1 = {
        "domain_data": [{"paper_id": "paper_1", "blocks": {"semantics": {"cso_topics": []}}}],
        "raw_responses": [SimpleNamespace(is_success=True)],
        "errors": [],
    }
    batch_2 = {
        "domain_data": [{"paper_id": "paper_2", "blocks": {"semantics": {"cso_topics": []}}}],
        "raw_responses": [SimpleNamespace(is_success=True)],
        "errors": [],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch_1, batch_2])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"batch_size": 10, "nested": {"b": 9}},
        )

    find_projection_kwargs = paper_repo.find_projections.call_args.kwargs
    assert find_projection_kwargs["query_filter"] == {
        "audit.job_id": "job_1",
        "$or": [
            {
                "governance.module_completion.cso_enrichment": {"$exists": True, "$ne": True},
                "governance.module_failures.cso_enrichment.error_type": {"$ne": "TERMINAL"},
            },
            {
                "governance.module_completion.cso_enrichment": {"$exists": False},
                "semantics.cso_topics": {"$exists": False},
            },
        ],
    }
    assert find_projection_kwargs["fields"] == [
        "paper_id",
        "core.title", "core.abstract", "core.keywords",
        "audit.job_id",
        "governance.module_completion",      # PESSM: attempt-count source
        "governance.module_failures",         # PESSM: attempt-count source
    ]
    assert find_projection_kwargs["batch_size"] == 10

    process_kwargs = mock_process_batch.call_args.kwargs
    assert process_kwargs["config"] == {
        "batch_size": 10,
        "limit": 11,
        "workers": 4,
        "nested": {"a": 1, "b": 9},
        "enabled": True,
    }
    assert process_kwargs["batch_size"] == 10
    assert process_kwargs["limit"] == 11
    assert process_kwargs["workers"] == 4

    assert raw_repo.insert_responses.call_count == 2
    assert paper_repo.bulk_patch_blocks.call_count == 2

    first_payload = paper_repo.bulk_patch_blocks.call_args_list[0].args[0]
    second_payload = paper_repo.bulk_patch_blocks.call_args_list[1].args[0]
    # Verify dot-notation control-plane keys in governance block
    assert first_payload[0]["blocks"]["governance"]["module_completion.cso_enrichment"] is True
    # T-08: governance.state must NOT be set by workflow (engine bulk update)
    assert "state" not in first_payload[0]["blocks"]["governance"]
    assert second_payload[0]["blocks"]["governance"]["module_completion.cso_enrichment"] is True
    assert "state" not in second_payload[0]["blocks"]["governance"]

    assert result["processed_count"] == 2
    assert result["failed_count"] == 0


def test_cso_workflow_emits_lifecycle_events(caplog):
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 25,
        "limit": None,
        "workers": 3,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([])

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([])
        with caplog.at_level(
            "INFO", logger="skg_pipeline.app.workflows.stage2_secondary.cso_flow"
        ):
            workflow.execute(job_id="job_1", run_id="run_1", config={})

    events = [getattr(record, "event", None) for record in caplog.records]
    assert "stage2_cso_enrichment_workflow_started" in events
    assert "stage2_cso_enrichment_query_filter_resolved" in events
    assert "stage2_cso_enrichment_workflow_completed" in events


def test_cso_workflow_uses_defaults_when_override_is_empty():
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 25,
        "limit": None,
        "workers": 3,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([])

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([])
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    process_kwargs = mock_process_batch.call_args.kwargs
    assert process_kwargs["config"]["batch_size"] == 25
    assert process_kwargs["batch_size"] == 25
    assert process_kwargs["workers"] == 3
    assert process_kwargs["limit"] is None
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0


def test_cso_query_filter_run_uses_pessm_dual_read():
    assert CsoEnrichmentWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=ExecutionMode.RUN,
    ) == {
        "audit.job_id": "job_1",
        "$or": [
            {
                "governance.module_completion.cso_enrichment": {"$exists": True, "$ne": True},
                "governance.module_failures.cso_enrichment.error_type": {"$ne": "TERMINAL"},
            },
            {
                "governance.module_completion.cso_enrichment": {"$exists": False},
                "semantics.cso_topics": {"$exists": False},
            },
        ],
    }


def test_cso_query_filter_reprocess_uses_job_scope_only():
    assert CsoEnrichmentWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=ExecutionMode.REPROCESS,
    ) == {"audit.job_id": "job_1"}


@pytest.mark.parametrize("execution_mode", ["run", "continue"])
def test_cso_query_filter_continue_matches_run_policy(execution_mode):
    mode = ExecutionMode(execution_mode)
    assert CsoEnrichmentWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=mode,
    ) == {
        "audit.job_id": "job_1",
        "$or": [
            {
                "governance.module_completion.cso_enrichment": {"$exists": True, "$ne": True},
                "governance.module_failures.cso_enrichment.error_type": {"$ne": "TERMINAL"},
            },
            {
                "governance.module_completion.cso_enrichment": {"$exists": False},
                "semantics.cso_topics": {"$exists": False},
            },
        ],
    }


def test_cso_mode_policy_labels_are_explicit():
    assert (
        CsoEnrichmentWorkflow._mode_policy_label(ExecutionMode.RUN)
        == "forward_pending_enrichment"
    )
    assert (
        CsoEnrichmentWorkflow._mode_policy_label(ExecutionMode.CONTINUE)
        == "forward_pending_enrichment"
    )
    assert (
        CsoEnrichmentWorkflow._mode_policy_label(ExecutionMode.REPROCESS)
        == "reprocess_job_scope_only"
    )


# ---------------------------------------------------------------------------
# _classify_error() — Error taxonomy + escalation gate
# ---------------------------------------------------------------------------


class _SomeUnknownError(Exception):
    """Custom exception for testing the fail-safe default."""


class TestClassifyError:
    """Comprehensive tests for ``_classify_error`` covering all 18 spec error types."""

    # --- Escalation gate ---

    @pytest.mark.parametrize(
        ("attempt_count", "max_retries", "expected"),
        [
            (1, 3, FailureType.TRANSIENT),
            (2, 3, FailureType.TRANSIENT),
            (3, 3, FailureType.TRANSIENT),
            (4, 3, FailureType.TERMINAL),
            (5, 3, FailureType.TERMINAL),
            (1, 1, FailureType.TRANSIENT),
            (2, 1, FailureType.TERMINAL),
            (3, 5, FailureType.TRANSIENT),
            (6, 5, FailureType.TERMINAL),
        ],
    )
    def test_escalation_gate_semantics(
        self,
        attempt_count: int,
        max_retries: int,
        expected: FailureType,
    ) -> None:
        """Escalation gate uses > not >=: attempt <= max_retries is TRANSIENT."""
        exc = BrokenProcessPool()  # would be TRANSIENT if gate did not intervene
        assert (
            CsoEnrichmentWorkflow._classify_error(
                exc, attempt_count=attempt_count, max_paper_retries=max_retries
            )
            is expected
        )

    # --- Group D: Database ---

    @pytest.mark.parametrize(
        ("exc", "expected"),
        [
            pytest.param(
                pymongo.errors.ConnectionFailure("connection lost"),
                FailureType.TRANSIENT,
                id="E11",
            ),
            pytest.param(
                pymongo.errors.ServerSelectionTimeoutError("no servers"),
                FailureType.TRANSIENT,
                id="E12",
            ),
            pytest.param(
                pymongo.errors.OperationFailure("auth failed", code=13),
                FailureType.TERMINAL,
                id="E13",
            ),
            pytest.param(
                pymongo.errors.BulkWriteError({"writeErrors": [], "nInserted": 0}),
                FailureType.TERMINAL,
                id="E14",
            ),
        ],
    )
    def test_group_d_database(
        self,
        exc: Exception,
        expected: FailureType,
    ) -> None:
        """Database errors: E11-E12 TRANSIENT, E13-E14 TERMINAL."""
        assert (
            CsoEnrichmentWorkflow._classify_error(exc, attempt_count=1)
            is expected
        )

    # --- Group B: Process Pool ---

    @pytest.mark.parametrize(
        ("exc", "expected"),
        [
            pytest.param(
                BrokenProcessPool(),
                FailureType.TRANSIENT,
                id="E7",
            ),
            pytest.param(
                OSError(24, "Too many open files"),
                FailureType.TRANSIENT,
                id="E6",
            ),
            pytest.param(
                KeyboardInterrupt(),
                FailureType.TRANSIENT,
                id="E8",
            ),
        ],
    )
    def test_group_b_process_pool(
        self,
        exc: Exception,
        expected: FailureType,
    ) -> None:
        """Process pool errors: E6-E8 TRANSIENT."""
        assert (
            CsoEnrichmentWorkflow._classify_error(exc, attempt_count=1)
            is expected
        )

    # --- Group A: Model & Package ---

    @pytest.mark.parametrize(
        ("exc", "expected"),
        [
            pytest.param(
                ImportError("no module named cso_classifier"),
                FailureType.TERMINAL,
                id="E1-ImportError",
            ),
            pytest.param(
                ModuleNotFoundError("No module named 'cso_classifier'"),
                FailureType.TERMINAL,
                id="E1-ModuleNotFoundError",
            ),
            pytest.param(
                RuntimeError("model not initialized"),
                FailureType.TERMINAL,
                id="E3",
            ),
        ],
    )
    def test_group_a_model_package(
        self,
        exc: Exception,
        expected: FailureType,
    ) -> None:
        """Model & package errors: E1, E3 TERMINAL."""
        assert (
            CsoEnrichmentWorkflow._classify_error(exc, attempt_count=1)
            is expected
        )

    # --- Group A: E3 edge case (RuntimeError without magic string) ---

    def test_group_a_runtime_error_without_initialized_phrase(self) -> None:
        """RuntimeError without 'not initialized' falls through to fail-safe TERMINAL."""
        exc = RuntimeError("some other runtime error")
        assert (
            CsoEnrichmentWorkflow._classify_error(exc, attempt_count=1)
            is FailureType.TERMINAL
        )

    # --- Group C: Data Construction ---

    @pytest.mark.parametrize(
        ("exc", "expected"),
        [
            pytest.param(
                pydantic.ValidationError.from_exception_data(
                    "RawResponseDocument",
                    [{"type": "missing", "loc": ("response_id",), "msg": "Field required", "input": {}}],
                ),
                FailureType.TERMINAL,
                id="E9",
            ),
        ],
    )
    def test_group_c_data_construction(
        self,
        exc: Exception,
        expected: FailureType,
    ) -> None:
        """Data construction errors: E9, E10 (pydantic.ValidationError) TERMINAL."""
        assert (
            CsoEnrichmentWorkflow._classify_error(exc, attempt_count=1)
            is expected
        )

    # --- Group E: Configuration ---

    @pytest.mark.parametrize(
        ("exc", "expected"),
        [
            pytest.param(
                AttributeError("'NoneType' object has no attribute 'enrich'"),
                FailureType.TERMINAL,
                id="E15",
            ),
            pytest.param(
                TypeError("unsupported operand type(s) for +: 'int' and 'str'"),
                FailureType.TERMINAL,
                id="E16-TypeError",
            ),
            pytest.param(
                ValueError("invalid literal for int() with base 10: 'abc'"),
                FailureType.TERMINAL,
                id="E16-ValueError",
            ),
        ],
    )
    def test_group_e_configuration(
        self,
        exc: Exception,
        expected: FailureType,
    ) -> None:
        """Configuration errors: E15, E16 TERMINAL."""
        assert (
            CsoEnrichmentWorkflow._classify_error(exc, attempt_count=1)
            is expected
        )

    # --- Group F: Resource & Unknown ---

    @pytest.mark.parametrize(
        ("exc", "expected"),
        [
            pytest.param(
                MemoryError("out of memory"),
                FailureType.TERMINAL,
                id="E17",
            ),
            pytest.param(
                _SomeUnknownError("unexpected failure"),
                FailureType.TERMINAL,
                id="E18",
            ),
        ],
    )
    def test_group_f_resource_and_unknown(
        self,
        exc: Exception,
        expected: FailureType,
    ) -> None:
        """Resource & unknown errors: E17, E18 (fail-safe) TERMINAL."""
        assert (
            CsoEnrichmentWorkflow._classify_error(exc, attempt_count=1)
            is expected
        )

    # --- Edge cases ---

    def test_unknown_exception_failsafe(self) -> None:
        """Any exception type not in the catalog defaults to TERMINAL."""
        exc = _SomeUnknownError("mystery error")
        assert (
            CsoEnrichmentWorkflow._classify_error(exc, attempt_count=1)
            is FailureType.TERMINAL
        )

    def test_classifier_never_raises(self) -> None:
        """_classify_error must never raise — returns TERMINAL for any input."""
        for exc in (
            _SomeUnknownError("weird"),
            pymongo.errors.ConnectionFailure("db down"),
            BrokenProcessPool(),
            ValueError("bad config"),
        ):
            result = CsoEnrichmentWorkflow._classify_error(exc, attempt_count=1)
            assert result in (FailureType.TRANSIENT, FailureType.TERMINAL)

    def test_default_max_paper_retries(self) -> None:
        """Default max_paper_retries=3 when not specified."""
        exc = BrokenProcessPool()
        assert (
            CsoEnrichmentWorkflow._classify_error(exc, attempt_count=3)
            is FailureType.TRANSIENT
        )
        assert (
            CsoEnrichmentWorkflow._classify_error(exc, attempt_count=4)
            is FailureType.TERMINAL
        )


# ---------------------------------------------------------------------------
# BrokenProcessPool handling in execute() — T-08 fail-fast contract
# ---------------------------------------------------------------------------


def test_cso_workflow_broken_pool_caught_and_re_raised():
    """Workflow catches BrokenProcessPool from worker, logs warning, re-raises."""
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 25,
        "limit": None,
        "workers": 3,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "p1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    # Simulate worker yielding a partial batch then raising BrokenProcessPool
    partial_batch = {
        "domain_data": [{"paper_id": "p1", "blocks": {"semantics": {"cso_topics": []}}}],
        "raw_responses": [SimpleNamespace(is_success=True)],
        "errors": [],
    }

    def _broken_generator(*args, **kwargs):
        yield partial_batch
        raise BrokenProcessPool("pool broken")

    with (
        patch(
            "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch",
        ) as mock_process_batch,
        pytest.raises(BrokenProcessPool, match="pool broken"),
    ):
        mock_process_batch.return_value = _broken_generator()
        workflow.execute(job_id="job_1", run_id="run_1", config={})

    # Partial batch should have been processed before the exception
    assert raw_repo.insert_responses.call_count == 1
    assert paper_repo.bulk_patch_blocks.call_count == 1


# ---------------------------------------------------------------------------
# _patch_control_plane() — Dot-notation control-plane patches
# ---------------------------------------------------------------------------


class TestPatchControlPlane:
    """Comprehensive tests for ``_patch_control_plane`` covering all 3 status values."""

    def test_success_uses_dot_notation(self) -> None:
        """Success patch uses flat dot-notation for module_completion."""
        result = CsoEnrichmentWorkflow._patch_control_plane(
            paper_id="paper_1",
            status="success",
        )
        assert result == {
            "module_completion.cso_enrichment": True,
        }
        # CRITICAL: must NOT be nested dict — would wipe other modules' entries
        assert "module_completion" not in result or not isinstance(
            result.get("module_completion"), dict
        )
        assert "module_failures" not in result

    def test_success_does_not_include_failures(self) -> None:
        """Success patch must NOT touch module_failures (preserves audit trail)."""
        result = CsoEnrichmentWorkflow._patch_control_plane(
            paper_id="paper_1",
            status="success",
        )
        assert "module_failures" not in result
        assert len(result) == 1

    def test_transient_uses_dot_notation(self) -> None:
        """Transient patch uses flat dot-notation for all governance keys."""
        result = CsoEnrichmentWorkflow._patch_control_plane(
            paper_id="paper_1",
            status="transient",
            error_details={
                "error_code": "CSO_CLASSIFIER_ERROR",
                "message": "Classification failed",
                "attempt_count": 2,
            },
        )
        assert result["module_completion.cso_enrichment"] is False
        assert result["module_failures.cso_enrichment.error_type"] == "TRANSIENT"
        assert result["module_failures.cso_enrichment.error_code"] == "CSO_CLASSIFIER_ERROR"
        assert result["module_failures.cso_enrichment.message"] == "Classification failed"
        assert result["module_failures.cso_enrichment.attempt_count"] == 2
        assert isinstance(result["module_failures.cso_enrichment.failed_at"], datetime)
        # CRITICAL: all keys must be flat dot-notation
        for key in result:
            assert "." in key, f"Key '{key}' is not dot-notation"
            assert key.startswith("module_completion.") or key.startswith("module_failures.")

    def test_terminal_uses_dot_notation(self) -> None:
        """Terminal patch uses flat dot-notation and sets completion=True."""
        result = CsoEnrichmentWorkflow._patch_control_plane(
            paper_id="paper_1",
            status="terminal",
            error_details={
                "error_code": "CSO_TERMINAL_ERROR",
                "message": "Fatal error",
                "attempt_count": 4,
            },
        )
        assert result["module_completion.cso_enrichment"] is True
        assert result["module_failures.cso_enrichment.error_type"] == "TERMINAL"
        assert result["module_failures.cso_enrichment.error_code"] == "CSO_TERMINAL_ERROR"
        assert result["module_failures.cso_enrichment.message"] == "Fatal error"
        assert result["module_failures.cso_enrichment.attempt_count"] == 4
        assert isinstance(result["module_failures.cso_enrichment.failed_at"], datetime)
        for key in result:
            assert "." in key, f"Key '{key}' is not dot-notation"

    def test_transient_failed_at_is_set(self) -> None:
        """failed_at must be explicitly set (PaperModuleFailure has no default)."""
        result = CsoEnrichmentWorkflow._patch_control_plane(
            paper_id="paper_1",
            status="transient",
            error_details={
                "error_code": "E001",
                "message": "test",
                "attempt_count": 1,
            },
        )
        assert isinstance(result["module_failures.cso_enrichment.failed_at"], datetime)

    def test_transient_defaults_with_empty_details(self) -> None:
        """Transient with no error_details uses safe defaults."""
        result = CsoEnrichmentWorkflow._patch_control_plane(
            paper_id="paper_1",
            status="transient",
        )
        assert result["module_completion.cso_enrichment"] is False
        assert result["module_failures.cso_enrichment.error_code"] == "UNKNOWN"
        assert result["module_failures.cso_enrichment.message"] == ""
        assert result["module_failures.cso_enrichment.attempt_count"] == 1
        assert isinstance(result["module_failures.cso_enrichment.failed_at"], datetime)

    def test_terminal_defaults_with_empty_details(self) -> None:
        """Terminal with no error_details uses safe defaults."""
        result = CsoEnrichmentWorkflow._patch_control_plane(
            paper_id="paper_1",
            status="terminal",
        )
        assert result["module_completion.cso_enrichment"] is True
        assert result["module_failures.cso_enrichment.error_code"] == "UNKNOWN"
        assert result["module_failures.cso_enrichment.message"] == ""
        assert result["module_failures.cso_enrichment.attempt_count"] == 1

    def test_invalid_status_raises_value_error(self) -> None:
        """Unknown status must raise ValueError."""
        with pytest.raises(ValueError, match="Unknown status"):
            CsoEnrichmentWorkflow._patch_control_plane(
                paper_id="paper_1",
                status="invalid",  # type: ignore[arg-type]
            )

    def test_dot_notation_cross_module_safety(self) -> None:
        """Verify keys don't use nested dicts that would wipe other modules.

        This is the CRITICAL data safety assertion from §6.3.3.
        """
        success_patch = CsoEnrichmentWorkflow._patch_control_plane(
            paper_id="x", status="success"
        )
        assert "module_completion.cso_enrichment" in success_patch
        assert success_patch == {"module_completion.cso_enrichment": True}
        # If this were nested, it would WIPE module_completion.arxiv_enrichment

        transient_patch = CsoEnrichmentWorkflow._patch_control_plane(
            paper_id="x",
            status="transient",
            error_details={"error_code": "ERR", "message": "err", "attempt_count": 1},
        )
        # Every key is explicitly scoped to cso_enrichment
        assert "module_failures.cso_enrichment.error_type" in transient_patch
        assert "module_failures.cso_enrichment.attempt_count" in transient_patch
        # No bare module_failures key (would wipe arxiv_enrichment failures)
        assert "module_failures" not in transient_patch


# ---------------------------------------------------------------------------
# Error handling in execute() — control-plane writes for failed papers
# ---------------------------------------------------------------------------


def test_cso_workflow_error_handling_creates_governance_patches():
    """Error entries from worker get classified and control-plane-patched."""
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
            },
            {
                "paper_id": "paper_2",
                "core": {"title": "T2", "abstract": "A2", "keywords": ["k2"]},
                "audit": {"job_id": "job_1"},
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    batch_with_errors = {
        "domain_data": [{"paper_id": "paper_1", "blocks": {"semantics": {"cso_topics": [{"topic": "ML", "confidence": 0.9}]}}}],
        "raw_responses": [SimpleNamespace(is_success=True)],
        "errors": [
            {
                "paper_id": "paper_2",
                "error": RuntimeError("Classifier internal error"),
                "error_code": "CSO_CLASSIFIER_ERROR",
            },
        ],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch_with_errors])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={},
        )

    # Verify batch_blocks call
    assert paper_repo.bulk_patch_blocks.call_count == 1
    payload = paper_repo.bulk_patch_blocks.call_args_list[0].args[0]
    assert len(payload) == 2

    # First paper (successful) — has semantics data + governance patch
    first = payload[0]
    assert first["paper_id"] == "paper_1"
    assert "semantics" in first["blocks"]
    assert first["blocks"]["governance"]["module_completion.cso_enrichment"] is True

    # Second paper (failed) — governance-only patch with TERMINAL classification
    second = payload[1]
    assert second["paper_id"] == "paper_2"
    # Only governance block (no semantics — classification failed)
    assert list(second["blocks"].keys()) == ["governance"]
    # RuntimeError without "not initialized" → failsafe TERMINAL
    assert second["blocks"]["governance"]["module_completion.cso_enrichment"] is True
    assert second["blocks"]["governance"]["module_failures.cso_enrichment.error_type"] == "TERMINAL"
    assert second["blocks"]["governance"]["module_failures.cso_enrichment.error_code"] == "CSO_CLASSIFIER_ERROR"
    assert second["blocks"]["governance"]["module_failures.cso_enrichment.message"] == "Classifier internal error"
    assert second["blocks"]["governance"]["module_failures.cso_enrichment.attempt_count"] == 1

    # Result metrics
    assert result["processed_count"] == 1  # only paper_1 was successful
    assert result["failed_count"] == 1     # paper_2 had error


def test_cso_workflow_error_handling_attempt_count_escalation():
    """Attempt count is read from existing failures and incremented."""
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()

    # Paper already has 2 previous failures
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
                "governance": {
                    "module_failures": {
                        "cso_enrichment": {
                            "error_type": "TRANSIENT",
                            "error_code": "PREV_ERROR",
                            "message": "Previous failure",
                            "failed_at": datetime.now(timezone.utc),
                            "attempt_count": 2,
                        },
                    },
                },
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    batch = {
        "domain_data": [],
        "raw_responses": [],
        "errors": [
            {
                "paper_id": "paper_1",
                "error": BrokenProcessPool("pool died"),
                "error_code": "BROKEN_POOL",
            },
        ],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"max_paper_retries": 3},
        )

    # Verify attempt_count = 2 (existing) + 1 = 3
    payload = paper_repo.bulk_patch_blocks.call_args_list[0].args[0]
    assert payload[0]["blocks"]["governance"]["module_failures.cso_enrichment.attempt_count"] == 3
    # attempt 3 <= max_paper_retries(3) → TRANSIENT
    assert payload[0]["blocks"]["governance"]["module_failures.cso_enrichment.error_type"] == "TRANSIENT"
    assert payload[0]["blocks"]["governance"]["module_completion.cso_enrichment"] is False
    assert result["processed_count"] == 0
    assert result["failed_count"] == 1


def test_cso_workflow_error_handling_escalation_to_terminal():
    """After max retries, TRANSIENT escalates to TERMINAL."""
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()

    # Paper already has 3 previous failures (max_paper_retries=3)
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
                "governance": {
                    "module_failures": {
                        "cso_enrichment": {
                            "error_type": "TRANSIENT",
                            "error_code": "PREV_ERROR",
                            "message": "Previous failure",
                            "failed_at": datetime.now(timezone.utc),
                            "attempt_count": 3,
                        },
                    },
                },
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    batch = {
        "domain_data": [],
        "raw_responses": [],
        "errors": [
            {
                "paper_id": "paper_1",
                "error": BrokenProcessPool("pool died again"),
                "error_code": "BROKEN_POOL",
            },
        ],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"max_paper_retries": 3},
        )

    # Verify escalation: attempt_count = 3 (existing) + 1 = 4 > max_paper_retries(3) → TERMINAL
    payload = paper_repo.bulk_patch_blocks.call_args_list[0].args[0]
    assert payload[0]["blocks"]["governance"]["module_failures.cso_enrichment.attempt_count"] == 4
    assert payload[0]["blocks"]["governance"]["module_failures.cso_enrichment.error_type"] == "TERMINAL"
    # TERMINAL sets completion=True
    assert payload[0]["blocks"]["governance"]["module_completion.cso_enrichment"] is True
    assert result["processed_count"] == 0
    assert result["failed_count"] == 1


def test_cso_workflow_error_handling_emits_log_events(caplog):
    """Error classification emits per-paper completed log events."""
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    batch = {
        "domain_data": [{"paper_id": "paper_1", "blocks": {"semantics": {"cso_topics": [{"topic": "NLP"}]}}}],
        "raw_responses": [SimpleNamespace(is_success=True)],
        "errors": [],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch])
        with caplog.at_level(
            "INFO", logger="skg_pipeline.app.workflows.stage2_secondary.cso_flow"
        ):
            workflow.execute(job_id="job_1", run_id="run_1", config={})

    events = [getattr(r, "event", None) for r in caplog.records]
    assert "stage2_cso_enrichment_paper_completed" in events


def test_cso_workflow_error_handling_emits_failed_log_events(caplog):
    """Error entries emit per-paper failed_transient or failed_terminal events."""
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    batch = {
        "domain_data": [],
        "raw_responses": [],
        "errors": [
            {
                "paper_id": "paper_1",
                "error": RuntimeError("unknown error"),
                "error_code": "CSO_ERROR",
            },
        ],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch])
        with caplog.at_level(
            "INFO", logger="skg_pipeline.app.workflows.stage2_secondary.cso_flow"
        ):
            workflow.execute(job_id="job_1", run_id="run_1", config={})

    events = [getattr(r, "event", None) for r in caplog.records]
    # RuntimeError (without "not initialized") → failsafe TERMINAL
    assert "stage2_cso_enrichment_paper_failed_terminal" in events


def test_cso_workflow_broken_pool_logs_warning(caplog):
    """BrokenProcessPool logger emits a distinct warning event."""
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 25,
        "limit": None,
        "workers": 3,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([])

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    def _broken_generator(*args, **kwargs):
        yield {"domain_data": [], "raw_responses": [], "errors": []}
        raise BrokenProcessPool("pool broken")

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch",
    ) as mock_process_batch:
        mock_process_batch.return_value = _broken_generator()
        with (
            caplog.at_level("WARNING", logger="skg_pipeline.app.workflows.stage2_secondary.cso_flow"),
            pytest.raises(BrokenProcessPool),
        ):
            workflow.execute(job_id="job_1", run_id="run_1", config={})

    events = [getattr(r, "event", None) for r in caplog.records]
    assert "stage2_cso_enrichment_pool_broken" in events


# ---------------------------------------------------------------------------
# _build_query_filter — legacy dual-read paper selection semantics
# Design spec §7.4.1 trace table: legacy papers without module_completion use
# Branch 2 fallback ($exists:False + semantics.cso_topics $exists:False).
# ---------------------------------------------------------------------------


def test_cso_query_filter_run_excludes_legacy_processed():
    """RUN mode — legacy processed paper (has cso_topics, no module_completion)
    is NOT selected by either branch.

    Trace table row: Pre-PESSM, already processed.
      Branch 1: $exists:True on module_completion.cso_enrichment  → FAIL (field absent)
      Branch 2: $exists:False on semantics.cso_topics             → FAIL (field exists)
      Result: NOT selected.
    """
    result = CsoEnrichmentWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=ExecutionMode.RUN,
    )
    # Verify the filter structure includes the dual-read $or
    assert result["audit.job_id"] == "job_1"
    assert "$or" in result
    assert len(result["$or"]) == 2

    branch_1, branch_2 = result["$or"]

    # Branch 1: PESSM control-plane must exist → legacy papers without it fail
    assert branch_1["governance.module_completion.cso_enrichment"] == {
        "$exists": True,
        "$ne": True,
    }
    assert (
        branch_1["governance.module_failures.cso_enrichment.error_type"]
        == {"$ne": "TERMINAL"}
    )

    # Branch 2: legacy fallback requires both conditions
    assert branch_2["governance.module_completion.cso_enrichment"] == {"$exists": False}
    assert branch_2["semantics.cso_topics"] == {"$exists": False}

    # Sanity: a paper with cso_topics but no module_completion fails both branches
    # (Branch 1: $exists:True fails; Branch 2: $exists:False on cso_topics fails)


def test_cso_query_filter_run_selects_legacy_unprocessed():
    """RUN mode — legacy unprocessed paper (no cso_topics, no module_completion)
    IS selected by Branch 2 (legacy fallback).

    Trace table row: Pre-PESSM, not yet processed.
      Branch 1: $exists:True on module_completion.cso_enrichment  → FAIL (field absent)
      Branch 2: $exists:False on both                            → PASS (both true)
      Result: Selected by Branch 2.
    """
    result = CsoEnrichmentWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=ExecutionMode.RUN,
    )
    assert "$or" in result
    branch_2 = result["$or"][1]

    # Branch 2 requires BOTH: module_completion absent AND cso_topics absent
    assert branch_2["governance.module_completion.cso_enrichment"] == {"$exists": False}
    assert branch_2["semantics.cso_topics"] == {"$exists": False}

    # A paper with neither field matches both conditions → selected
    assert branch_2["governance.module_completion.cso_enrichment"]["$exists"] is False
    assert branch_2["semantics.cso_topics"]["$exists"] is False


# ---------------------------------------------------------------------------
# Control-plane event: paper_failed_transient — caplog verification
# ---------------------------------------------------------------------------


def test_cso_workflow_failed_transient_emits_log_event(caplog):
    """TRANSIENT errors emit paper_failed_transient event with paper_id,
    error_code, and attempt_count."""
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([
        {
            "paper_id": "paper_1",
            "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
            "audit": {"job_id": "job_1"},
        },
    ])

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    # BrokenProcessPool at attempt_count=1 is classified as TRANSIENT
    batch = {
        "domain_data": [],
        "raw_responses": [],
        "errors": [
            {
                "paper_id": "paper_1",
                "error": BrokenProcessPool("pool died"),
                "error_code": "BROKEN_POOL",
            },
        ],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch])
        with caplog.at_level(
            "INFO", logger="skg_pipeline.app.workflows.stage2_secondary.cso_flow"
        ):
            workflow.execute(job_id="job_1", run_id="run_1", config={})

    events = [getattr(r, "event", None) for r in caplog.records]
    assert "stage2_cso_enrichment_paper_failed_transient" in events

    # Verify event payload fields
    transient_records = [
        r for r in caplog.records
        if getattr(r, "event", None) == "stage2_cso_enrichment_paper_failed_transient"
    ]
    assert len(transient_records) == 1
    assert getattr(transient_records[0], "paper_id", None) == "paper_1"
    assert getattr(transient_records[0], "error_code", None) == "BROKEN_POOL"
    assert getattr(transient_records[0], "attempt_count", None) == 1
    assert getattr(transient_records[0], "status", None) == "failed"


# ═══════════════════════════════════════════════════════════════════════════════
# Execution Mode Tests — §11.2 PESSM-03
# ═══════════════════════════════════════════════════════════════════════════════


def test_run_mode_skips_completed():
    """RUN mode — papers with module_completion.cso_enrichment=True are NOT
    queried. Verifies that execute() passes the correct dual-read filter to
    find_projections, excluding already-completed papers.
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    # Simulate only uncompleted papers returned (filter applied by MongoDB)
    paper_repo.find_projections.return_value = iter([])

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"execution_mode": "run"},
        )

    # Verify find_projections received the RUN dual-read filter
    filter_arg = paper_repo.find_projections.call_args.kwargs["query_filter"]
    assert filter_arg["audit.job_id"] == "job_1"
    assert "$or" in filter_arg
    assert len(filter_arg["$or"]) == 2

    # Branch 1: PESSM — module_completion exists AND is not True
    b1 = filter_arg["$or"][0]
    assert b1["governance.module_completion.cso_enrichment"] == {"$exists": True, "$ne": True}
    assert b1["governance.module_failures.cso_enrichment.error_type"] == {"$ne": "TERMINAL"}

    # Branch 2: Legacy fallback — module_completion absent AND cso_topics absent
    b2 = filter_arg["$or"][1]
    assert b2["governance.module_completion.cso_enrichment"] == {"$exists": False}
    assert b2["semantics.cso_topics"] == {"$exists": False}

    # Result: no papers processed
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0


def test_continue_mode_idempotent():
    """CONTINUE mode — running on already-processed papers yields zero
    processing. Same filter as RUN, so MongoDB returns empty cursor when
    all papers are complete.
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    # Simulate already-processed corpus — no papers match CONTINUE filter
    paper_repo.find_projections.return_value = iter([])

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"execution_mode": "continue"},
        )

    # Verify CONTINUE uses the same filter as RUN
    filter_arg = paper_repo.find_projections.call_args.kwargs["query_filter"]
    assert filter_arg["audit.job_id"] == "job_1"
    assert "$or" in filter_arg

    # Verify zero processing — idempotent resume
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0


def test_reprocess_mode_overrides():
    """REPROCESS mode — selects ALL job-scoped papers regardless of
    completion status. Engine resets control-plane before dispatch.
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    # Simulate ALL papers returned (including previously completed ones)
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
                "governance": {
                    "module_completion": {"cso_enrichment": True},
                },
            },
            {
                "paper_id": "paper_2",
                "core": {"title": "T2", "abstract": "A2", "keywords": ["k2"]},
                "audit": {"job_id": "job_1"},
                # No module_completion at all — pre-PESSM or never run
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    batch_1 = {
        "domain_data": [{"paper_id": "paper_1", "blocks": {"semantics": {"cso_topics": []}}}],
        "raw_responses": [SimpleNamespace(is_success=True)],
        "errors": [],
    }
    batch_2 = {
        "domain_data": [{"paper_id": "paper_2", "blocks": {"semantics": {"cso_topics": []}}}],
        "raw_responses": [SimpleNamespace(is_success=True)],
        "errors": [],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch_1, batch_2])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"execution_mode": "reprocess"},
        )

    # Verify REPROCESS filter: job_id only — no control-plane predicates
    filter_arg = paper_repo.find_projections.call_args.kwargs["query_filter"]
    assert filter_arg == {"audit.job_id": "job_1"}
    assert "$or" not in filter_arg

    # Both papers processed — even previously completed paper_1
    assert result["processed_count"] == 2
    assert result["failed_count"] == 0


def test_run_mode_retries_transient():
    """RUN mode — papers with TRANSIENT failure (module_completion=False,
    module_failures.error_type=TRANSIENT) ARE selected for retry.

    Branch 1 of the RUN filter matches papers where module_completion
    exists and is not True, AND error_type is not TERMINAL.
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    # Paper with TRANSIENT failure — should be selected by RUN filter
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
                "governance": {
                    "module_completion": {"cso_enrichment": False},
                    "module_failures": {
                        "cso_enrichment": {
                            "error_type": "TRANSIENT",
                            "error_code": "BROKEN_POOL",
                            "message": "Previous transient failure",
                            "attempt_count": 1,
                        },
                    },
                },
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    batch = {
        "domain_data": [{"paper_id": "paper_1", "blocks": {"semantics": {"cso_topics": [{"topic": "ML"}]}}}],
        "raw_responses": [SimpleNamespace(is_success=True)],
        "errors": [],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"execution_mode": "run"},
        )

    # Verify paper_1 was processed (TRANSIENT papers are retry-able)
    assert result["processed_count"] == 1
    assert result["failed_count"] == 0

    # Verify the filter included the TRANSIENT retry path
    filter_arg = paper_repo.find_projections.call_args.kwargs["query_filter"]
    assert "governance.module_completion.cso_enrichment" in filter_arg["$or"][0]
    assert "governance.module_failures.cso_enrichment.error_type" in filter_arg["$or"][0]


def test_continue_mode_isolates_terminal():
    """CONTINUE mode — TERMINAL papers are NOT selected. Branch 1's
    ``error_type: {$ne: "TERMINAL"}`` predicate excludes them. MongoDB
    returns empty cursor, yielding zero processing.
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    # Simulate: MongoDB filtered out TERMINAL papers → empty cursor
    paper_repo.find_projections.return_value = iter([])

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"execution_mode": "continue"},
        )

    # Verify zero processing — TERMINAL papers isolated
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0

    # Verify filter excludes TERMINAL
    filter_arg = paper_repo.find_projections.call_args.kwargs["query_filter"]
    assert filter_arg["$or"][0]["governance.module_failures.cso_enrichment.error_type"] == {"$ne": "TERMINAL"}
    # Verify Branch 1 requires module_completion exists AND is not True
    assert filter_arg["$or"][0]["governance.module_completion.cso_enrichment"] == {"$exists": True, "$ne": True}
    # But TERMINAL papers have module_completion=True → $ne:True fails
    # So TERMINAL papers fail both Branch 1 (module_completion is True → $ne:True fails)
    # and Branch 2 ($exists:False fails since module_completion exists)
    # → not selected. Correct.


# ═══════════════════════════════════════════════════════════════════════════════
# Edge Case Tests — §11.3
# ═══════════════════════════════════════════════════════════════════════════════


def test_cso_workflow_corpus_all_fields_null():
    """All core fields null (title, abstract, keywords) — _projected_papers
    handles gracefully, flow continues without crash. This covers the
    'abstract/keywords missing' edge cases from §11.3.
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    # Paper with all core fields null
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": None, "abstract": None, "keywords": None},
                "audit": {"job_id": "job_1"},
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    batch = {
        "domain_data": [{"paper_id": "paper_1", "blocks": {"semantics": {"cso_topics": [{"topic": "ML"}]}}}],
        "raw_responses": [SimpleNamespace(is_success=True)],
        "errors": [],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={},
        )

    # Flow completes without exception — null fields handled by _projected_papers
    assert result["processed_count"] == 1
    assert result["failed_count"] == 0


def test_cso_workflow_empty_cso_topics_marked_complete():
    """No topics found (semantics.cso_topics = []) — paper is marked as
    complete, not an error. An empty topic list is a valid CSO result.
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": []},
                "audit": {"job_id": "job_1"},
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    # Worker returns empty cso_topics list — no error
    batch = {
        "domain_data": [{"paper_id": "paper_1", "blocks": {"semantics": {"cso_topics": []}}}],
        "raw_responses": [SimpleNamespace(is_success=True)],
        "errors": [],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={},
        )

    assert result["processed_count"] == 1
    assert result["failed_count"] == 0

    # Verify paper was marked complete (module_completion=True)
    payload = paper_repo.bulk_patch_blocks.call_args.args[0]
    assert payload[0]["blocks"]["governance"]["module_completion.cso_enrichment"] is True


def test_cso_workflow_keyboard_interrupt_handling(caplog):
    """KeyboardInterrupt in errors[] is classified as TRANSIENT.
    Paper gets module_completion=False, error_type=TRANSIENT.
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    # Worker yields batch with KeyboardInterrupt error
    batch = {
        "domain_data": [],
        "raw_responses": [],
        "errors": [
            {
                "paper_id": "paper_1",
                "error": KeyboardInterrupt("User interrupt"),
                "error_code": "USER_INTERRUPT",
            },
        ],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch])
        with caplog.at_level("INFO", logger="skg_pipeline.app.workflows.stage2_secondary.cso_flow"):
            result = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={},
            )

    # KeyboardInterrupt → TRANSIENT at attempt 1
    assert result["processed_count"] == 0
    assert result["failed_count"] == 1

    payload = paper_repo.bulk_patch_blocks.call_args.args[0]
    gov = payload[0]["blocks"]["governance"]
    assert gov["module_completion.cso_enrichment"] is False  # TRANSIENT
    assert gov["module_failures.cso_enrichment.error_type"] == "TRANSIENT"
    assert gov["module_failures.cso_enrichment.error_code"] == "USER_INTERRUPT"

    # Verify log event
    events = [getattr(r, "event", None) for r in caplog.records]
    assert "stage2_cso_enrichment_paper_failed_transient" in events


@pytest.mark.parametrize(
    "exception_cls, match_text",
    [
        pytest.param(
            pymongo.errors.ConnectionFailure("MongoDB connection lost"),
            "MongoDB connection lost",
            id="E11-ConnectionFailure",
        ),
        pytest.param(
            pymongo.errors.OperationFailure("auth failed", code=13),
            "auth failed",
            id="E13-OperationFailure",
        ),
    ],
)
def test_cso_workflow_db_find_projections_failure(exception_cls, match_text):
    """MongoDB errors from find_projections (outside try/except) propagate
    directly from execute() — not caught or silenced.
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    # find_projections raises the database exception
    paper_repo.find_projections.side_effect = exception_cls

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with (
        patch(
            "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch",
        ),
        pytest.raises(type(exception_cls), match=match_text),
    ):
        workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={},
        )


def test_cso_workflow_db_bulk_write_failure(caplog):
    """MongoDB ConnectionFailure from bulk_patch_blocks (inside try/except)
    is caught, logged, and re-raised by execute().
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
            },
        ]
    )
    # bulk_patch_blocks raises when called
    paper_repo.bulk_patch_blocks.side_effect = pymongo.errors.ConnectionFailure(
        "connection lost during write"
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    batch = {
        "domain_data": [{"paper_id": "paper_1", "blocks": {"semantics": {"cso_topics": []}}}],
        "raw_responses": [SimpleNamespace(is_success=True)],
        "errors": [],
    }

    with (
        patch(
            "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch",
        ) as mock_process_batch,
        pytest.raises(pymongo.errors.ConnectionFailure, match="connection lost during write"),
    ):
        mock_process_batch.return_value = iter([batch])
        workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={},
        )

    # Verify the workflow_failed event was logged
    events = [getattr(r, "event", None) for r in caplog.records]
    assert "stage2_cso_enrichment_workflow_failed" in events


def test_cso_workflow_zero_workers_value_error():
    """workers: 0 in config causes ValueError propagation from execute().
    Worker raises ValueError (workers must be >= 1), execute re-raises.
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    # Simulate worker raising ValueError when workers=0
    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.side_effect = ValueError("workers must be >= 1, got 0")
        with pytest.raises(ValueError, match="workers must be >= 1, got 0"):
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"workers": 0},
            )


def test_cso_workflow_cross_module_completion_isolation():
    """Cross-module isolation: arxiv_enrichment writes module_completion
    key but cso_enrichment key absent — paper IS selected by Branch 2
    (legacy fallback) since cso_enrichment has no completion record.

    Trace table row: PESSM, arxiv_enrichment ran (wrote
    module_completion.arxiv_enrichment=True) but cso_enrichment key absent.
    Branch 2: $exists:False on module_completion.cso_enrichment + cso_topics
    $exists:False → selected.
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    # Paper has module_completion.arxiv_enrichment=True but NO cso_enrichment key
    paper_repo.find_projections.return_value = iter(
        [
            {
                "paper_id": "paper_1",
                "core": {"title": "T1", "abstract": "A1", "keywords": ["k1"]},
                "audit": {"job_id": "job_1"},
                "governance": {
                    "module_completion": {"arxiv_enrichment": True},
                },
            },
        ]
    )

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    batch = {
        "domain_data": [{"paper_id": "paper_1", "blocks": {"semantics": {"cso_topics": [{"topic": "NLP"}]}}}],
        "raw_responses": [SimpleNamespace(is_success=True)],
        "errors": [],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch])
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={},
        )

    # Paper was selected and processed (cso_enrichment isolation preserved)
    assert result["processed_count"] == 1
    assert result["failed_count"] == 0

    # Verify the patch only touches cso_enrichment keys — arxiv_enrichment untouched
    payload = paper_repo.bulk_patch_blocks.call_args.args[0]
    gov = payload[0]["blocks"]["governance"]
    assert "module_completion.cso_enrichment" in gov
    # Dot-notation safety: module_completion key is flat, not nested dict
    assert "module_completion" not in gov or not isinstance(gov.get("module_completion"), dict)


def test_cso_workflow_rollback_query_compatibility():
    """I7 rollback-query compatibility: REPROCESS query filter uses
    audit.job_id only — no field from MODULE_BLOCK_MAP appears in the
    predicate. This ensures rollback never results in paper starvation.

    MODULE_BLOCK_MAP[CSO_ENRICHMENT] = [
        "semantics.cso_topics",
        "semantics.raw_references.cso_enrichment",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ]
    """
    filter_result = CsoEnrichmentWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=ExecutionMode.REPROCESS,
    )

    # The filter must be exactly {"audit.job_id": "job_1"}
    assert filter_result == {"audit.job_id": "job_1"}

    # None of these MODULE_BLOCK_MAP fields appear in the filter
    block_map_fields = [
        "semantics.cso_topics",
        "semantics.raw_references.cso_enrichment",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ]
    for field in block_map_fields:
        assert field not in filter_result, (
            f"REPROCESS filter must not reference {field} (MODULE_BLOCK_MAP field)"
        )

    # Also verify at the execute level that REPROCESS uses job_id-only filter
    runtime_config = MagicMock()
    runtime_config.stages.enrich.cso_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "workers": 4,
        "enabled": True,
    }

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([])

    workflow = CsoEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.cso_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([])
        workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"execution_mode": "reprocess"},
        )

    # Execute-level verification: filter passed to find_projections is job_id-only
    filter_arg = paper_repo.find_projections.call_args.kwargs["query_filter"]
    assert filter_arg == {"audit.job_id": "job_1"}
    for field in block_map_fields:
        assert field not in filter_arg
