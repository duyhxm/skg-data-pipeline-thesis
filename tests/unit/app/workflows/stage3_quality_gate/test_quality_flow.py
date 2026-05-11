"""Tests for QualityGateWorkflow — PESSM v2.0 rewrite."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.stage3_quality_gate.quality_flow import QualityGateWorkflow


# ---------------------------------------------------------------------------
# _build_query_filter — PESSM-only (no legacy fallback)
# ---------------------------------------------------------------------------


def test_build_query_filter_run_selects_unprocessed_papers():
    """RUN mode produces PESSM-only filter with $ne: True on module_completion.

    Uses ``$ne: True`` which matches both absent key (fresh paper) and
    False (retry paper). No legacy ``governance.state`` dependency.
    """
    result = QualityGateWorkflow._build_query_filter(
        job_id="j1",
        execution_mode=ExecutionMode.RUN,
    )
    assert result["audit.job_id"] == "j1"
    assert "$or" not in result

    # Single flat filter: module_completion != True
    assert result["governance.module_completion.quality_gate"] == {"$ne": True}
    assert result["governance.module_failures.quality_gate.error_type"] == {"$ne": "TERMINAL"}
    assert "governance.state" not in result


def test_build_query_filter_continue_same_as_run():
    """CONTINUE mode produces same filter as RUN."""
    run_filter = QualityGateWorkflow._build_query_filter(
        job_id="j1", execution_mode=ExecutionMode.RUN,
    )
    cont_filter = QualityGateWorkflow._build_query_filter(
        job_id="j1", execution_mode=ExecutionMode.CONTINUE,
    )
    assert run_filter == cont_filter


def test_build_query_filter_reprocess_uses_job_scope_only():
    """REPROCESS mode produces job_id-only filter."""
    result = QualityGateWorkflow._build_query_filter(
        job_id="j1",
        execution_mode=ExecutionMode.REPROCESS,
    )
    assert result == {"audit.job_id": "j1"}


# ---------------------------------------------------------------------------
# _patch_control_plane
# ---------------------------------------------------------------------------


def test_patch_control_plane_passed():
    """Passing paper gets only module_completion.quality_gate=True."""
    patch = QualityGateWorkflow._patch_control_plane(
        paper_id="p1", status="passed",
    )
    assert patch == {"module_completion.quality_gate": True}


def test_patch_control_plane_failed():
    """Failing paper gets module_completion=True + module_failures block."""
    patch = QualityGateWorkflow._patch_control_plane(
        paper_id="p1",
        status="failed",
        issue_count=2,
        issue_rules=["INT_REQ_TITLE", "SCH_DOM_SUBMISSION_STATUS"],
    )
    assert patch["module_completion.quality_gate"] is True
    assert patch["module_failures.quality_gate.error_type"] == "TERMINAL"
    assert patch["module_failures.quality_gate.error_code"] == "QC_FAILED"
    assert "INT_REQ_TITLE" in patch["module_failures.quality_gate.message"]
    assert patch["module_failures.quality_gate.attempt_count"] == 1
    assert isinstance(patch["module_failures.quality_gate.failed_at"], datetime)


def test_patch_control_plane_failed_no_rules():
    """Failing paper without issue_rules still gets meaningful message."""
    patch = QualityGateWorkflow._patch_control_plane(
        paper_id="p1",
        status="failed",
        issue_count=3,
    )
    assert "3 ERROR-level" in patch["module_failures.quality_gate.message"]


def test_patch_control_plane_unknown_status_raises():
    """Unknown status raises ValueError."""
    import pytest
    with pytest.raises(ValueError, match="Unknown status"):
        QualityGateWorkflow._patch_control_plane(
            paper_id="p1", status="invalid",
        )


# ---------------------------------------------------------------------------
# execute — enabled=False guard
# ---------------------------------------------------------------------------


def test_execute_enabled_false_short_circuits():
    """enabled=False returns early with zero counts and no DB/worker calls."""
    runtime_config = MagicMock()
    runtime_config.stages.quality.stages.quality_gate.quality_assurance.model_dump.return_value = {
        "batch_size": 50,
        "enabled": False,
        "rules": {},
    }
    paper_repo = MagicMock()
    workflow = QualityGateWorkflow(runtime_config=runtime_config, paper_repo=paper_repo)

    # Test via CLI config (primary path — highest priority)
    with patch(
        "skg_pipeline.app.workflows.stage3_quality_gate.quality_flow.worker.process_batch"
    ) as mock_process_batch:
        result = workflow.execute(job_id="j1", run_id="r1", config={"enabled": False})

    mock_process_batch.assert_not_called()
    paper_repo.find_projections.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()
    assert result["processed_count"] == 0
    assert result["quarantined_count"] == 0
    assert result["passed_count"] == 0
    assert result["failed_count"] == 0


def test_execute_enabled_false_short_circuits_via_runtime_config():
    """enabled=False from YAML runtime config (fallback path) triggers skip."""
    runtime_config = MagicMock()
    runtime_config.stages.quality.stages.quality_gate.quality_assurance.model_dump.return_value = {
        "batch_size": 50,
        "rules": {},
    }
    runtime_config.stages.quality.stages.quality_gate.enabled = False
    paper_repo = MagicMock()
    workflow = QualityGateWorkflow(runtime_config=runtime_config, paper_repo=paper_repo)

    with patch(
        "skg_pipeline.app.workflows.stage3_quality_gate.quality_flow.worker.process_batch"
    ) as mock_process_batch:
        result = workflow.execute(job_id="j1", run_id="r1", config={})

    mock_process_batch.assert_not_called()
    paper_repo.find_projections.assert_not_called()
    assert result["processed_count"] == 0


# ---------------------------------------------------------------------------
# execute — empty corpus
# ---------------------------------------------------------------------------


def test_execute_empty_corpus():
    """No papers matching filter returns zero metrics without exception."""
    runtime_config = MagicMock()
    runtime_config.stages.quality.stages.quality_gate.quality_assurance.model_dump.return_value = {
        "batch_size": 50,
        "enabled": True,
        "rules": {},
    }
    paper_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([])
    workflow = QualityGateWorkflow(runtime_config=runtime_config, paper_repo=paper_repo)

    with patch(
        "skg_pipeline.app.workflows.stage3_quality_gate.quality_flow.worker.process_batch"
    ) as mock_process_batch:
        result = workflow.execute(job_id="j1", run_id="r1", config={})

    mock_process_batch.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()
    assert result["processed_count"] == 0
    assert result["passed_count"] == 0
    assert result["quarantined_count"] == 0
    assert result["failed_count"] == 0


# ---------------------------------------------------------------------------
# execute — happy path with PESSM control-plane writes
# ---------------------------------------------------------------------------


def test_execute_happy_path_with_control_plane():
    """Worker returns qc_passed; control-plane patches are attached correctly."""
    runtime_config = MagicMock()
    runtime_config.stages.quality.stages.quality_gate.quality_assurance.model_dump.return_value = {
        "batch_size": 50,
        "enabled": True,
        "rules": {},
    }
    paper_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([
        {"paper_id": "p1", "core": {"title": "T1"}, "governance": {}},
        {"paper_id": "p2", "core": {"title": "T2"}, "governance": {}},
        {"paper_id": "p3", "core": {"title": "T3"}, "governance": {}},
    ])
    workflow = QualityGateWorkflow(runtime_config=runtime_config, paper_repo=paper_repo)

    now = datetime.now(timezone.utc)
    worker_output = [
        {
            "paper_id": "p1",
            "qc_passed": True,
            "blocks": {
                "governance": {"qc_issues": [], "qc_checked_at": now},
                "audit": {"last_updated_at": now},
            },
        },
        {
            "paper_id": "p2",
            "qc_passed": False,
            "blocks": {
                "governance": {
                    "qc_issues": [
                        {"rule_id": "INT_REQ_TITLE", "severity": "ERROR", "message": "Missing title"},
                    ],
                    "qc_checked_at": now,
                },
                "audit": {"last_updated_at": now},
            },
        },
        {
            "paper_id": "p3",
            "qc_passed": True,
            "blocks": {
                "governance": {"qc_issues": [], "qc_checked_at": now},
                "audit": {"last_updated_at": now},
            },
        },
    ]

    with patch(
        "skg_pipeline.app.workflows.stage3_quality_gate.quality_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = worker_output
        result = workflow.execute(job_id="j1", run_id="r1", config={})

    # Verify result metrics
    assert result["processed_count"] == 3
    assert result["passed_count"] == 2
    assert result["quarantined_count"] == 1
    assert result["failed_count"] == 0  # PESSM: failed_count is always 0 for QG

    # Verify bulk_patch_blocks was called with control-plane patches attached
    paper_repo.bulk_patch_blocks.assert_called_once()
    patched_payloads = paper_repo.bulk_patch_blocks.call_args[0][0]
    assert len(patched_payloads) == 3

    # p1 (passed) — only module_completion
    p1_payload = next(p for p in patched_payloads if p["paper_id"] == "p1")
    assert p1_payload["blocks"]["governance"]["module_completion.quality_gate"] is True
    assert "module_failures" not in p1_payload["blocks"]["governance"]

    # p2 (failed) — module_completion + module_failures
    p2_payload = next(p for p in patched_payloads if p["paper_id"] == "p2")
    gov = p2_payload["blocks"]["governance"]
    assert gov["module_completion.quality_gate"] is True
    assert gov["module_failures.quality_gate.error_type"] == "TERMINAL"
    assert gov["module_failures.quality_gate.error_code"] == "QC_FAILED"

    # p3 (passed) — only module_completion
    p3_payload = next(p for p in patched_payloads if p["paper_id"] == "p3")
    assert p3_payload["blocks"]["governance"]["module_completion.quality_gate"] is True


# ---------------------------------------------------------------------------
# execute — legacy cleanup failure is non-fatal
# ---------------------------------------------------------------------------


def test_execute_legacy_cleanup_failure_logs_warning():
    """remove_blocks failure does NOT crash the workflow; WARNING is logged."""
    runtime_config = MagicMock()
    runtime_config.stages.quality.stages.quality_gate.quality_assurance.model_dump.return_value = {
        "batch_size": 50,
        "enabled": True,
        "rules": {},
    }
    paper_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([
        {"paper_id": "p1", "core": {"title": "T1"}, "governance": {}},
    ])
    # Make remove_blocks raise an exception
    paper_repo.remove_blocks.side_effect = RuntimeError("DB connection lost")

    workflow = QualityGateWorkflow(runtime_config=runtime_config, paper_repo=paper_repo)
    now = datetime.now(timezone.utc)
    worker_output = [
        {
            "paper_id": "p1",
            "qc_passed": True,
            "blocks": {
                "governance": {"qc_issues": [], "qc_checked_at": now},
                "audit": {"last_updated_at": now},
            },
        },
    ]

    with patch(
        "skg_pipeline.app.workflows.stage3_quality_gate.quality_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = worker_output
        # Should NOT raise — remove_blocks failure is non-fatal
        result = workflow.execute(job_id="j1", run_id="r1", config={})

    # Primary QC work is still done
    paper_repo.bulk_patch_blocks.assert_called_once()
    assert result["processed_count"] == 1
    assert result["passed_count"] == 1


# ---------------------------------------------------------------------------
# execute — RUN mode uses PESSM dual-read filter (projection fields check)
# ---------------------------------------------------------------------------


def test_execute_run_mode_projection_fields():
    """RUN mode produces correct PESSM dual-read filter and updated projection fields."""
    runtime_config = MagicMock()
    runtime_config.stages.quality.stages.quality_gate.quality_assurance.model_dump.return_value = {
        "batch_size": 50,
        "enabled": True,
        "rules": {},
    }
    paper_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([])
    workflow = QualityGateWorkflow(runtime_config=runtime_config, paper_repo=paper_repo)

    with patch(
        "skg_pipeline.app.workflows.stage3_quality_gate.quality_flow.worker.process_batch"
    ) as _:
        workflow.execute(job_id="j1", run_id="r1", config={})

    find_kwargs = paper_repo.find_projections.call_args.kwargs

    # Verify PESSM-only filter (no $or, no governance.state dependency)
    query_filter = find_kwargs["query_filter"]
    assert query_filter["audit.job_id"] == "j1"
    assert "$or" not in query_filter
    assert query_filter["governance.module_completion.quality_gate"] == {"$ne": True}
    assert query_filter["governance.module_failures.quality_gate.error_type"] == {"$ne": "TERMINAL"}
    assert "governance.state" not in query_filter

    # Verify updated projection fields include core.keywords and core.publication_year
    fields = find_kwargs["fields"]
    assert "core.keywords" in fields
    assert "core.publication_year" in fields
    assert "core.year" not in fields
    assert "core.title" in fields
    assert "core.abstract" in fields
    assert "core.authors" in fields
    assert "core.submission_status" in fields
    assert "audit.job_id" in fields
    assert "governance" in fields


# ---------------------------------------------------------------------------
# execute — REPROCESS mode uses job_id-only filter
# ---------------------------------------------------------------------------


def test_execute_reprocess_mode_filter():
    """REPROCESS mode uses job_id-only filter."""
    runtime_config = MagicMock()
    runtime_config.stages.quality.stages.quality_gate.quality_assurance.model_dump.return_value = {
        "batch_size": 50,
        "enabled": True,
        "rules": {},
    }
    paper_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([])
    workflow = QualityGateWorkflow(runtime_config=runtime_config, paper_repo=paper_repo)

    with patch(
        "skg_pipeline.app.workflows.stage3_quality_gate.quality_flow.worker.process_batch"
    ) as _:
        workflow.execute(
            job_id="j1",
            run_id="r1",
            config={"execution_mode": "reprocess"},
        )

    find_kwargs = paper_repo.find_projections.call_args.kwargs
    assert find_kwargs["query_filter"] == {"audit.job_id": "j1"}


# ---------------------------------------------------------------------------
# execute — config loading with nested quality_assurance override
# ---------------------------------------------------------------------------


def test_execute_config_merge_with_nested_override():
    """quality_assurance nested config override merges correctly."""
    runtime_config = MagicMock()
    runtime_config.stages.quality.stages.quality_gate.quality_assurance.model_dump.return_value = {
        "batch_size": 50,
        "enabled": True,
        "rules": {
            "INT_REQ_TITLE": {"enabled": True, "severity": "ERROR"},
            "INT_REQ_ABSTRACT": {"enabled": False, "severity": "WARNING"},
        },
    }
    paper_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [{"paper_id": "p1", "core": {}, "governance": {}}],
    )
    workflow = QualityGateWorkflow(runtime_config=runtime_config, paper_repo=paper_repo)

    with patch(
        "skg_pipeline.app.workflows.stage3_quality_gate.quality_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = []
        workflow.execute(
            job_id="j1",
            run_id="r_xyz",
            config={
                "quality_assurance": {
                    "batch_size": 7,
                    "rules": {"INT_REQ_ABSTRACT": {"enabled": True, "severity": "ERROR"}},
                },
            },
        )

    process_kwargs = mock_process_batch.call_args.kwargs
    assert process_kwargs["config"]["batch_size"] == 7
    assert process_kwargs["config"]["rules"]["INT_REQ_TITLE"] == {
        "enabled": True,
        "severity": "ERROR",
    }
    assert process_kwargs["config"]["rules"]["INT_REQ_ABSTRACT"] == {
        "enabled": True,
        "severity": "ERROR",
    }
    assert process_kwargs["config"]["run_id"] == "r_xyz"
