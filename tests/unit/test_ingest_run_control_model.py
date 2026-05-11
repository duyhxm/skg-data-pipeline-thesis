from __future__ import annotations

import pytest

from skg_pipeline.infrastructure.persistence.ingest_run_control import (
    IngestRunControlDocumentModel,
    IngestRunErrorSnapshotModel,
    IngestRunModuleCursorModel,
)


def _cursor(*, module_name: str, module_index: int) -> IngestRunModuleCursorModel:
    return IngestRunModuleCursorModel(
        module_name=module_name,
        module_index=module_index,
        module_attempt=1,
    )


def _error(*, message: str, module_name: str) -> IngestRunErrorSnapshotModel:
    return IngestRunErrorSnapshotModel(
        error_message=message,
        error_type="RuntimeError",
        module_name=module_name,
        occurred_at="2026-04-12T00:00:30Z",
    )


def test_run_control_valid_lifecycle_transitions_are_deterministic() -> None:
    running = IngestRunControlDocumentModel.create_running(
        pipeline_run_id="run-ctrl-001",
        transitioned_at="2026-04-12T00:00:00Z",
        module_cursor=_cursor(module_name="metadata_collect", module_index=0),
    )
    failed = running.transition_to(
        next_status="failed",
        transitioned_at="2026-04-12T00:00:30Z",
        module_cursor=_cursor(module_name="metadata_collect", module_index=0),
        last_error=_error(message="connector timeout", module_name="metadata_collect"),
    )
    resumed = failed.transition_to(
        next_status="resumed",
        transitioned_at="2026-04-12T00:01:00Z",
        module_cursor=_cursor(module_name="metadata_collect", module_index=0),
    )
    completed = resumed.transition_to(
        next_status="completed",
        transitioned_at="2026-04-12T00:02:00Z",
        module_cursor=_cursor(module_name="arxiv_enrich", module_index=1),
    )

    assert completed.run_status == "completed"
    assert completed.updated_at == "2026-04-12T00:02:00Z"
    assert [item.to_status for item in completed.transition_history] == [
        "running",
        "failed",
        "resumed",
        "completed",
    ]


def test_run_control_invalid_transition_from_running_fails_with_stable_error() -> None:
    running = IngestRunControlDocumentModel.create_running(
        pipeline_run_id="run-ctrl-002",
        transitioned_at="2026-04-12T00:00:00Z",
        module_cursor=_cursor(module_name="metadata_collect", module_index=0),
    )

    with pytest.raises(
        ValueError,
        match=(
            "^Invalid ingest run status transition: running -> resumed\\. "
            "Allowed: completed, failed\\.$"
        ),
    ):
        running.transition_to(
            next_status="resumed",
            transitioned_at="2026-04-12T00:00:10Z",
            module_cursor=_cursor(module_name="metadata_collect", module_index=0),
        )


def test_run_control_invalid_transition_from_completed_fails_with_stable_error() -> (
    None
):
    running = IngestRunControlDocumentModel.create_running(
        pipeline_run_id="run-ctrl-003",
        transitioned_at="2026-04-12T00:00:00Z",
        module_cursor=_cursor(module_name="metadata_collect", module_index=0),
    )
    completed = running.transition_to(
        next_status="completed",
        transitioned_at="2026-04-12T00:00:10Z",
        module_cursor=_cursor(module_name="arxiv_enrich", module_index=1),
    )

    with pytest.raises(
        ValueError,
        match=(
            "^Invalid ingest run status transition: completed -> running\\. "
            "Allowed: <terminal>\\.$"
        ),
    ):
        completed.transition_to(
            next_status="running",
            transitioned_at="2026-04-12T00:00:20Z",
            module_cursor=_cursor(module_name="metadata_collect", module_index=0),
        )


def test_run_control_serialization_includes_op_type_and_op_key_shape() -> None:
    running = IngestRunControlDocumentModel.create_running(
        pipeline_run_id="run-ctrl-004",
        transitioned_at="2026-04-12T00:00:00Z",
        module_cursor=_cursor(module_name="metadata_collect", module_index=0),
    )
    failed = running.transition_to(
        next_status="failed",
        transitioned_at="2026-04-12T00:00:10Z",
        module_cursor=_cursor(module_name="metadata_collect", module_index=0),
        last_error=_error(
            message="request quota exhausted", module_name="metadata_collect"
        ),
    )

    document = failed.to_pipeline_ops_document()

    assert document["op_type"] == "ingest_run_control"
    assert document["op_key"] == "ingest:run_control:run-ctrl-004"
    assert document["pipeline_run_id"] == "run-ctrl-004"
    assert document["run_status"] == "failed"
    assert document["module_cursor"] == {
        "module_name": "metadata_collect",
        "module_index": 0,
        "module_attempt": 1,
    }

    last_transition = document["last_transition"]
    assert isinstance(last_transition, dict)
    assert last_transition["from_status"] == "running"
    assert last_transition["to_status"] == "failed"
    assert last_transition["transitioned_at"] == "2026-04-12T00:00:10Z"

    last_error = document["last_error"]
    assert isinstance(last_error, dict)
    assert last_error["error_message"] == "request quota exhausted"
    assert last_error["module_name"] == "metadata_collect"
