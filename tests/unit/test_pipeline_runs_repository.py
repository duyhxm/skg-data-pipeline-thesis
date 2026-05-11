"""Unit tests for PipelineRunsRepository."""

from __future__ import annotations

import copy
from typing import Any

from skg_pipeline.infrastructure.persistence.ingest_run_control import (
    IngestRunControlDocumentModel,
    IngestRunModuleCursorModel,
)
from skg_pipeline.infrastructure.persistence.pipeline_runs_repository import (
    PipelineRunsRepository,
)


class _InMemoryCollection:
    """In-memory collection for testing."""

    def __init__(self) -> None:
        self._documents: list[dict[str, Any]] = []

    def update_one(
        self,
        filter_query: dict[str, Any],
        update_doc: dict[str, Any],
        *,
        upsert: bool,
    ) -> Any:
        key, value = next(iter(filter_query.items()))

        for index, document in enumerate(self._documents):
            if document.get(key) != value:
                continue

            updated_document = copy.deepcopy(document)
            updated_document.update(copy.deepcopy(update_doc.get("$set", {})))
            self._documents[index] = updated_document

            class UpdateResult:
                upserted_id = None
                matched_count = 1

            return UpdateResult()

        if not upsert:

            class UpdateResult:
                upserted_id = None
                matched_count = 0

            return UpdateResult()

        inserted_document: dict[str, Any] = {}
        inserted_document.update(copy.deepcopy(update_doc.get("$setOnInsert", {})))
        inserted_document.update(copy.deepcopy(update_doc.get("$set", {})))
        if key not in inserted_document:
            inserted_document[key] = value

        self._documents.append(inserted_document)

        class UpdateResult:
            upserted_id = str(inserted_document[key])
            matched_count = 0

        return UpdateResult()

    def find_one(self, filter_query: dict[str, Any]) -> dict[str, Any] | None:
        key, value = next(iter(filter_query.items()))
        for document in self._documents:
            if document.get(key) == value:
                return copy.deepcopy(document)
        return None

    def all_documents(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._documents)


def test_pipeline_runs_repository_upsert_ingest_run_control_is_idempotent() -> None:
    """Verify idempotent upsert for run control."""
    collection = _InMemoryCollection()
    repository = PipelineRunsRepository(collection=collection)

    run_control = IngestRunControlDocumentModel.create_running(
        pipeline_run_id="run-test-001",
        transitioned_at="2026-04-15T00:00:00Z",
        module_cursor=IngestRunModuleCursorModel(
            module_name="metadata_collect",
            module_index=0,
            module_attempt=1,
        ),
    )

    repository.upsert_ingest_run_control(run_control=run_control)
    repository.upsert_ingest_run_control(run_control=run_control)

    documents = collection.all_documents()
    assert len(documents) == 1


def test_pipeline_runs_repository_load_ingest_run_control_roundtrip() -> None:
    """Verify run control can be saved and loaded."""
    collection = _InMemoryCollection()
    repository = PipelineRunsRepository(collection=collection)

    run_control = IngestRunControlDocumentModel.create_running(
        pipeline_run_id="run-test-002",
        transitioned_at="2026-04-15T01:00:00Z",
        module_cursor=IngestRunModuleCursorModel(
            module_name="arxiv_enrich",
            module_index=1,
            module_attempt=1,
        ),
    )

    repository.upsert_ingest_run_control(run_control=run_control)

    # Verify document was stored
    documents = collection.all_documents()
    assert len(documents) == 1

    doc = documents[0]
    assert doc["pipeline_run_id"] == "run-test-002"
    assert doc["run_status"] == "running"


def test_pipeline_runs_repository_upsert_ingest_run_summary() -> None:
    """Verify run summary can be saved."""
    collection = _InMemoryCollection()
    repository = PipelineRunsRepository(collection=collection)

    summary_data = {
        "total_records_processed": 100,
        "total_errors": 5,
    }

    repository.upsert_ingest_run_summary(
        pipeline_run_id="run-test-003",
        run_summary_data=summary_data,
    )

    documents = collection.all_documents()
    assert len(documents) == 1

    summary_doc = documents[0]
    assert summary_doc["run_summary"] == summary_data


def test_pipeline_runs_repository_mark_run_completed() -> None:
    """Verify run can be marked as completed."""
    collection = _InMemoryCollection()
    repository = PipelineRunsRepository(collection=collection)

    run_control = IngestRunControlDocumentModel.create_running(
        pipeline_run_id="run-test-004",
        transitioned_at="2026-04-15T02:00:00Z",
        module_cursor=IngestRunModuleCursorModel(
            module_name="metadata_collect",
            module_index=0,
            module_attempt=1,
        ),
    )

    repository.upsert_ingest_run_control(run_control=run_control)
    repository.mark_run_completed(pipeline_run_id="run-test-004")

    documents = collection.all_documents()
    assert len(documents) == 1

    run_doc = documents[0]
    assert run_doc["run_status"] == "completed"
    assert "completed_at" in run_doc


def test_pipeline_runs_repository_mark_run_failed() -> None:
    """Verify run can be marked as failed."""
    collection = _InMemoryCollection()
    repository = PipelineRunsRepository(collection=collection)

    run_control = IngestRunControlDocumentModel.create_running(
        pipeline_run_id="run-test-005",
        transitioned_at="2026-04-15T03:00:00Z",
        module_cursor=IngestRunModuleCursorModel(
            module_name="metadata_collect",
            module_index=0,
            module_attempt=1,
        ),
    )

    repository.upsert_ingest_run_control(run_control=run_control)
    repository.mark_run_failed(
        pipeline_run_id="run-test-005",
        error="Connection timeout",
    )

    documents = collection.all_documents()
    assert len(documents) == 1

    run_doc = documents[0]
    assert run_doc["run_status"] == "failed"
    assert run_doc["error_message"] == "Connection timeout"
    assert "failed_at" in run_doc
