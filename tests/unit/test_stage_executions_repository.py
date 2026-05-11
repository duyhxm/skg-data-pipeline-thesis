"""Unit tests for StageExecutionsRepository."""

from __future__ import annotations

import copy
from typing import Any

from skg_pipeline.infrastructure.persistence.stage_executions_repository import (
    StageExecutionsRepository,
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

    def find(self, filter_query: dict[str, Any]) -> Any:
        """Find documents matching filter."""
        results = []
        for document in self._documents:
            match = True
            for key, value in filter_query.items():
                if document.get(key) != value:
                    match = False
                    break
            if match:
                results.append(copy.deepcopy(document))
        return results

    def find_one(self, filter_query: dict[str, Any]) -> dict[str, Any] | None:
        key, value = next(iter(filter_query.items()))
        for document in self._documents:
            if document.get(key) == value:
                return copy.deepcopy(document)
        return None

    def all_documents(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._documents)


def test_stage_executions_repository_upsert_is_idempotent() -> None:
    """Verify idempotent upsert for stage executions."""
    collection = _InMemoryCollection()
    repository = StageExecutionsRepository(collection=collection)

    repository.upsert(
        pipeline_run_id="run-001",
        stage_name="ingest",
        status="in_progress",
    )
    repository.upsert(
        pipeline_run_id="run-001",
        stage_name="ingest",
        status="in_progress",
    )

    documents = collection.all_documents()
    assert len(documents) == 1


def test_stage_executions_repository_load_roundtrip() -> None:
    """Verify stage execution can be saved and loaded."""
    collection = _InMemoryCollection()
    repository = StageExecutionsRepository(collection=collection)

    module_results = {"module_1": {"status": "completed", "records_count": 42}}

    repository.upsert(
        pipeline_run_id="run-002",
        stage_name="ingest",
        status="in_progress",
        module_results=module_results,
    )

    loaded = repository.load(
        pipeline_run_id="run-002",
        stage_name="ingest",
    )

    assert loaded is not None
    assert loaded["stage_name"] == "ingest"
    assert loaded["status"] == "in_progress"
    assert loaded["module_results"] == module_results


def test_stage_executions_repository_load_by_run() -> None:
    """Verify loading all stage executions for a run."""
    collection = _InMemoryCollection()
    repository = StageExecutionsRepository(collection=collection)

    repository.upsert(
        pipeline_run_id="run-003",
        stage_name="ingest",
        status="completed",
    )
    repository.upsert(
        pipeline_run_id="run-003",
        stage_name="quality_control",
        status="in_progress",
    )
    repository.upsert(
        pipeline_run_id="run-004",  # Different run
        stage_name="ingest",
        status="completed",
    )

    results = repository.load_by_run(pipeline_run_id="run-003")

    assert len(results) == 2
    stage_names = {r["stage_name"] for r in results}
    assert stage_names == {"ingest", "quality_control"}


def test_stage_executions_repository_mark_stage_completed() -> None:
    """Verify marking stage as completed."""
    collection = _InMemoryCollection()
    repository = StageExecutionsRepository(collection=collection)

    repository.upsert(
        pipeline_run_id="run-005",
        stage_name="ingest",
        status="in_progress",
    )

    new_results = {"final_count": 100}
    repository.mark_stage_completed(
        pipeline_run_id="run-005",
        stage_name="ingest",
        module_results=new_results,
    )

    loaded = repository.load(
        pipeline_run_id="run-005",
        stage_name="ingest",
    )

    assert loaded["status"] == "completed"
    assert loaded["module_results"] == new_results
    assert "completed_at" in loaded


def test_stage_executions_repository_mark_stage_failed() -> None:
    """Verify marking stage as failed."""
    collection = _InMemoryCollection()
    repository = StageExecutionsRepository(collection=collection)

    repository.upsert(
        pipeline_run_id="run-006",
        stage_name="ingest",
        status="in_progress",
    )

    repository.mark_stage_failed(
        pipeline_run_id="run-006",
        stage_name="ingest",
        error="Database connection lost",
    )

    loaded = repository.load(
        pipeline_run_id="run-006",
        stage_name="ingest",
    )

    assert loaded["status"] == "failed"
    assert loaded["error_message"] == "Database connection lost"
    assert "failed_at" in loaded
