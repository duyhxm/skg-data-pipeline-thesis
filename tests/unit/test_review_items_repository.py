"""Unit tests for ReviewItemsRepository."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from skg_pipeline.infrastructure.persistence.review_items_repository import (
    ReviewItemsRepository,
)


@dataclass
class _UpdateResult:
    matched_count: int
    upserted_id: str | None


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
    ) -> _UpdateResult:
        key, value = next(iter(filter_query.items()))

        for index, document in enumerate(self._documents):
            if document.get(key) != value:
                continue

            updated_document = copy.deepcopy(document)
            updated_document.update(copy.deepcopy(update_doc.get("$set", {})))
            self._documents[index] = updated_document
            return _UpdateResult(matched_count=1, upserted_id=None)

        if not upsert:
            return _UpdateResult(matched_count=0, upserted_id=None)

        inserted_document: dict[str, Any] = {}
        inserted_document.update(copy.deepcopy(update_doc.get("$setOnInsert", {})))
        inserted_document.update(copy.deepcopy(update_doc.get("$set", {})))
        if key not in inserted_document:
            inserted_document[key] = value

        self._documents.append(inserted_document)
        return _UpdateResult(matched_count=0, upserted_id=str(inserted_document[key]))

    def find_one(self, filter_query: dict[str, Any]) -> dict[str, Any] | None:
        key, value = next(iter(filter_query.items()))
        for document in self._documents:
            if document.get(key) == value:
                return copy.deepcopy(document)
        return None

    def find(self, filter_query: dict[str, Any]) -> list[dict[str, Any]]:
        """Find all documents matching the filter."""
        results = []
        for document in self._documents:
            if all(document.get(k) == v for k, v in filter_query.items()):
                results.append(copy.deepcopy(document))
        return results

    def all_documents(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._documents)


def _build_review_item(
    *,
    review_item_id: str = "arxiv_review:run-001:paper-001:ambiguous_match",
    pipeline_run_id: str = "run-001",
    source_record_id: str = "paper-001",
    trigger_reason: str = "ambiguous_match",
    review_status: str = "pending",
    created_at: str = "2026-04-15T00:00:00Z",
) -> dict[str, Any]:
    return {
        "review_item_id": review_item_id,
        "pipeline_run_id": pipeline_run_id,
        "source_record_id": source_record_id,
        "trigger_reason": trigger_reason,
        "match_status": "ambiguous",
        "match_score": 0.89,
        "candidate_snapshot": {
            "candidate_count": 2,
        },
        "raw_response_ref": "raw:001",
        "review_status": review_status,
        "created_at": created_at,
    }


def test_review_items_repository_upsert_review_item() -> None:
    """Test basic review item persistence."""
    collection = _InMemoryCollection()
    repository = ReviewItemsRepository(collection=collection)

    review_item = _build_review_item()

    review_item_id = repository.upsert_review_item(
        review_item=review_item,
        pipeline_run_id="run-001",
    )

    assert review_item_id == review_item["review_item_id"]

    # Verify document was stored
    documents = collection.all_documents()
    assert len(documents) == 1
    assert documents[0]["op_type"] == "arxiv_review_item"
    assert documents[0]["review_item_id"] == review_item_id


def test_review_items_repository_idempotent_upsert() -> None:
    """Test that multiple upserts with same item_id = no duplicates."""
    collection = _InMemoryCollection()
    repository = ReviewItemsRepository(collection=collection)

    review_item = _build_review_item()

    repository.upsert_review_item(
        review_item=review_item,
        pipeline_run_id="run-001",
    )

    repository.upsert_review_item(
        review_item=review_item,
        pipeline_run_id="run-001",
    )

    documents = collection.all_documents()
    assert len(documents) == 1


def test_review_items_repository_find_pending_review_items() -> None:
    """Test finding pending review items by status."""
    collection = _InMemoryCollection()
    repository = ReviewItemsRepository(collection=collection)

    # Add pending item
    pending_item = _build_review_item(
        review_item_id="arxiv_review:run-001:paper-001:ambiguous",
        review_status="pending",
    )
    repository.upsert_review_item(review_item=pending_item, pipeline_run_id="run-001")

    # Add reviewed item
    reviewed_item = _build_review_item(
        review_item_id="arxiv_review:run-001:paper-002:error",
        source_record_id="paper-002",
        trigger_reason="error",
        review_status="reviewed",
    )
    repository.upsert_review_item(review_item=reviewed_item, pipeline_run_id="run-001")

    # Find pending items
    pending = repository.find_pending_review_items(pipeline_run_id="run-001")

    assert len(pending) == 1
    assert pending[0]["review_item_id"] == pending_item["review_item_id"]
    assert pending[0]["review_status"] == "pending"


def test_review_items_repository_find_pending_respects_limit() -> None:
    """Test that find_pending_review_items respects limit parameter."""
    collection = _InMemoryCollection()
    repository = ReviewItemsRepository(collection=collection)

    # Add 10 pending items
    for i in range(10):
        item = _build_review_item(
            review_item_id=f"arxiv_review:run-001:paper-{i:03d}:ambiguous",
            source_record_id=f"paper-{i:03d}",
            review_status="pending",
        )
        repository.upsert_review_item(review_item=item, pipeline_run_id="run-001")

    # Query with limit
    pending = repository.find_pending_review_items(
        pipeline_run_id="run-001",
        limit=5,
    )

    assert len(pending) == 5


def test_review_items_repository_mark_review_completed() -> None:
    """Test updating review item status."""
    collection = _InMemoryCollection()
    repository = ReviewItemsRepository(collection=collection)

    review_item = _build_review_item(
        review_item_id="arxiv_review:run-001:paper-001:ambiguous",
        review_status="pending",
    )
    review_item_id = repository.upsert_review_item(
        review_item=review_item,
        pipeline_run_id="run-001",
    )

    # Mark as reviewed
    repository.mark_review_completed(
        review_item_id=review_item_id,
        status="reviewed",
    )

    # Verify status updated
    updated_item = repository.get_review_item_by_id(review_item_id=review_item_id)
    assert updated_item is not None
    assert updated_item["review_status"] == "reviewed"


def test_review_items_repository_deterministic_review_item_id() -> None:
    """Test that same source_record_id + review_type generates same ID."""
    collection = _InMemoryCollection()
    repository = ReviewItemsRepository(collection=collection)

    # Create item without explicit review_item_id (will be generated)
    item1 = {
        "pipeline_run_id": "run-001",
        "source_record_id": "paper-001",
        "trigger_reason": "ambiguous_match",
        "match_status": "ambiguous",
        "match_score": 0.89,
        "candidate_snapshot": {},
        "review_status": "pending",
        "created_at": "2026-04-15T00:00:00Z",
    }

    id1 = repository.upsert_review_item(review_item=item1, pipeline_run_id="run-001")

    # Create same item again (without review_item_id, will be auto-generated)
    item2 = copy.deepcopy(item1)
    id2 = repository.upsert_review_item(review_item=item2, pipeline_run_id="run-001")

    # Should have same deterministic ID
    assert id1 == id2

    # Should still have only one document
    documents = collection.all_documents()
    assert len(documents) == 1


def test_review_items_repository_timestamps() -> None:
    """Test that created_at and default timestamps are preserved."""
    collection = _InMemoryCollection()
    repository = ReviewItemsRepository(collection=collection)

    created_at = "2026-04-15T12:30:45Z"
    review_item = _build_review_item(created_at=created_at)

    repository.upsert_review_item(review_item=review_item)

    documents = collection.all_documents()
    assert documents[0]["created_at"] == created_at


def test_review_items_repository_get_review_item_by_id() -> None:
    """Test retrieving a review item by its ID."""
    collection = _InMemoryCollection()
    repository = ReviewItemsRepository(collection=collection)

    review_item = _build_review_item()
    review_item_id = repository.upsert_review_item(review_item=review_item)

    # Retrieve by ID
    retrieved = repository.get_review_item_by_id(review_item_id=review_item_id)

    assert retrieved is not None
    assert retrieved["review_item_id"] == review_item_id
    assert retrieved["source_record_id"] == review_item["source_record_id"]


def test_review_items_repository_get_nonexistent_review_item() -> None:
    """Test retrieving a nonexistent review item returns None."""
    collection = _InMemoryCollection()
    repository = ReviewItemsRepository(collection=collection)

    retrieved = repository.get_review_item_by_id(
        review_item_id="arxiv_review:nonexistent:paper:unknown"
    )

    assert retrieved is None


def test_review_items_repository_optional_fields() -> None:
    """Test that optional fields are preserved if present."""
    collection = _InMemoryCollection()
    repository = ReviewItemsRepository(collection=collection)

    review_item = _build_review_item()
    review_item["resolved_arxiv_id"] = "arxiv:2301.00001"
    review_item["reviewer"] = "alice@example.com"
    review_item["review_notes"] = "Looks good"
    review_item["resolved_at"] = "2026-04-15T13:00:00Z"

    repository.upsert_review_item(review_item=review_item)

    documents = collection.all_documents()
    doc = documents[0]

    assert doc["resolved_arxiv_id"] == "arxiv:2301.00001"
    assert doc["reviewer"] == "alice@example.com"
    assert doc["review_notes"] == "Looks good"
    assert doc["resolved_at"] == "2026-04-15T13:00:00Z"
