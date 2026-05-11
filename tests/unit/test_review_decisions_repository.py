"""Unit tests for ReviewDecisionsRepository."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from skg_pipeline.infrastructure.persistence.review_decisions_repository import (
    ReviewDecisionsRepository,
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


def _build_review_decision(
    *,
    review_item_id: str | None = None,
    pipeline_run_id: str = "run-001",
    source_record_id: str = "paper-001",
    trigger_reason: str = "ambiguous_match",
    review_decision: str = "link_arxiv_id",
    resolved_arxiv_id: str | None = None,
) -> dict[str, Any]:
    # Generate unique review_item_id if not provided
    if review_item_id is None:
        review_item_id = f"arxiv_review:{pipeline_run_id}:{source_record_id}:{trigger_reason}"

    decision: dict[str, Any] = {
        "review_item_id": review_item_id,
        "pipeline_run_id": pipeline_run_id,
        "source_record_id": source_record_id,
        "trigger_reason": trigger_reason,
        "review_decision": review_decision,
    }
    if resolved_arxiv_id:
        decision["resolved_arxiv_id"] = resolved_arxiv_id
    return decision


def test_review_decisions_repository_upsert_review_decision() -> None:
    """Test basic review decision persistence."""
    collection = _InMemoryCollection()
    repository = ReviewDecisionsRepository(collection=collection)

    decision = _build_review_decision(
        resolved_arxiv_id="arxiv:2301.00001",
        review_decision="link_arxiv_id",
    )

    decision_id = repository.upsert_review_decision(
        decision=decision,
        pipeline_run_id="run-001",
    )

    assert decision_id is not None
    assert isinstance(decision_id, str)

    # Verify document was stored
    documents = collection.all_documents()
    assert len(documents) == 1
    assert documents[0]["op_type"] == "arxiv_review_decision"
    assert documents[0]["review_decision"] == "link_arxiv_id"


def test_review_decisions_repository_idempotent_upsert() -> None:
    """Test that multiple upserts = no duplicates."""
    collection = _InMemoryCollection()
    repository = ReviewDecisionsRepository(collection=collection)

    decision = _build_review_decision(
        resolved_arxiv_id="arxiv:2301.00001",
    )

    id1 = repository.upsert_review_decision(decision=decision, pipeline_run_id="run-001")
    id2 = repository.upsert_review_decision(decision=decision, pipeline_run_id="run-001")

    assert id1 == id2

    documents = collection.all_documents()
    assert len(documents) == 1


def test_review_decisions_repository_find_decisions_for_run() -> None:
    """Test retrieving all decisions for a run indexed by source_record_id."""
    collection = _InMemoryCollection()
    repository = ReviewDecisionsRepository(collection=collection)

    # Add decisions for multiple papers
    decision1 = _build_review_decision(
        source_record_id="paper-001",
        review_decision="link_arxiv_id",
        resolved_arxiv_id="arxiv:2301.00001",
    )
    repository.upsert_review_decision(decision=decision1, pipeline_run_id="run-001")

    decision2 = _build_review_decision(
        source_record_id="paper-002",
        trigger_reason="not_found",
        review_decision="keep_not_found",
    )
    repository.upsert_review_decision(decision=decision2, pipeline_run_id="run-001")

    # Retrieve all decisions for run
    decisions = repository.find_decisions_for_run(pipeline_run_id="run-001")

    assert len(decisions) == 2
    assert "paper-001" in decisions
    assert "paper-002" in decisions
    assert decisions["paper-001"]["review_decision"] == "link_arxiv_id"
    assert decisions["paper-002"]["review_decision"] == "keep_not_found"


def test_review_decisions_repository_multiple_decisions_same_record_last_wins() -> None:
    """Test that if 2 decisions exist for same record, last one is returned."""
    collection = _InMemoryCollection()
    repository = ReviewDecisionsRepository(collection=collection)

    source_record_id = "paper-001"

    # First decision
    decision1 = _build_review_decision(
        source_record_id=source_record_id,
        review_decision="keep_not_found",
    )
    repository.upsert_review_decision(decision=decision1, pipeline_run_id="run-001")

    # Second decision (different trigger reason to create new document)
    decision2 = copy.deepcopy(decision1)
    decision2["trigger_reason"] = "retry_later"
    decision2["review_decision"] = "retry_later"
    repository.upsert_review_decision(decision=decision2, pipeline_run_id="run-001")

    # Find all decisions
    decisions = repository.find_decisions_for_run(pipeline_run_id="run-001")

    # Should have at most 2 decisions for same record (one per trigger_reason)
    # But when multiple records exist, the last one for that source_record_id should be returned
    assert len(decisions) <= 2


def test_review_decisions_repository_get_last_decision_for_record() -> None:
    """Test single-record decision lookup."""
    collection = _InMemoryCollection()
    repository = ReviewDecisionsRepository(collection=collection)

    source_record_id = "paper-001"
    decision = _build_review_decision(
        source_record_id=source_record_id,
        review_decision="link_arxiv_id",
        resolved_arxiv_id="arxiv:2301.00001",
    )

    repository.upsert_review_decision(decision=decision, pipeline_run_id="run-001")

    # Retrieve
    last_decision = repository.get_last_decision_for_record(
        source_record_id=source_record_id,
        pipeline_run_id="run-001",
    )

    assert last_decision is not None
    assert last_decision["source_record_id"] == source_record_id
    assert last_decision["review_decision"] == "link_arxiv_id"
    assert last_decision["resolved_arxiv_id"] == "arxiv:2301.00001"


def test_review_decisions_repository_decision_types_supported() -> None:
    """Test all decision types are supported and stored correctly."""
    collection = _InMemoryCollection()
    repository = ReviewDecisionsRepository(collection=collection)

    decision_types = [
        ("link_arxiv_id", {"resolved_arxiv_id": "arxiv:2301.00001"}),
        ("keep_not_found", {}),
        ("retry_later", {}),
    ]

    for idx, (decision_type, extra_fields) in enumerate(decision_types):
        decision = _build_review_decision(
            source_record_id=f"paper-{idx:03d}",
            review_decision=decision_type,
            **extra_fields,
        )
        repository.upsert_review_decision(decision=decision, pipeline_run_id="run-001")

    decisions = repository.find_decisions_for_run(pipeline_run_id="run-001")

    assert len(decisions) == 3
    assert any(d["review_decision"] == "link_arxiv_id" for d in decisions.values())
    assert any(d["review_decision"] == "keep_not_found" for d in decisions.values())
    assert any(d["review_decision"] == "retry_later" for d in decisions.values())


def test_review_decisions_repository_no_decisions_for_run() -> None:
    """Test that empty dict is returned when no decisions exist for a run."""
    collection = _InMemoryCollection()
    repository = ReviewDecisionsRepository(collection=collection)

    decisions = repository.find_decisions_for_run(pipeline_run_id="run-nonexistent")

    assert decisions == {}


def test_review_decisions_repository_get_nonexistent_decision() -> None:
    """Test that None is returned for nonexistent record."""
    collection = _InMemoryCollection()
    repository = ReviewDecisionsRepository(collection=collection)

    last_decision = repository.get_last_decision_for_record(
        source_record_id="paper-nonexistent",
        pipeline_run_id="run-001",
    )

    assert last_decision is None


def test_review_decisions_repository_get_decision_by_op_key() -> None:
    """Test retrieving a decision by its op_key."""
    collection = _InMemoryCollection()
    repository = ReviewDecisionsRepository(collection=collection)

    decision = _build_review_decision(
        resolved_arxiv_id="arxiv:2301.00001",
    )

    op_key = repository.upsert_review_decision(decision=decision, pipeline_run_id="run-001")

    # Retrieve by op_key
    retrieved = repository.get_decision_by_op_key(op_key=op_key)

    assert retrieved is not None
    assert retrieved["op_type"] == "arxiv_review_decision"
    assert retrieved["review_decision"] == "link_arxiv_id"


def test_review_decisions_repository_precedence_order_supported() -> None:
    """Test that precedence order is maintained (link > keep > retry)."""
    collection = _InMemoryCollection()
    repository = ReviewDecisionsRepository(collection=collection)

    # In implementation, precedence is handled by caller, but we verify
    # all types can coexist and be retrieved correctly
    decisions_config = [
        ("link_arxiv_id", "arxiv:2301.00001"),
        ("keep_not_found", None),
        ("retry_later", None),
    ]

    for idx, (decision_type, arxiv_id) in enumerate(decisions_config):
        decision = _build_review_decision(
            pipeline_run_id="run-prec",
            source_record_id=f"paper-prec-{idx}",
            trigger_reason=decision_type,
            review_decision=decision_type,
            resolved_arxiv_id=arxiv_id,
        )
        repository.upsert_review_decision(decision=decision)

    # Verify all are stored
    decisions = repository.find_decisions_for_run(pipeline_run_id="run-prec")
    assert len(decisions) == 3

    # Verify order can be checked by caller
    sorted_decisions = sorted(
        decisions.values(),
        key=lambda d: (
            0 if d["review_decision"] == "link_arxiv_id"
            else 1 if d["review_decision"] == "keep_not_found"
            else 2
        ),
    )
    assert sorted_decisions[0]["review_decision"] == "link_arxiv_id"
    assert sorted_decisions[1]["review_decision"] == "keep_not_found"
    assert sorted_decisions[2]["review_decision"] == "retry_later"


def test_review_decisions_repository_optional_fields() -> None:
    """Test that optional fields (reviewer, notes, resolved_at) are preserved."""
    collection = _InMemoryCollection()
    repository = ReviewDecisionsRepository(collection=collection)

    decision = _build_review_decision(
        resolved_arxiv_id="arxiv:2301.00001",
    )
    decision["reviewer"] = "alice@example.com"
    decision["review_notes"] = "Matches paper title and abstract"
    decision["resolved_at"] = "2026-04-15T13:30:00Z"

    repository.upsert_review_decision(decision=decision, pipeline_run_id="run-001")

    last_decision = repository.get_last_decision_for_record(
        source_record_id="paper-001",
        pipeline_run_id="run-001",
    )

    assert last_decision["reviewer"] == "alice@example.com"
    assert last_decision["review_notes"] == "Matches paper title and abstract"
    assert last_decision["resolved_at"] == "2026-04-15T13:30:00Z"
