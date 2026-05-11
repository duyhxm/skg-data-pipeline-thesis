"""Unit tests for CheckpointRepository."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from skg_pipeline.infrastructure.persistence.checkpoint_repository import (
    CheckpointRepository,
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

    def all_documents(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._documents)


def _build_source_request() -> dict[str, Any]:
    return {
        "source": "arxiv",
        "query": "quantum computing",
        "limit": 100,
    }


def _build_test_records(count: int = 5) -> list[dict[str, Any]]:
    return [
        {
            "record_id": f"arxiv:{i:06d}",
            "title": f"Paper {i}",
            "abstract": "Abstract text",
        }
        for i in range(count)
    ]


def _build_test_raw_responses(count: int = 5) -> list[dict[str, Any]]:
    return [
        {
            "response_id": f"resp:{i:06d}",
            "status": 200,
            "data": {"count": 1},
        }
        for i in range(count)
    ]


def test_checkpoint_repository_save_and_load_basic() -> None:
    """Test basic checkpoint persistence and loading."""
    collection = _InMemoryCollection()
    repository = CheckpointRepository(collection=collection)

    pipeline_run_id = "run-test-001"
    source_request = _build_source_request()
    records = _build_test_records(5)
    raw_responses = _build_test_raw_responses(5)

    repository.save_metadata_collect_checkpoint(
        pipeline_run_id=pipeline_run_id,
        source_request=source_request,
        records=records,
        raw_responses=raw_responses,
    )

    loaded = repository.load_checkpoint(
        pipeline_run_id=pipeline_run_id,
        source_request=source_request,
    )

    assert loaded is not None
    assert loaded["records"] == records
    assert loaded["raw_responses"] == raw_responses


def test_checkpoint_repository_chunking_large_payload() -> None:
    """Test checkpoint chunking for large payloads."""
    collection = _InMemoryCollection()
    repository = CheckpointRepository(collection=collection)

    pipeline_run_id = "run-test-002"
    source_request = _build_source_request()

    # Create large records that will exceed chunk size
    large_records = [
        {
            "record_id": f"arxiv:{i:06d}",
            "title": f"Paper {i}",
            "abstract": "x" * 100000,  # Large abstract
        }
        for i in range(50)
    ]
    large_raw_responses = [
        {
            "response_id": f"resp:{i:06d}",
            "status": 200,
            "data": {"content": "y" * 100000},
        }
        for i in range(50)
    ]

    repository.save_metadata_collect_checkpoint(
        pipeline_run_id=pipeline_run_id,
        source_request=source_request,
        records=large_records,
        raw_responses=large_raw_responses,
    )

    # Verify chunks were created
    documents = collection.all_documents()
    chunk_docs = [d for d in documents if d.get("op_type") == "metadata_collect_checkpoint_chunk"]
    assert len(chunk_docs) > 0, "Should have created chunks"

    # Verify main document tracks chunk counts
    main_docs = [d for d in documents if d.get("op_type") == "metadata_collect_checkpoint"]
    assert len(main_docs) == 1
    assert main_docs[0]["records_chunk_count"] > 0
    assert main_docs[0]["raw_responses_chunk_count"] > 0


def test_checkpoint_repository_reassembly_from_chunks() -> None:
    """Test checkpoint reassembly from chunks."""
    collection = _InMemoryCollection()
    repository = CheckpointRepository(collection=collection)

    pipeline_run_id = "run-test-003"
    source_request = _build_source_request()

    # Create large payload
    large_records = [
        {
            "record_id": f"arxiv:{i:06d}",
            "title": f"Paper {i}",
            "abstract": "x" * 100000,
        }
        for i in range(50)
    ]
    large_raw_responses = [
        {
            "response_id": f"resp:{i:06d}",
            "status": 200,
            "data": {"content": "y" * 100000},
        }
        for i in range(50)
    ]

    repository.save_metadata_collect_checkpoint(
        pipeline_run_id=pipeline_run_id,
        source_request=source_request,
        records=large_records,
        raw_responses=large_raw_responses,
    )

    # Load and verify reassembly
    loaded = repository.load_checkpoint(
        pipeline_run_id=pipeline_run_id,
        source_request=source_request,
    )

    assert loaded is not None
    assert len(loaded["records"]) == len(large_records)
    assert len(loaded["raw_responses"]) == len(large_raw_responses)

    # Verify content matches
    for i, record in enumerate(loaded["records"]):
        assert record["record_id"] == large_records[i]["record_id"]
        assert record["abstract"] == large_records[i]["abstract"]


def test_checkpoint_repository_validate_resume_matching_fingerprint() -> None:
    """Test resume validation with matching fingerprint."""
    collection = _InMemoryCollection()
    repository = CheckpointRepository(collection=collection)

    pipeline_run_id = "run-test-004"
    source_request = _build_source_request()
    records = _build_test_records(5)
    raw_responses = _build_test_raw_responses(5)

    # Save with source_fingerprint
    fingerprint = "test-fingerprint-001"
    repository.save_metadata_collect_checkpoint(
        pipeline_run_id=pipeline_run_id,
        source_request=source_request,
        records=records,
        raw_responses=raw_responses,
        source_fingerprint=fingerprint,
    )

    # Load and validate with matching fingerprint
    loaded = repository.load_checkpoint(
        pipeline_run_id=pipeline_run_id,
        source_request=source_request,
    )

    assert loaded is not None
    is_valid = repository.validate_resume_checkpoint(
        checkpoint_state=loaded,
        current_source_fingerprint=fingerprint,
    )
    assert is_valid is True


def test_checkpoint_repository_validate_resume_mismatched_fingerprint() -> None:
    """Test resume validation with mismatched fingerprint."""
    collection = _InMemoryCollection()
    repository = CheckpointRepository(collection=collection)

    pipeline_run_id = "run-test-005"
    source_request = _build_source_request()
    records = _build_test_records(5)
    raw_responses = _build_test_raw_responses(5)

    # Save with source_fingerprint
    fingerprint = "test-fingerprint-001"
    repository.save_metadata_collect_checkpoint(
        pipeline_run_id=pipeline_run_id,
        source_request=source_request,
        records=records,
        raw_responses=raw_responses,
        source_fingerprint=fingerprint,
    )

    # Load and validate with different fingerprint
    loaded = repository.load_checkpoint(
        pipeline_run_id=pipeline_run_id,
        source_request=source_request,
    )

    assert loaded is not None
    is_valid = repository.validate_resume_checkpoint(
        checkpoint_state=loaded,
        current_source_fingerprint="different-fingerprint",
    )
    assert is_valid is False


def test_checkpoint_repository_idempotent_save() -> None:
    """Test that multiple saves with same run_id = no duplicates."""
    collection = _InMemoryCollection()
    repository = CheckpointRepository(collection=collection)

    pipeline_run_id = "run-test-006"
    source_request = _build_source_request()
    records = _build_test_records(5)
    raw_responses = _build_test_raw_responses(5)

    # Save twice
    repository.save_metadata_collect_checkpoint(
        pipeline_run_id=pipeline_run_id,
        source_request=source_request,
        records=records,
        raw_responses=raw_responses,
    )

    repository.save_metadata_collect_checkpoint(
        pipeline_run_id=pipeline_run_id,
        source_request=source_request,
        records=records,
        raw_responses=raw_responses,
    )

    # Verify only one main checkpoint document
    documents = collection.all_documents()
    main_docs = [d for d in documents if d.get("op_type") == "metadata_collect_checkpoint"]
    assert len(main_docs) == 1


def test_checkpoint_repository_load_nonexistent() -> None:
    """Test that loading nonexistent checkpoint returns None."""
    collection = _InMemoryCollection()
    repository = CheckpointRepository(collection=collection)

    pipeline_run_id = "run-nonexistent"
    source_request = _build_source_request()

    loaded = repository.load_checkpoint(
        pipeline_run_id=pipeline_run_id,
        source_request=source_request,
    )

    assert loaded is None


def test_checkpoint_repository_save_load_scheduler_checkpoint() -> None:
    """Test ArXiv scheduler checkpoint persistence."""
    collection = _InMemoryCollection()
    repository = CheckpointRepository(collection=collection)

    pipeline_run_id = "run-scheduler-001"
    scheduler_state = {
        "queue": ["arxiv:2301.00001", "arxiv:2301.00002"],
        "attempt_counts": {"arxiv:2301.00001": 2},
    }

    repository.save_arxiv_scheduler_checkpoint(
        pipeline_run_id=pipeline_run_id,
        scheduler_state=scheduler_state,
    )

    loaded = repository.load_arxiv_scheduler_checkpoint(
        pipeline_run_id=pipeline_run_id,
    )

    assert loaded is not None
    assert loaded["queue"] == scheduler_state["queue"]
    assert loaded["attempt_counts"] == scheduler_state["attempt_counts"]


def test_checkpoint_repository_load_nonexistent_scheduler_checkpoint() -> None:
    """Test that loading nonexistent scheduler checkpoint returns None."""
    collection = _InMemoryCollection()
    repository = CheckpointRepository(collection=collection)

    pipeline_run_id = "run-scheduler-nonexistent"

    loaded = repository.load_arxiv_scheduler_checkpoint(
        pipeline_run_id=pipeline_run_id,
    )

    assert loaded is None


def test_checkpoint_repository_scheduler_checkpoint_idempotent() -> None:
    """Test scheduler checkpoint idempotency."""
    collection = _InMemoryCollection()
    repository = CheckpointRepository(collection=collection)

    pipeline_run_id = "run-scheduler-002"
    scheduler_state = {
        "queue": ["arxiv:2301.00001"],
        "attempt_counts": {"arxiv:2301.00001": 1},
    }

    repository.save_arxiv_scheduler_checkpoint(
        pipeline_run_id=pipeline_run_id,
        scheduler_state=scheduler_state,
    )

    repository.save_arxiv_scheduler_checkpoint(
        pipeline_run_id=pipeline_run_id,
        scheduler_state=scheduler_state,
    )

    documents = collection.all_documents()
    scheduler_docs = [
        d
        for d in documents
        if d.get("op_type") == "arxiv_enrich_scheduler_checkpoint"
    ]
    assert len(scheduler_docs) == 1
