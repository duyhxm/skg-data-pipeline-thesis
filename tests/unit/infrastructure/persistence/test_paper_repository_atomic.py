"""Unit tests for PaperRepository.remove_blocks_atomic.

Tests verify:
  - remove_blocks_atomic calls update_many with correct $unset payload
  - Only specified blocks are removed, other fields preserved
  - Filtering by audit.job_id works correctly
  - Fallback on transaction-unsupported MongoDB (mongomock)
"""

import logging

import mongomock

from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository


def test_remove_blocks_atomic_unsets_correct_fields():
    """Verify remove_blocks_atomic removes specified blocks and preserves others."""
    collection = mongomock.MongoClient().db.collection
    repo = PaperRepository(collection)

    # Insert test docs
    collection.insert_many([
        {
            "audit": {"job_id": "job_1"},
            "semantics": {"cso_topics": ["ml"]},
            "core": {"title": "Paper 1"},
        },
        {
            "audit": {"job_id": "job_1"},
            "semantics": {"cso_topics": ["nlp"]},
            "core": {"title": "Paper 2"},
        },
        {
            "audit": {"job_id": "job_2"},
            "semantics": {"cso_topics": ["cv"]},
            "core": {"title": "Paper 3"},
        },
    ])

    result = repo.remove_blocks_atomic(
        job_id="job_1",
        block_names=["semantics.cso_topics"],
        stage_name="cso_enrichment",
    )

    assert result == 2

    # Verify blocks were removed for job_1 papers
    job_1_papers = list(collection.find({"audit.job_id": "job_1"}))
    assert all("cso_topics" not in doc.get("semantics", {}) for doc in job_1_papers)

    # Verify other blocks preserved for job_1 papers
    assert all(doc["core"]["title"] for doc in job_1_papers)

    # Verify job_2 paper untouched
    job_2_paper = collection.find_one({"audit.job_id": "job_2"})
    assert "cso_topics" in job_2_paper["semantics"]


def test_remove_blocks_atomic_preserves_other_fields():
    """Verify that only specified blocks are removed, other fields preserved."""
    collection = mongomock.MongoClient().db.collection
    repo = PaperRepository(collection)

    collection.insert_one({
        "audit": {"job_id": "job_1"},
        "core": {"title": "Test Paper", "abstract": "Test abstract"},
        "semantics": {"cso_topics": ["ml"], "entities": ["entity1"]},
        "artifacts": {"pdf_path": "/path/to/pdf"},
    })

    repo.remove_blocks_atomic(
        job_id="job_1",
        block_names=["semantics.cso_topics", "artifacts.pdf_path"],
        stage_name="test",
    )

    doc = collection.find_one({"audit.job_id": "job_1"})
    # Core block preserved
    assert doc["core"]["title"] == "Test Paper"
    assert doc["core"]["abstract"] == "Test abstract"
    # semantics.cso_topics removed
    assert "cso_topics" not in doc["semantics"]
    # semantics.entities preserved
    assert doc["semantics"]["entities"] == ["entity1"]
    # artifacts.pdf_path removed
    assert "pdf_path" not in doc["artifacts"]


def test_remove_blocks_atomic_filters_by_audit_job_id():
    """Verify remove_blocks_atomic only affects documents matching job_id."""
    collection = mongomock.MongoClient().db.collection
    repo = PaperRepository(collection)

    collection.insert_many([
        {
            "paper_id": "paper_1",
            "audit": {"job_id": "job_1"},
            "semantics": {"cso_topics": [{"topic": "nlp"}]},
        },
        {
            "paper_id": "paper_2",
            "audit": {"job_id": "job_2"},
            "semantics": {"cso_topics": [{"topic": "cv"}]},
        },
    ])

    modified = repo.remove_blocks_atomic(
        job_id="job_1",
        block_names=["semantics.cso_topics"],
        stage_name="cso_enrichment",
    )

    assert modified == 1
    paper_1 = collection.find_one({"paper_id": "paper_1"})
    paper_2 = collection.find_one({"paper_id": "paper_2"})
    assert "cso_topics" not in paper_1["semantics"]
    assert "cso_topics" in paper_2["semantics"]


def test_remove_blocks_atomic_empty_block_names():
    """Verify remove_blocks_atomic with empty block_names modifies no data."""
    collection = mongomock.MongoClient().db.collection
    repo = PaperRepository(collection)

    collection.insert_one({
        "audit": {"job_id": "job_1"},
        "semantics": {"cso_topics": ["ml"]},
    })

    result = repo.remove_blocks_atomic(
        job_id="job_1",
        block_names=[],
        stage_name="test",
    )

    assert result == 0
    doc = collection.find_one({"audit.job_id": "job_1"})
    assert doc["semantics"]["cso_topics"] == ["ml"]


def test_remove_blocks_atomic_no_matching_documents():
    """Verify remove_blocks_atomic with no matching docs returns 0."""
    collection = mongomock.MongoClient().db.collection
    repo = PaperRepository(collection)

    collection.insert_one({
        "audit": {"job_id": "job_1"},
        "semantics": {"cso_topics": ["ml"]},
    })

    result = repo.remove_blocks_atomic(
        job_id="nonexistent_job",
        block_names=["semantics.cso_topics"],
        stage_name="test",
    )

    assert result == 0


def test_remove_blocks_atomic_fallback_logs_warning_on_transaction_error(caplog):
    """Verify fallback to non-atomic unset when transactions unavailable.

    mongomock does not support start_session() so the transaction code path
    throws an AttributeError. The method must catch it, log a warning, and
    fall back to the non-transactional update_many.
    """
    caplog.set_level(logging.WARNING)

    collection = mongomock.MongoClient().db.collection
    repo = PaperRepository(collection)

    collection.insert_one({
        "audit": {"job_id": "job_1"},
        "semantics": {"cso_topics": ["ml"]},
    })

    result = repo.remove_blocks_atomic(
        job_id="job_1",
        block_names=["semantics.cso_topics"],
        stage_name="cso_enrichment",
    )

    assert result == 1

    # Verify the warning was logged about the fallback
    warning_messages = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("MongoDB transactions unavailable" in msg for msg in warning_messages)
    assert any("cso_enrichment" in msg for msg in warning_messages)

    # Verify the block was still removed via fallback
    doc = collection.find_one({"audit.job_id": "job_1"})
    assert "cso_topics" not in doc["semantics"]
