
import mongomock
from pydantic import BaseModel

from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository


class ArxivData(BaseModel):
    id: str
    categories: list[str]

def test_paper_patch_blocks_generates_correct_set_query(mocker):
    client = mongomock.MongoClient()
    collection = client.db.collection
    repo = PaperRepository(collection)
    
    spy = mocker.spy(repo, "update_with_set")
    
    data = ArxivData(id="1234.5678", categories=["cs.AI"])
    repo.patch_blocks("paper_1", {"source.arxiv": data})
    
    spy.assert_called_once_with(
        {"paper_id": "paper_1"},
        {"source.arxiv.id": "1234.5678", "source.arxiv.categories": ["cs.AI"]},
        upsert=False
    )

def test_paper_patch_blocks_respects_exclude_unset(mocker):
    client = mongomock.MongoClient()
    collection = client.db.collection
    repo = PaperRepository(collection)
    
    spy = mocker.spy(repo, "update_with_set")
    
    class OptionalData(BaseModel):
        field1: str
        field2: str | None = None

    data = OptionalData(field1="value1")
    repo.patch_blocks("paper_2", {"optional_block": data})
    
    spy.assert_called_once_with(
        {"paper_id": "paper_2"},
        {"optional_block.field1": "value1"},
        upsert=False
    )


def test_paper_patch_blocks_accepts_mapping_payload(mocker):
    client = mongomock.MongoClient()
    collection = client.db.collection
    repo = PaperRepository(collection)

    spy = mocker.spy(repo, "update_with_set")

    repo.patch_blocks(
        "paper_3",
        {"audit": {"last_updated_by_run_id": "run_1", "last_updated_at": "ts"}},
    )

    spy.assert_called_once_with(
        {"paper_id": "paper_3"},
        {
            "audit.last_updated_by_run_id": "run_1",
            "audit.last_updated_at": "ts",
        },
        upsert=False,
    )


def test_paper_patch_blocks_accepts_top_level_scalar_payload(mocker):
    client = mongomock.MongoClient()
    collection = client.db.collection
    repo = PaperRepository(collection)

    spy = mocker.spy(repo, "update_with_set")

    repo.patch_blocks("paper_4", {"dedup_key": "fingerprint-001"})

    spy.assert_called_once_with(
        {"paper_id": "paper_4"},
        {"dedup_key": "fingerprint-001"},
        upsert=False,
    )


def test_bulk_patch_blocks_accepts_top_level_scalar_payload(mocker):
    client = mongomock.MongoClient()
    collection = client.db.collection
    repo = PaperRepository(collection)

    spy = mocker.patch.object(repo, "bulk_write")
    repo.bulk_patch_blocks(
        [
            {
                "paper_id": "paper_5",
                "blocks": {"dedup_key": "fingerprint-002"},
            }
        ]
    )

    assert spy.call_count == 1
    operations = spy.call_args.args[0]
    assert len(operations) == 1
    operation = operations[0]
    assert operation._filter == {"paper_id": "paper_5"}
    assert operation._doc == {"$set": {"dedup_key": "fingerprint-002"}}


def test_remove_blocks_filters_by_audit_job_id():
    client = mongomock.MongoClient()
    collection = client.db.collection
    repo = PaperRepository(collection)

    collection.insert_many(
        [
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
        ]
    )

    modified = repo.remove_blocks(
        job_id="job_1",
        block_names=["semantics.cso_topics"],
        stage_name="cso_enrichment",
    )

    assert modified == 1
    paper_1 = collection.find_one({"paper_id": "paper_1"})
    paper_2 = collection.find_one({"paper_id": "paper_2"})
    assert "cso_topics" not in paper_1["semantics"]
    assert "cso_topics" in paper_2["semantics"]


def test_find_projection_page_returns_sorted_limited_projection():
    client = mongomock.MongoClient()
    collection = client.db.collection
    repo = PaperRepository(collection)
    collection.insert_many(
        [
            {"_id": 3, "paper_id": "paper_3", "core": {"title": "T3"}},
            {"_id": 1, "paper_id": "paper_1", "core": {"title": "T1"}},
            {"_id": 2, "paper_id": "paper_2", "core": {"title": "T2"}},
        ]
    )

    page = repo.find_projection_page(
        query_filter={},
        fields=["paper_id", "core.title"],
        page_size=2,
    )

    assert [doc["_id"] for doc in page] == [1, 2]
    assert [doc["paper_id"] for doc in page] == ["paper_1", "paper_2"]


def test_find_projection_page_applies_last_seen_id_checkpoint():
    client = mongomock.MongoClient()
    collection = client.db.collection
    repo = PaperRepository(collection)
    collection.insert_many(
        [
            {"_id": 1, "paper_id": "paper_1", "audit": {"job_id": "job_1"}},
            {"_id": 2, "paper_id": "paper_2", "audit": {"job_id": "job_1"}},
            {"_id": 3, "paper_id": "paper_3", "audit": {"job_id": "job_1"}},
        ]
    )

    page = repo.find_projection_page(
        query_filter={"audit.job_id": "job_1"},
        fields=["paper_id"],
        page_size=5,
        last_seen_id=1,
    )

    assert [doc["_id"] for doc in page] == [2, 3]
