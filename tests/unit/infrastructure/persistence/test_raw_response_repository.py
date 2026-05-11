import mongomock
from pydantic import BaseModel

from skg_pipeline.infrastructure.persistence.raw_response_repository import RawResponseRepository


class MockResponseDoc(BaseModel):
    response_id: str
    content: str


def test_raw_response_upsert_overwrites_existing_response():
    client = mongomock.MongoClient()
    collection = client.db.collection
    repo = RawResponseRepository(collection)

    repo.setup_indexes()
    repo.insert_responses([MockResponseDoc(response_id="1", content="old")])
    repo.insert_responses([MockResponseDoc(response_id="1", content="new")])

    docs = list(collection.find({"response_id": "1"}))
    assert len(docs) == 1
    assert docs[0]["content"] == "new"
