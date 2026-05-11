from typing import Any, Dict, Generic, Iterator, List, Optional, TypeVar

from pymongo.errors import BulkWriteError

T = TypeVar("T")


class BaseMongoRepository(Generic[T]):
    def __init__(self, collection):
        self.collection = collection

    def find_by_id(self, id: str, id_field: str) -> Optional[Dict[str, Any]]:
        return self.collection.find_one({id_field: id})

    def find_many_cursor(
        self, query: Dict, projection: Optional[List[str]] = None
    ) -> Iterator[Dict]:
        return self.collection.find(query, projection)

    def insert_one(self, doc: Dict) -> None:
        self.collection.insert_one(doc)

    def insert_many_ignore_duplicates(self, docs: List[Dict], id_field: str) -> None:
        if not docs:
            return
        try:
            self.collection.insert_many(docs, ordered=False)
        except BulkWriteError as e:
            for error in e.details.get("writeErrors", []):
                if error.get("code") != 11000:
                    raise e

    def update_with_set(
        self, query: Dict, set_payload: Dict, upsert: bool = False
    ) -> None:
        self.collection.update_one(query, {"$set": set_payload}, upsert=upsert)

    def bulk_write(self, operations: List[Any], ordered: bool = False) -> None:
        if operations:
            self.collection.bulk_write(operations, ordered=ordered)
