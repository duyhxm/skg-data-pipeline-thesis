from typing import Any, Dict, List

from pydantic import BaseModel

from .base_repository import BaseMongoRepository


class RawResponseRepository(BaseMongoRepository[Dict[str, Any]]):
    def setup_indexes(self) -> None:
        self.collection.create_index("response_id", unique=True)
        self.collection.create_index("job_id")
        self.collection.create_index("run_id")
        self.collection.create_index("is_success")
        self.collection.create_index("source_name")

    def insert_responses(self, responses: List[BaseModel]) -> None:
        docs = [resp.model_dump() for resp in responses]
        for doc in docs:
            response_id = doc.get("response_id")
            if not response_id:
                continue
            self.update_with_set(
                {"response_id": response_id},
                doc,
                upsert=True,
            )
