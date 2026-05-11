from typing import Any, Dict, Optional

from pydantic import BaseModel

from skg_pipeline.contracts.models.pipeline_doc import PipelineJobDocument

from .base_repository import BaseMongoRepository


class PipelineJobRepository(BaseMongoRepository[Dict[str, Any]]):
    def setup_indexes(self) -> None:
        """Create MongoDB indexes for fast lookups."""
        self.collection.create_index("job_id", unique=True)

    def create_job(self, job_doc: BaseModel) -> None:
        self.insert_one(job_doc.model_dump())

    def get_all_job_ids(self) -> list[str]:
        """Fetch all distinct job IDs from the pipeline_jobs collection."""
        return [job_id for job_id in self.collection.distinct("job_id") if isinstance(job_id, str)]

    def get_job(self, job_id: str) -> Optional[PipelineJobDocument]:
        """Fetch a PipelineJobDocument by job_id. Returns None if not found."""
        raw = self.find_by_id(id=job_id, id_field="job_id")
        if raw is None:
            return None
        return PipelineJobDocument.model_validate(raw)

    def update_job(self, job_doc: PipelineJobDocument) -> None:
        """Persist the full updated PipelineJobDocument back to MongoDB using $set."""
        self.update_with_set(
            query={"job_id": job_doc.job_id},
            set_payload=job_doc.model_dump(exclude={"job_id"}),
        )
