
import mongomock

from skg_pipeline.contracts.models.enums import RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import PipelineJobDocument, RunConfig
from skg_pipeline.infrastructure.persistence.pipeline_job_repository import (
    PipelineJobRepository,
)


class TestPipelineJobRepository:
    """Unit tests for PipelineJobRepository."""

    def test_get_job_returns_document_when_found(self, mocker):
        """Verify get_job() returns a PipelineJobDocument when a job exists."""
        # Create an in-memory MongoDB client
        client = mongomock.MongoClient()
        collection = client.db.collection
        repo = PipelineJobRepository(collection)
        
        # Create a test document
        job_doc = PipelineJobDocument(
            job_id="job_123",
            config=RunConfig(collectors_config={"openreview": {"venue": "neurips"}}),
        )
        
        # Insert it via repository
        repo.create_job(job_doc)
        
        # Mock find_by_id to return a dict without mongomock's _id field
        # (This simulates real MongoDB behavior where we only care about our fields)
        original_find_by_id = repo.find_by_id
        def mock_find_by_id(id, id_field):
            result = original_find_by_id(id, id_field)
            if result:
                result.pop("_id", None)  # Remove mongomock's auto-generated _id
            return result
        
        mocker.patch.object(repo, "find_by_id", side_effect=mock_find_by_id)
        
        # Retrieve it
        retrieved = repo.get_job("job_123")
        
        # Assert
        assert retrieved is not None
        assert isinstance(retrieved, PipelineJobDocument)
        assert retrieved.job_id == "job_123"

    def test_get_job_returns_none_when_not_found(self):
        """Verify get_job() returns None when job does not exist."""
        client = mongomock.MongoClient()
        collection = client.db.collection
        repo = PipelineJobRepository(collection)
        
        # Try to retrieve a non-existent job
        retrieved = repo.get_job("nonexistent_job")
        
        # Assert
        assert retrieved is None

    def test_get_all_job_ids_returns_distinct_ids(self):
        """Verify get_all_job_ids() returns distinct job IDs from collection."""
        client = mongomock.MongoClient()
        collection = client.db.collection
        repo = PipelineJobRepository(collection)

        collection.insert_many(
            [
                {"job_id": "job_1", "status": RunStatusEnum.PENDING.value},
                {"job_id": "job_1", "status": RunStatusEnum.PENDING.value},
                {"job_id": "job_2", "status": RunStatusEnum.COMPLETED.value},
            ]
        )

        job_ids = repo.get_all_job_ids()

        assert set(job_ids) == {"job_1", "job_2"}

    def test_get_all_job_ids_ignores_non_string_values(self):
        """Verify get_all_job_ids() only returns string IDs."""
        client = mongomock.MongoClient()
        collection = client.db.collection
        repo = PipelineJobRepository(collection)

        collection.insert_many(
            [
                {"job_id": "job_1"},
                {"job_id": None},
                {"job_id": 123},
            ]
        )

        job_ids = repo.get_all_job_ids()

        assert job_ids == ["job_1"]

    def test_update_job_excludes_job_id_from_set_payload(self, mocker):
        """Verify update_job() does NOT include job_id in the MongoDB $set payload."""
        client = mongomock.MongoClient()
        collection = client.db.collection
        repo = PipelineJobRepository(collection)
        
        # Create a job document
        job_doc = PipelineJobDocument(
            job_id="job_456",
            config=RunConfig(collectors_config={"openreview": {"venue": "neurips"}}),
        )
        
        # Spy on update_with_set
        spy = mocker.spy(repo, "update_with_set")
        
        # Call update_job
        repo.update_job(job_doc)
        
        # Assert
        spy.assert_called_once()
        call_kwargs = spy.call_args[1]
        
        # Verify query uses job_id
        assert call_kwargs["query"] == {"job_id": "job_456"}
        
        # Verify set_payload does NOT include job_id
        set_payload = call_kwargs["set_payload"]
        assert "job_id" not in set_payload
        assert "config" in set_payload

    def test_update_job_queries_by_job_id(self, mocker):
        """Verify update_job() uses job_id as the query filter."""
        client = mongomock.MongoClient()
        collection = client.db.collection
        repo = PipelineJobRepository(collection)
        
        # Create a job document
        job_doc = PipelineJobDocument(
            job_id="job_789",
            config=RunConfig(collectors_config={"openreview": {"venue": "neurips"}}),
        )
        
        # Spy on update_with_set
        spy = mocker.spy(repo, "update_with_set")
        
        # Call update_job
        repo.update_job(job_doc)
        
        # Assert
        spy.assert_called_once()
        call_kwargs = spy.call_args[1]
        
        # Verify query uses job_id as the filter
        assert call_kwargs["query"] == {"job_id": "job_789"}
