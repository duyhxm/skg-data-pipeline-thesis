import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from skg_pipeline.contracts.models.paper_doc import PaperDocument
from skg_pipeline.contracts.models.raw_response_doc import RawResponseDocument
from skg_pipeline.modules.stage1_primary.openreview_collection.worker import (
    process_venue,
)


def _create_validation_error():
    """Create a real Pydantic ValidationError for test purposes.

    Constructs a minimal Pydantic model with a required field and instantiates
    it without the field, catching the resulting ValidationError.
    """
    from pydantic import BaseModel, ValidationError

    class _FakeModel(BaseModel):
        x: int

    try:
        _FakeModel()
    except ValidationError as exc:
        return exc
    raise RuntimeError("unreachable: ValidationError should have been raised")


@pytest.fixture
def venue_mapping_mock():
    yaml_path = Path("tests/fixtures/openreview/venue_mapping_mock.yaml")
    with open(yaml_path, "r") as f:
        import yaml

        return yaml.safe_load(f)


@pytest.fixture
def raw_note_v1():
    json_path = Path("tests/fixtures/openreview/raw_note_v1.json")
    with open(json_path, "r") as f:
        return json.load(f)


@pytest.fixture
def invalid_note():
    json_path = Path("tests/fixtures/openreview/invalid_note.json")
    with open(json_path, "r") as f:
        return json.load(f)


@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.worker.OpenReviewClient"
)
@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.worker.OpenReviewMapper"
)
def test_micro_batching_logic(
    mock_mapper_cls, mock_client_cls, venue_mapping_mock, raw_note_v1
):
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client

    # Simulate a steady stream of 55 raw notes
    mock_client.fetch_venue_notes.return_value = [raw_note_v1] * 55

    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper
    mock_mapper.map_record.return_value = (
        PaperDocument.model_construct()
    )  # bypass validation for simplicity

    # Process generator with batch size 20
    batches = list(
        process_venue(
            venue_id="test",
            api_version="v1",
            fetch_forum_notes=True,
            mapping_rules=venue_mapping_mock["mapping_rules"],
            venue_context=venue_mapping_mock,
            job_id="job_1",
            run_id="run_1",
            batch_size=20,
        )
    )

    assert len(batches) == 3
    # First batch: 20 notes
    assert len(batches[0]["domain_data"]) == 20
    assert len(batches[0]["raw_responses"]) == 20
    # Second batch: 20 notes
    assert len(batches[1]["domain_data"]) == 20
    assert len(batches[1]["raw_responses"]) == 20
    # Final remaining batch: 15 notes
    assert len(batches[2]["domain_data"]) == 15
    assert len(batches[2]["raw_responses"]) == 15


@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.worker.OpenReviewClient"
)
@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.worker.OpenReviewMapper"
)
def test_pydantic_validation_quarantine(
    mock_mapper_cls, mock_client_cls, venue_mapping_mock, invalid_note, caplog
):
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client

    mock_client.fetch_venue_notes.return_value = [invalid_note]

    # Force Mapper to raise a ValidationError mimicking Pydantic models with missing fields
    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper

    # Create fake ValidationError
    try:
        from pydantic import BaseModel

        class FakeModel(BaseModel):
            id: str

        FakeModel()
    except ValidationError as e:
        mock_mapper.map_record.side_effect = e

    batches = list(
        process_venue(
            venue_id="invalid",
            api_version="v1",
            fetch_forum_notes=False,
            mapping_rules=venue_mapping_mock["mapping_rules"],
            venue_context=venue_mapping_mock,
            job_id="job_dlq",
            run_id="run_dlq",
            batch_size=10,
        )
    )

    assert len(batches) == 1
    # Domain Buffer must be empty due to validation failure
    assert len(batches[0]["domain_data"]) == 0
    # Raw Buffer contains the failed record
    assert len(batches[0]["raw_responses"]) == 1

    raw_doc = batches[0]["raw_responses"][0]
    assert isinstance(raw_doc, RawResponseDocument)
    assert raw_doc.is_success is False
    assert "Pydantic Validation Error" in raw_doc.error_details
    failure_events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage1_openreview_note_mapping_failed"
    ]
    assert len(failure_events) == 1
    assert getattr(failure_events[0], "error_class", None) == "ValidationError"


@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.worker.OpenReviewClient"
)
@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.worker.OpenReviewMapper"
)
def test_worker_successful_mapping(
    mock_mapper_cls, mock_client_cls, venue_mapping_mock, raw_note_v1
):
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client

    mock_client.fetch_venue_notes.return_value = [raw_note_v1]

    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper
    paper_doc_mock = PaperDocument.model_construct(
        source_id="123", primary_source="openreview"
    )
    mock_mapper.map_record.return_value = paper_doc_mock

    batches = list(
        process_venue(
            venue_id="valid",
            api_version="v1",
            fetch_forum_notes=False,
            mapping_rules=venue_mapping_mock["mapping_rules"],
            venue_context=venue_mapping_mock,
            job_id="job_success",
            run_id="run_success",
            batch_size=10,
        )
    )

    assert len(batches) == 1
    assert len(batches[0]["domain_data"]) == 1
    assert len(batches[0]["raw_responses"]) == 1

    assert batches[0]["domain_data"][0] == paper_doc_mock
    raw_doc = batches[0]["raw_responses"][0]
    assert isinstance(raw_doc, RawResponseDocument)
    assert raw_doc.is_success is True
    assert raw_doc.error_details is None


@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.worker.OpenReviewClient"
)
@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.worker.OpenReviewMapper"
)
def test_raw_response_document_failure_creates_fallback(
    mock_mapper_cls, mock_client_cls, venue_mapping_mock, raw_note_v1
):
    """RawResponseDocument construction failure should create fallback DLQ record
    without crashing the worker and without blocking subsequent notes."""
    from unittest.mock import patch as _patch

    from skg_pipeline.contracts.models.raw_response_doc import RawResponseDocument

    # Arrange - mock the client to yield two notes
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    # The first note will trigger RawResponseDocument construction failure
    bad_note = {"id": "note_1", "content": {"title": {"value": "Bad"}}}
    mock_client.fetch_venue_notes.return_value = [bad_note, raw_note_v1]

    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper
    mock_mapper.map_record.return_value = PaperDocument.model_construct()

    # Prepare a ValidationError to raise on the first RawResponseDocument call
    validation_error = _create_validation_error()
    original_raw_doc = RawResponseDocument
    call_count: list[int] = [0]

    def mock_raw_doc_constructor(**kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            raise validation_error
        return original_raw_doc(**kwargs)

    # Act - run process_venue with RawResponseDocument patched to fail once
    with _patch(
        "skg_pipeline.modules.stage1_primary.openreview_collection.worker.RawResponseDocument",
        side_effect=mock_raw_doc_constructor,
    ):
        batches = list(
            process_venue(
                venue_id="test_venue",
                api_version="v1",
                fetch_forum_notes=False,
                mapping_rules=venue_mapping_mock["mapping_rules"],
                venue_context=venue_mapping_mock,
                job_id="job_dlq",
                run_id="run_dlq",
                batch_size=10,
            )
        )

    # Assert
    assert len(batches) == 1, "Expected all notes in a single batch"
    raw_responses = batches[0]["raw_responses"]
    domain_data = batches[0]["domain_data"]

    # Both notes should produce a RawResponseDocument
    assert len(raw_responses) == 2, "Expected 2 raw responses (fallback + success)"

    # Only the second (valid) note should produce a PaperDocument
    assert len(domain_data) == 1, (
        "Expected only 1 PaperDocument (failed note skipped mapping)"
    )

    # --- First response: fallback DLQ record ---
    assert raw_responses[0].is_success is False, (
        "Fallback RawResponseDocument should have is_success=False"
    )
    assert "RawResponseDocument construction failed" in raw_responses[0].error_details

    # The fallback response_id uses the 'unknown' pattern
    assert raw_responses[0].response_id == "api_openreview_unknown_1"

    # --- Second response: successful ---
    assert raw_responses[1].is_success is True, (
        "Second note's RawResponseDocument should have is_success=True"
    )
    assert raw_responses[1].error_details is None, (
        "Successful response should have no error_details"
    )


@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.worker.OpenReviewClient"
)
@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.worker.OpenReviewMapper"
)
def test_limit_parameter_stops_at_exact_count(
    mock_mapper_cls, mock_client_cls, venue_mapping_mock, raw_note_v1
):
    """Verify limit parameter stops worker after exactly N notes."""
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client

    # Mock fetch_venue_notes to respect the limit parameter
    def fetch_with_limit(venue_id, limit=None):
        notes = [raw_note_v1] * 50
        if limit is not None:
            return notes[:limit]
        return notes

    mock_client.fetch_venue_notes.side_effect = fetch_with_limit

    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper
    mock_mapper.map_record.return_value = PaperDocument.model_construct()

    # Run with limit=5, batch_size larger than limit so one batch suffices
    batches = list(
        process_venue(
            venue_id="test",
            api_version="v1",
            fetch_forum_notes=False,
            mapping_rules=venue_mapping_mock["mapping_rules"],
            venue_context=venue_mapping_mock,
            job_id="job_limit",
            run_id="run_limit",
            batch_size=200,
            limit=5,
        )
    )

    # Should have exactly 1 batch with 5 notes
    assert len(batches) == 1
    assert len(batches[0]["domain_data"]) == 5
    assert len(batches[0]["raw_responses"]) == 5
