import json
from pathlib import Path

import pytest
import yaml

from skg_pipeline.contracts.models.paper_doc import PaperDocument
from skg_pipeline.modules.stage1_primary.openreview_collection.mapper import (
    OpenReviewMapper,
    _extract_decision_status,
    _extract_presentation_type,
    _format_authors_from_content,
    _parse_pdf_link,
)


@pytest.fixture
def venue_mapping_mock():
    yaml_path = Path("tests/fixtures/openreview/venue_mapping_mock.yaml")
    with open(yaml_path, "r") as f:
        return yaml.safe_load(f)


@pytest.fixture
def raw_note_v1():
    json_path = Path("tests/fixtures/openreview/raw_note_v1.json")
    with open(json_path, "r") as f:
        return json.load(f)


@pytest.fixture
def raw_note_v2():
    json_path = Path("tests/fixtures/openreview/raw_note_v2.json")
    with open(json_path, "r") as f:
        return json.load(f)


def test_format_authors_from_content_transformer(raw_note_v2):
    """Test _format_authors_from_content transformer function."""
    authors_list = raw_note_v2["content"]["authors"]["value"]

    authors = _format_authors_from_content(authors_list, raw_note_v2)

    assert len(authors) == len(authors_list)
    assert authors[0].name == "Andrew Michael Bean"
    assert authors[0].author_id == "~Andrew_Michael_Bean1"


def test_parse_pdf_link_transformer():
    """Test _parse_pdf_link transformer function."""
    pdf_id = "Bkx8Yw_1x"
    result = _parse_pdf_link(pdf_id, {})
    assert result == f"https://openreview.net/pdf?id={pdf_id}"

    # Test with None
    result = _parse_pdf_link(None, {})
    assert result is None


def test_extract_decision_status_transformer(raw_note_v1):
    """Test _extract_decision_status transformer with _forum_notes array."""
    forum_notes = raw_note_v1.get("_forum_notes", [])

    status = _extract_decision_status(forum_notes, raw_note_v1)
    assert status == "Accept"  # Extracts from decision field


def test_extract_presentation_type_transformer(raw_note_v1):
    """Test _extract_presentation_type transformer with _forum_notes array."""
    forum_notes = raw_note_v1.get("_forum_notes", [])

    presentation = _extract_presentation_type(forum_notes, raw_note_v1)
    assert presentation == "Oral"  # Extracts from decision field


def test_mapping_rule_resolution(venue_mapping_mock, raw_note_v2):
    mapper = OpenReviewMapper(
        mapping_rules=venue_mapping_mock["mapping_rules"],
        venue_context=venue_mapping_mock,
        job_id="job_123",
        run_id="run_456",
    )

    paper_doc = mapper.map_record(raw_note_v2)

    assert isinstance(paper_doc, PaperDocument)
    assert paper_doc.primary_source == "openreview"
    assert paper_doc.source_id == raw_note_v2["id"]
    assert paper_doc.core.title == raw_note_v2["content"]["title"]["value"]

    # Verify paper_id is computed per spec: sha256(primary_source#{source_id}#{title})
    import hashlib

    expected_paper_id = hashlib.sha256(
        f"openreview#{raw_note_v2['id']}#{raw_note_v2['content']['title']['value']}".encode()
    ).hexdigest()
    assert paper_doc.paper_id == expected_paper_id

    # Author mapping is verified via nested rules
    assert len(paper_doc.core.authors) == len(
        raw_note_v2["content"]["authors"]["value"]
    )

    # Audit block checked
    assert paper_doc.audit.job_id == "job_123"
    assert paper_doc.audit.created_by_run_id == "run_456"
    assert paper_doc.audit.current_version == 1

    # Keywords should be extracted
    assert isinstance(paper_doc.core.keywords, list)

    # PDF URL should be set through transformer
    assert isinstance(paper_doc.source.openreview.pdf_url, str)
    assert "openreview.net/pdf" in paper_doc.source.openreview.pdf_url
    assert (
        paper_doc.source.raw_references.get("openreview_collection")
        == f"api_openreview_{raw_note_v2['id']}"
    )


def test_transformer_failure_emits_structured_event(
    venue_mapping_mock, raw_note_v2, caplog
):
    mapper = OpenReviewMapper(
        mapping_rules=venue_mapping_mock["mapping_rules"],
        venue_context=venue_mapping_mock,
        job_id="job_123",
        run_id="run_456",
    )

    def _broken_transformer(value, raw_record):  # noqa: ANN001
        raise ValueError("transform failed")

    mapper._transformers["title"] = _broken_transformer
    mapper._resolve_rule("title", raw_note_v2)

    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage1_openreview_transformer_failed"
    ]
    assert len(events) == 1
    assert getattr(events[0], "rule_key", None) == "title"
    assert getattr(events[0], "error_class", None) == "ValueError"
