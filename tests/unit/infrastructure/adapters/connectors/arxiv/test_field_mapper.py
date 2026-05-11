
from src.skg_pipeline.infrastructure.adapters.connectors.arxiv.field_mapper import (
    ArXivFieldMapper,
)


def test_map_record_valid_parsing():
    mapper = ArXivFieldMapper()
    source_record = {
        "title": "A Great Paper",
        "abstract": "This is an abstract.",
        "authors": ["Alice", "Bob"],
    }
    match_result = {
        "match_status": "matched",
        "candidate": {
            "entry_id": "http://arxiv.org/abs/2104.02341v1",
            "primary_category": "cs.LG",
            "categories": ["cs.LG", "cs.AI"],
            "doi": "10.1234/arxiv.1234",
        },
        "raw_response_ref": "ref_123",
    }

    result = mapper.map_record(match_result, source_record)

    assert result["title"] == "A Great Paper"
    assert result["abstract"] == "This is an abstract."
    assert result["authors"] == ["Alice", "Bob"]
    assert result["arxiv_id"] == "2104.02341"
    assert result["version"] == 1
    assert result["primary_category"] == "cs.LG"
    assert result["categories"] == ["cs.LG", "cs.AI"]
    assert result["doi"] == "10.1234/arxiv.1234"
    assert result["raw_response_ref"] == "ref_123"


def test_map_record_old_format_parsing():
    mapper = ArXivFieldMapper()
    source_record = {"title": "An Old Paper"}
    match_result = {
        "match_status": "matched",
        "candidate": {
            "entry_id": "http://arxiv.org/abs/cs/0112017v1",
            "primary_category": "cs.AI",
        },
    }

    result = mapper.map_record(match_result, source_record)
    assert result["arxiv_id"] == "cs/0112017"
    assert result["version"] == 1
    assert result["primary_category"] == "cs.AI"


def test_map_record_missing_optional_fields():
    mapper = ArXivFieldMapper()
    source_record = {"title": "Paper with missing info"}
    match_result = {
        "match_status": "matched",
        "candidate": {"entry_id": "http://arxiv.org/abs/1905.00001v2"},
    }

    result = mapper.map_record(match_result, source_record)
    assert result["arxiv_id"] == "1905.00001"
    assert result["version"] == 2
    assert "doi" not in result
    assert "primary_category" not in result


def test_map_record_non_single_matched():
    mapper = ArXivFieldMapper()
    source_record = {"title": "Ambiguous Paper"}
    match_result = {
        "match_status": "ambiguous_match",
        "candidate": {"entry_id": "http://arxiv.org/abs/2104.02341v1"},
    }

    result = mapper.map_record(match_result, source_record)
    assert result == source_record
    assert "arxiv_id" not in result


def test_map_record_not_found():
    mapper = ArXivFieldMapper()
    source_record = {"title": "Not Found Paper"}
    match_result = {"match_status": "not_found"}

    result = mapper.map_record(match_result, source_record)
    assert result == source_record
    assert "arxiv_id" not in result

    result = mapper.map_record(match_result, source_record)
    assert result == source_record
    assert "arxiv_id" not in result
