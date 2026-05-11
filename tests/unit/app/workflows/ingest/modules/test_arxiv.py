from typing import Any

from skg_pipeline.app.workflows.ingest.modules.arxiv import (
    ArXivEnrichConfig,
    ArXivEnrichmentWorker,
)


class MockMatcher:
    def __init__(self, response=None, exception=None):
        self.response = response or {
            "match_status": "matched",
            "match_score": 0.95,
            "title": "Mock Title",
        }
        self.exception = exception
        self.call_count = 0

    def match(
        self, *, source_record: dict[str, Any], run_context: dict[str, Any]
    ) -> dict[str, Any]:
        self.call_count += 1
        if self.exception:
            raise self.exception
        return self.response


class MockMapper:
    def map_record(
        self, *, match_result: dict[str, Any], source_record: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "mapped_title": match_result.get("title", source_record.get("title")),
            "mapped": True,
        }


def test_happy_path():
    matcher = MockMatcher()
    mapper = MockMapper()
    worker = ArXivEnrichmentWorker(matcher=matcher, mapper=mapper)

    payload = {
        "records": [{"provenance": {"source_record_id": "123"}, "title": "Test Paper"}],
        "run_context": {},
    }

    result = list(worker.run(payload))[0]

    assert "arxiv_enrichment_results" in result
    assert "raw_responses" in result

    enrichment_results = result["arxiv_enrichment_results"]
    raw_responses = result["raw_responses"]

    assert len(enrichment_results) == 1
    assert enrichment_results[0]["mapped"] is True
    assert enrichment_results[0]["match_status"] == "matched"
    assert enrichment_results[0]["raw_response_ref"] == "raw://arxiv/123"

    assert len(raw_responses) == 1
    assert raw_responses[0]["title"] == "Mock Title"
    assert matcher.call_count == 1


def test_fail_safe_best_effort():
    matcher = MockMatcher(exception=Exception("API Timeout"))
    mapper = MockMapper()
    worker = ArXivEnrichmentWorker(matcher=matcher, mapper=mapper)

    payload = {
        "records": [{"provenance": {"source_record_id": "123"}, "title": "Test Paper"}],
        "run_context": {},
    }

    result = list(worker.run(payload))[0]

    enrichment_results = result["arxiv_enrichment_results"]
    assert len(enrichment_results) == 1
    assert enrichment_results[0]["match_status"] == "module_error"
    assert "error_message" in enrichment_results[0]
    assert enrichment_results[0]["error_message"] == "API Timeout"

    # Pipeline should not crash
    assert matcher.call_count == 1


def test_deduplication():
    matcher = MockMatcher()
    mapper = MockMapper()
    worker = ArXivEnrichmentWorker(matcher=matcher, mapper=mapper)

    payload = {
        "records": [
            {"canonical_id": "123", "title": "Same Title", "authors": ["A"]},
            {"canonical_id": "456", "title": "Same Title", "authors": ["A"]},
        ],
        "run_context": {},
    }

    result = list(worker.run(payload))[0]

    enrichment_results = result["arxiv_enrichment_results"]
    assert len(enrichment_results) == 2
    # Matcher called exactly once
    assert matcher.call_count == 1
    # Both elements share same fingerprint result logic
    assert enrichment_results[0]["raw_response_ref"] == "raw://arxiv/123"
    assert enrichment_results[1]["raw_response_ref"] == "raw://arxiv/456"


def test_budget_exhaustion_logic():
    matcher = MockMatcher()
    mapper = MockMapper()
    config = ArXivEnrichConfig(max_queries_per_run=1)
    worker = ArXivEnrichmentWorker(matcher=matcher, mapper=mapper, config=config)

    payload = {
        "records": [
            {"canonical_id": "1", "title": "A"},
            {"canonical_id": "2", "title": "B"},
            {"canonical_id": "3", "title": "C"},
        ],
        "run_context": {},
    }

    result = list(worker.run(payload))[0]

    enrichment_results = result["arxiv_enrichment_results"]
    assert len(enrichment_results) == 3
    assert matcher.call_count == 1

    assert enrichment_results[0]["match_status"] == "matched"
    assert enrichment_results[1]["match_status"] == "exhausted"
    assert enrichment_results[2]["match_status"] == "exhausted"
    assert len(enrichment_results) == 3
    assert matcher.call_count == 1

    assert enrichment_results[0]["match_status"] == "matched"
    assert enrichment_results[1]["match_status"] == "exhausted"
    assert enrichment_results[2]["match_status"] == "exhausted"
