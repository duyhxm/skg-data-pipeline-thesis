from typing import Any

import pytest

from skg_pipeline.infrastructure.adapters.connectors.arxiv.client import ArXivClient
from skg_pipeline.infrastructure.adapters.connectors.arxiv.matcher import ArXivMatcher


class MockArXivClient(ArXivClient):
    """Mock client that returns seeded strategies directly."""

    def __init__(self, mock_responses: dict[str, list[dict[str, Any]]]):
        super().__init__(seeded_candidates=mock_responses, use_live_api=False)
        self.mock_responses = mock_responses

    def search_strategies(
        self, *, title: str, authors: list[dict[str, Any]], max_results: int = 5
    ):
        # Just yield what we have defined as mock_responses
        for strategy, candidates in self.mock_responses.items():
            yield strategy, candidates


@pytest.fixture
def run_context() -> dict[str, Any]:
    return {
        "arxiv_matching": {
            "max_results": 5,
            "title_weight": 0.5,
            "author_weight": 0.5,
            "early_stop_threshold": 0.85,
            "title_similarity_threshold": 0.5,
            "ambiguous_margin": 0.03,
        }
    }


def test_fuzzy_string_math(run_context):
    client = MockArXivClient(
        {
            "exact": [
                {
                    "title": "Attention is all you need v2",
                    "authors": ["Ashish Vaswani"],
                }
            ]
        }
    )
    matcher = ArXivMatcher(client=client)

    # 1. Test the _title_similarity independent method
    sim = matcher._title_similarity(
        "Attention is all you need", "Attention is all you need v2"
    )
    assert sim < 1.0 and sim > 0.8  # e.g., ratio

    res = matcher.match(
        source_record={
            "title": "Attention is all you need",
            "authors": [{"name": "Ashish Vaswani"}],
        },
        run_context=run_context,
    )
    assert res["match_status"] == "matched"
    assert res["strategy_used"] == "exact"
    assert 0.8 < res["scores"]["title_score"] < 1.0


def test_author_resolution(run_context):
    client = MockArXivClient(
        {
            "exact": [
                {
                    "title": "Same Title",
                    "authors": ["A. Vaswani", "L. Jones"],
                }
            ]
        }
    )
    matcher = ArXivMatcher(client=client)

    sim = matcher._author_similarity({"vaswani", "jones"}, {"vaswani", "jones"})
    assert sim == 1.0

    res = matcher.match(
        source_record={
            "title": "Same Title",
            "authors": [{"name": "Vaswani"}, {"name": "Jones"}],
        },
        run_context=run_context,
    )
    assert res["match_status"] == "matched"
    assert res["scores"]["author_score"] == 1.0


def test_thresholds_fallback(run_context):
    client = MockArXivClient(
        {
            "exact": [
                {
                    "title": "Completely Different Paper",
                    "authors": ["John Doe"],
                }
            ]
        }
    )
    matcher = ArXivMatcher(client=client)

    res = matcher.match(
        source_record={
            "title": "Original Very Real Title",
            "authors": [{"name": "Fake Author"}],
        },
        run_context=run_context,
    )
    assert res["match_status"] == "not_found"
    assert res["candidate"] is None


def test_ambiguity_checks(run_context):
    client = MockArXivClient(
        {
            "exact": [
                {
                    "id": "c1",
                    "title": "Attention is all you need",
                    "authors": ["Ashish Vaswani"],
                },
                {
                    "id": "c2",
                    "title": "attention is all you need",
                    "authors": ["A. Vaswani"],
                },
            ]
        }
    )
    run_context["arxiv_matching"]["early_stop_threshold"] = 0.99  # don't early stop
    matcher = ArXivMatcher(client=client)

    res = matcher.match(
        source_record={
            "title": "Attention is all you need",
            "authors": [{"name": "Ashish Vaswani"}],
        },
        run_context=run_context,
    )
    # The two candidates have exactly the same title and same lastnames -> same score
    assert res["match_status"] == "ambiguous"


def test_exception_boundary(run_context):
    class ErrorClient(ArXivClient):
        def search_strategies(self, *, title, authors, max_results=5):
            raise ValueError("Rate Limit Exceeded")

    matcher = ArXivMatcher(client=ErrorClient(seeded_candidates={}, use_live_api=False))

    res = matcher.match(
        source_record={"id": "or123", "title": "A", "authors": []},
        run_context=run_context,
    )
    assert res["match_status"] == "error"
    assert "Rate Limit" in res["error_message"]
    assert res["entry_id"] == "or123"
