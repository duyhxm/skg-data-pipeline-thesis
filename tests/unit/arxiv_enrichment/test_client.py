import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.config.models import APIRateLimitConfig, APIRetryConfig
from skg_pipeline.modules.stage2_secondary.arxiv_enrichment.client import (
    ArXivClient,
    ArxivRateLimitExceededError,
)


def _load_fixture(name: str):
    fixture_path = Path("tests/fixtures/arxiv") / name
    with fixture_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def test_search_strategies_generator_falls_back_in_order():
    client = ArXivClient()

    calls: list[str] = []
    single_result = _load_fixture("mock_arxiv_result_single.json")[0]

    def fake_search(query: str, max_results: int = 10):
        calls.append(query)
        if len(calls) <= 3:
            return []
        result = SimpleNamespace(
            entry_id=single_result["entry_id"],
            title=single_result["title"],
            authors=[SimpleNamespace(name=name) for name in single_result["authors"]],
            summary=single_result["summary"],
            published=None,
            updated=None,
            primary_category=single_result["primary_category"],
            categories=single_result["categories"],
            doi=single_result["doi"],
            journal_ref=single_result["journal_ref"],
            comment=single_result["comment"],
            pdf_url=single_result["pdf_url"],
            links=[SimpleNamespace(href=url) for url in single_result["links"]],
            get_short_id=lambda: single_result["short_id"],
        )
        return [result]

    client._search_with_retry = fake_search  # type: ignore[method-assign]

    candidates = list(
        client.search_strategies(
            title="Attention: Is All You Need!",
            authors=["Ashish Vaswani"],
        )
    )

    assert len(calls) == 4
    assert calls[0].startswith('title:"Attention Is All You Need"')
    assert calls[1].startswith("title:Attention Is All You Need")
    assert calls[2].startswith('title:"Attention Is All You Need"')
    assert calls[3].startswith('author:"Vaswani"')
    assert len(candidates) >= 1
    assert candidates[0]["search_strategy"] == "all_authors"


def test_arxiv_result_parsing_to_dict():
    fixture_result = _load_fixture("mock_arxiv_result_single.json")[0]

    result = SimpleNamespace(
        entry_id=fixture_result["entry_id"],
        title=fixture_result["title"],
        authors=[SimpleNamespace(name=name) for name in fixture_result["authors"]],
        summary=fixture_result["summary"],
        published=None,
        updated=None,
        primary_category=fixture_result["primary_category"],
        categories=fixture_result["categories"],
        doi=fixture_result["doi"],
        journal_ref=fixture_result["journal_ref"],
        comment=fixture_result["comment"],
        pdf_url=fixture_result["pdf_url"],
        links=[SimpleNamespace(href=url) for url in fixture_result["links"]],
        get_short_id=lambda: fixture_result["short_id"],
    )

    parsed = ArXivClient._result_to_raw_dict(result)

    assert parsed["entry_id"] == fixture_result["entry_id"]
    assert parsed["title"] == fixture_result["title"]
    assert parsed["authors"] == fixture_result["authors"]
    assert parsed["categories"] == fixture_result["categories"]
    assert parsed["short_id"] == fixture_result["short_id"]


def test_search_with_retry_sleeps_on_http_429():
    class FakeHTTPError(Exception):
        def __init__(self, message: str, status: int | None = None):
            super().__init__(message)
            self.status = status

    class FakeSearch:
        def __init__(self, query: str, max_results: int):
            self.query = query
            self.max_results = max_results

    fake_arxiv = SimpleNamespace(HTTPError=FakeHTTPError, Search=FakeSearch)
    fake_client = MagicMock()
    fake_client.results.side_effect = [
        FakeHTTPError("HTTP 429 too many requests", status=429),
        [],
    ]

    client = ArXivClient(
        retry_config=APIRetryConfig(max_retries=2),
        rate_limit_config=APIRateLimitConfig(
            pause_on_429_minutes=3,
            max_429_pauses=5,
        ),
    )
    client._client = fake_client

    with patch.dict(sys.modules, {"arxiv": fake_arxiv}):
        with patch(
            "skg_pipeline.modules.stage2_secondary.arxiv_enrichment.client.time.sleep"
        ) as mock_sleep:
            results = client._search_with_retry("test query", max_results=5)

    assert results == []
    assert fake_client.results.call_count == 2
    mock_sleep.assert_called_once_with(180)


def test_search_with_retry_raises_when_max_429_pauses_reached():
    class FakeHTTPError(Exception):
        def __init__(self, message: str, status: int | None = None):
            super().__init__(message)
            self.status = status

    class FakeSearch:
        def __init__(self, query: str, max_results: int):
            self.query = query
            self.max_results = max_results

    fake_arxiv = SimpleNamespace(HTTPError=FakeHTTPError, Search=FakeSearch)
    fake_client = MagicMock()
    fake_client.results.side_effect = FakeHTTPError("HTTP 429", status=429)

    client = ArXivClient(
        retry_config=APIRetryConfig(max_retries=5),
        rate_limit_config=APIRateLimitConfig(
            pause_on_429_minutes=2,
            max_429_pauses=2,
        ),
    )
    client._client = fake_client

    with patch.dict(sys.modules, {"arxiv": fake_arxiv}):
        with patch(
            "skg_pipeline.modules.stage2_secondary.arxiv_enrichment.client.time.sleep"
        ) as mock_sleep:
            with pytest.raises(
                ArxivRateLimitExceededError, match="Max 429 pauses exceeded"
            ):
                client._search_with_retry("test query", max_results=3)

    assert fake_client.results.call_count == 2
    assert mock_sleep.call_count == 2
    mock_sleep.assert_called_with(120)


def test_search_with_retry_emits_retry_and_exhausted_events(caplog):
    class FakeHTTPError(Exception):
        def __init__(self, message: str, status: int | None = None):
            super().__init__(message)
            self.status = status

    class FakeSearch:
        def __init__(self, query: str, max_results: int):
            self.query = query
            self.max_results = max_results

    fake_arxiv = SimpleNamespace(HTTPError=FakeHTTPError, Search=FakeSearch)
    fake_client = MagicMock()
    fake_client.results.side_effect = FakeHTTPError("HTTP 500", status=500)

    client = ArXivClient(
        retry_config=APIRetryConfig(max_retries=1),
        rate_limit_config=APIRateLimitConfig(),
    )
    client._client = fake_client

    with patch.dict(sys.modules, {"arxiv": fake_arxiv}):
        with patch(
            "skg_pipeline.modules.stage2_secondary.arxiv_enrichment.client.time.sleep"
        ):
            with pytest.raises(FakeHTTPError):
                client._search_with_retry("retry me", max_results=2)

    events = [getattr(record, "event", None) for record in caplog.records]
    assert "stage2_arxiv_enrichment_search_retrying" in events
    assert "stage2_arxiv_enrichment_search_retry_exhausted" in events
