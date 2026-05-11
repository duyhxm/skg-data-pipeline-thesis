from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from skg_pipeline.infrastructure.adapters.connectors.arxiv.client import ArXivClient


def test_mock_propagation() -> None:
    """Test Mock Propagation: Inject seeded_candidates and verify it answers from local dict."""
    seeded = {
        'ti:"attention is all you need"': [
            {"entry_id": "123", "title": "Seed Mock Data"}
        ]
    }

    client = ArXivClient(seeded_candidates=seeded, use_live_api=False)

    with patch(
        "skg_pipeline.infrastructure.adapters.connectors.arxiv.client.arxiv.Client"
    ) as mock_arxiv:
        strategies = list(
            client.search_strategies(
                title="attention is all you need",
                authors=[],
            )
        )

        assert mock_arxiv.call_count == 0, "Should not hit live API"

        # Verify it yielded the seeded data
        assert len(strategies) >= 1
        name, results = strategies[0]

        assert results == [{"entry_id": "123", "title": "Seed Mock Data"}]
        assert name == "exact_title_only"


def test_retry_transparency() -> None:
    """Test Retry Transparency: Mock _search_once to raise Exception."""

    # Configure retry logic for fast testing
    policy = {
        "retry": {
            "max_retries": 2,
            "initial_delay_seconds": 0.0,
            "backoff_factor": 1.0,
            "max_delay_seconds": 0.0,
        }
    }

    client = ArXivClient(use_live_api=True, search_policy=policy)

    call_count = 0

    def mock_search_once(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal call_count
        call_count += 1
        raise Exception(f"Fake Network Error {call_count}")

    with patch.object(client, "_search_once", side_effect=mock_search_once):
        with pytest.raises(Exception, match="Fake Network Error 3"):
            list(client.search_strategies(title="retry test title", authors=[]))

        assert (
            call_count == 3
        ), "Operation should be attempted 1 (initial) + 2 (retries) = 3 times."


def test_search_strategies_order() -> None:
    """Ensure search strategy order follows Priority 1..4 based on title and author."""
    client = ArXivClient(use_live_api=False)

    generator = client.search_strategies(
        title="Test: Title!",
        authors=[{"lastname": "Smith", "name": "John Smith"}],
    )

    strategies = [s for s, _ in generator]

    # Priority order matching specific strings
    assert strategies == [
        "exact_title_first_author",
        "exact_title_only",
        "normalized_title_first_author",
        "normalized_title_only",
    ]
