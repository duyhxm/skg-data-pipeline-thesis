import json
from pathlib import Path

from skg_pipeline.modules.stage2_secondary.arxiv_enrichment.matcher import ArXivMatcher


def _load_fixture(name: str):
    fixture_path = Path("tests/fixtures/arxiv") / name
    with fixture_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


class _FakeClient:
    def __init__(self, candidates):
        self._candidates = candidates

    def search_strategies(self, title, authors):
        del title, authors
        yield from self._candidates


def test_exact_match_early_stop():
    candidate = {
        "title": "Attention Is All You Need",
        "authors": ["Ashish Vaswani", "Noam Shazeer"],
        "search_strategy": "exact_title_and_first_author",
    }
    matcher = ArXivMatcher(client=_FakeClient([candidate]))

    result = matcher.match(
        source_record={
            "core_title": "Attention Is All You Need",
            "core_authors": ["Ashish Vaswani", "Noam Shazeer"],
        }
    )

    assert result["match_status"] == "MATCHED"
    assert result["scores"]["final_score"] == 1.0
    assert result["strategy_used"] == "exact_title_and_first_author"


def test_fuzzy_match_author_overlap():
    matcher = ArXivMatcher(client=_FakeClient([]))
    source_authors = ["Alice van Rossum", "Bob Lee", "Carol Diaz"]
    candidate_authors = [
        "Alice van Rossum",
        "Bob Lee",
        "Carol Diaz",
        "Dan Kim",
        "Eve Chen",
        "Frank Wu",
        "Grace Hall",
        "Helen Park",
        "Ivan Young",
        "Jack Ma",
    ]

    overlap = matcher._author_similarity(source_authors, candidate_authors)

    assert matcher._lastname("Alice van Rossum") == "van rossum"
    assert overlap == 1.0


def test_ambiguous_margin_trigger():
    ambiguous_candidates = _load_fixture("mock_arxiv_result_ambiguous.json")
    matcher = ArXivMatcher(
        client=_FakeClient(ambiguous_candidates),
        early_stop_threshold=0.99,
        ambiguous_margin=0.03,
    )

    score_stream = iter(
        [
            {
                "title_similarity": 0.90,
                "author_similarity": 0.83,
                "final_score": 0.88,
            },
            {
                "title_similarity": 0.89,
                "author_similarity": 0.80,
                "final_score": 0.86,
            },
        ]
    )
    matcher._score_candidate = (  # type: ignore[method-assign]
        lambda source_title, source_authors, candidate, cfg: next(score_stream)
    )

    result = matcher.match(
        source_record={
            "core_title": "Graph Neural Models for Scientific Papers",
            "core_authors": ["Alice Smith", "Bob Lee", "Carol Chen"],
        }
    )

    assert result["match_status"] == "AMBIGUOUS"
    assert result["scores"]["final_score"] == 0.88
