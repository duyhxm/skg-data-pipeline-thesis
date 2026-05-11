from __future__ import annotations

from skg_pipeline.modules.stage5_semantic_extraction.affiliation_matching import (
    ExactMatchStrategy,
    FuzzyMatchStrategy,
    PositionalHeuristicStrategy,
    normalize_author_name,
)


def test_exact_match_returns_perfect_confidence_for_normalized_names() -> None:
    strategy = ExactMatchStrategy()

    matches = strategy.match(
        [normalize_author_name(" José García ")],
        [normalize_author_name("jose garcia")],
        excluded_extracted=set(),
        excluded_core=set(),
    )

    assert len(matches) == 1
    assert matches[0].extracted_author_index == 0
    assert matches[0].core_author_index == 0
    assert matches[0].confidence == 1.0
    assert matches[0].strategy == "exact_match"


def test_exact_match_returns_empty_when_no_names_match() -> None:
    strategy = ExactMatchStrategy()

    matches = strategy.match(
        ["alice"],
        ["bob"],
        excluded_extracted=set(),
        excluded_core=set(),
    )

    assert matches == []


def test_exact_match_respects_exclusions_without_mutating_inputs() -> None:
    strategy = ExactMatchStrategy()
    excluded_extracted = {0}
    excluded_core = {1}

    matches = strategy.match(
        ["alice", "bob"],
        ["alice", "bob"],
        excluded_extracted=excluded_extracted,
        excluded_core=excluded_core,
    )

    assert matches == []
    assert excluded_extracted == {0}
    assert excluded_core == {1}


def test_fuzzy_match_accepts_scores_at_or_above_threshold() -> None:
    strategy = FuzzyMatchStrategy(threshold=0.85)

    matches = strategy.match(
        ["john smith"],
        ["john smyth"],
        excluded_extracted=set(),
        excluded_core=set(),
    )

    assert len(matches) == 1
    assert matches[0].strategy == "fuzzy_match"
    assert matches[0].confidence >= 0.85


def test_fuzzy_match_rejects_scores_below_threshold() -> None:
    strategy = FuzzyMatchStrategy(threshold=0.95)

    matches = strategy.match(
        ["john smith"],
        ["john smyth"],
        excluded_extracted=set(),
        excluded_core=set(),
    )

    assert matches == []


def test_fuzzy_match_uses_greedy_one_to_one_assignment() -> None:
    strategy = FuzzyMatchStrategy(threshold=0.7)

    matches = strategy.match(
        ["john smith", "jon smith"],
        ["john smith"],
        excluded_extracted=set(),
        excluded_core=set(),
    )

    assert len(matches) == 1
    assert matches[0].extracted_author_index == 0
    assert matches[0].core_author_index == 0


def test_fuzzy_match_breaks_ties_deterministically() -> None:
    strategy = FuzzyMatchStrategy(threshold=1.0)

    matches = strategy.match(
        ["same name", "same name"],
        ["same name", "same name"],
        excluded_extracted=set(),
        excluded_core=set(),
    )

    assert [(match.extracted_author_index, match.core_author_index) for match in matches] == [
        (0, 0),
        (1, 1),
    ]


def test_fuzzy_match_skips_excluded_indices() -> None:
    strategy = FuzzyMatchStrategy(threshold=0.8)
    excluded_extracted = {0}
    excluded_core = {0}

    matches = strategy.match(
        ["john smith", "alice doe"],
        ["john smith", "alice doe"],
        excluded_extracted=excluded_extracted,
        excluded_core=excluded_core,
    )

    assert len(matches) == 1
    assert matches[0].extracted_author_index == 1
    assert matches[0].core_author_index == 1
    assert excluded_extracted == {0}
    assert excluded_core == {0}


def test_positional_strategy_matches_remaining_authors_in_order() -> None:
    strategy = PositionalHeuristicStrategy(confidence=0.6, min_similarity=0.5)

    matches = strategy.match(
        ["already matched", "john smyth", "alice jonson"],
        ["already matched", "john smith", "alice johnson"],
        excluded_extracted={0},
        excluded_core={0},
    )

    assert [(match.extracted_author_index, match.core_author_index) for match in matches] == [
        (1, 1),
        (2, 2),
    ]
    assert all(match.confidence == 0.6 for match in matches)
    assert all(match.strategy == "positional_heuristic" for match in matches)


def test_positional_strategy_returns_no_match_for_unequal_remaining_lengths() -> None:
    strategy = PositionalHeuristicStrategy()

    matches = strategy.match(
        ["alice", "bob"],
        ["alice"],
        excluded_extracted=set(),
        excluded_core=set(),
    )

    assert matches == []


def test_positional_strategy_returns_no_match_when_similarity_guard_fails() -> None:
    strategy = PositionalHeuristicStrategy(min_similarity=0.6)

    matches = strategy.match(
        ["alice", "totally different"],
        ["alice", "bob"],
        excluded_extracted=set(),
        excluded_core=set(),
    )

    assert matches == []
