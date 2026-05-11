"""Unit tests for shared matching utilities."""

from __future__ import annotations

import pytest

from skg_pipeline.modules.shared.matching_utils import (
    author_lastnames,
    author_overlap_score,
    classify_venue,
    extract_author_name,
    lastname,
    normalize_title,
    title_similarity,
)


# --------------------------------------------------------------------------- #
# normalize_title
# --------------------------------------------------------------------------- #

class TestNormalizeTitle:
    """Tests for normalize_title()."""

    def test_basic(self):
        """Simple title is lowercased and stripped of non-alphanumeric."""
        assert normalize_title("Hello World") == "helloworld"

    def test_with_punctuation(self):
        """Punctuation and special chars are removed."""
        assert normalize_title("Attention, Is All You Need!") == "attentionisallyouneed"

    def test_with_spaces(self):
        """Extra whitespace is collapsed during normalization."""
        assert normalize_title("  Deep   Learning  ") == "deeplearning"

    def test_empty_string(self):
        """Empty input returns empty string."""
        assert normalize_title("") == ""

    def test_none_input(self):
        """None input returns empty string."""
        assert normalize_title(None) == ""


# --------------------------------------------------------------------------- #
# title_similarity
# --------------------------------------------------------------------------- #

class TestTitleSimilarity:
    """Tests for title_similarity()."""

    def test_exact_match(self):
        """Identical titles produce score of 1.0."""
        assert title_similarity("Attention Is All You Need",
                                "Attention Is All You Need") == 1.0

    def test_partial_match(self):
        """Similar but not identical titles score between 0 and 1."""
        score = title_similarity(
            "Attention Is All You Need",
            "Attention Is All We Need",
        )
        assert 0.5 < score < 1.0

    def test_completely_different(self):
        """Totally unrelated titles score near 0.0."""
        score = title_similarity("Deep Learning", "Quantum Computing")
        assert score < 0.3

    def test_both_empty(self):
        """Both titles empty → 1.0 (identical emptiness)."""
        assert title_similarity("", "") == 1.0

    def test_one_empty(self):
        """One title empty, other non-empty → 0.0."""
        assert title_similarity("Attention", "") == 0.0
        assert title_similarity("", "Attention") == 0.0

    def test_case_insensitive(self):
        """Casing difference is ignored."""
        assert title_similarity("ATTENTION IS ALL YOU NEED",
                                "attention is all you need") == 1.0


# --------------------------------------------------------------------------- #
# extract_author_name
# --------------------------------------------------------------------------- #

class TestExtractAuthorName:
    """Tests for extract_author_name()."""

    def test_plain_string(self):
        """Plain string author is returned stripped."""
        assert extract_author_name("  John Smith  ") == "John Smith"

    def test_dict_name(self):
        """Dict with 'name' key is extracted."""
        assert extract_author_name({"name": "Jane Doe"}) == "Jane Doe"

    def test_dict_with_extra_keys(self):
        """Only the 'name' key matters from dict."""
        assert extract_author_name(
            {"name": "Alice", "affiliation": "MIT"},
        ) == "Alice"

    def test_dict_missing_name(self):
        """Dict without 'name' returns empty string."""
        assert extract_author_name({"id": 1}) == ""

    def test_dict_name_not_string(self):
        """Dict with non-string 'name' returns empty string."""
        assert extract_author_name({"name": 123}) == ""

    def test_none_input(self):
        """None returns empty string."""
        assert extract_author_name(None) == ""


# --------------------------------------------------------------------------- #
# lastname
# --------------------------------------------------------------------------- #

class TestLastname:
    """Tests for lastname()."""

    def test_simple_lastname(self):
        """Plain first+last name returns only the last name, lowercased."""
        assert lastname("John Smith") == "smith"

    def test_single_name(self):
        """Single-word name is treated as the last name."""
        assert lastname("Einstein") == "einstein"

    def test_prefix_van(self):
        """'van' prefix is included in the last name."""
        assert lastname("Alice van Rossum") == "van rossum"

    def test_multi_prefix_van_der(self):
        """Multiple consecutive prefix tokens are collected."""
        assert lastname("van der Waals") == "van der waals"

    def test_prefix_de(self):
        """'de' prefix is recognised."""
        assert lastname("Maria de Silva") == "de silva"

    def test_prefix_von(self):
        """'von' prefix is recognised."""
        assert lastname("von Neumann") == "von neumann"

    def test_dict_author(self):
        """Dict author representation works."""
        assert lastname({"name": "John Smith"}) == "smith"

    def test_hyphenated_name(self):
        """Hyphenated name is treated as a single token."""
        assert lastname("Vaswani-Shazeer") == "vaswani-shazeer"

    def test_empty_name(self):
        """Empty name returns empty string."""
        assert lastname("") == ""

    def test_none_author(self):
        """None author returns empty string."""
        assert lastname(None) == ""

    def test_prefix_with_trailing_dot(self):
        """Prefix with trailing dot is recognised."""
        assert lastname("Jan van. Rossum") == "van rossum"


# --------------------------------------------------------------------------- #
# author_lastnames
# --------------------------------------------------------------------------- #

class TestAuthorLastnames:
    """Tests for author_lastnames()."""

    def test_basic_list(self):
        """Returns a set of last names for a list of author strings."""
        result = author_lastnames(["John Smith", "Jane Doe"])
        assert result == {"smith", "doe"}

    def test_empty_list(self):
        """Empty list returns empty set."""
        assert author_lastnames([]) == set()

    def test_non_list_input(self):
        """Non-list input returns empty set."""
        assert author_lastnames("not a list") == set()
        assert author_lastnames(None) == set()

    def test_empty_name_author(self):
        """Authors with empty names are filtered out."""
        result = author_lastnames(["John Smith", "", "  "])
        assert result == {"smith"}


# --------------------------------------------------------------------------- #
# author_overlap_score
# --------------------------------------------------------------------------- #

class TestAuthorOverlapScore:
    """Tests for author_overlap_score()."""

    def test_full_overlap(self):
        """Identical author sets → 1.0."""
        score = author_overlap_score(
            ["John Smith", "Jane Doe"],
            ["John Smith", "Jane Doe"],
        )
        assert score == 1.0

    def test_partial_overlap(self):
        """Half overlap → 0.5."""
        score = author_overlap_score(
            ["John Smith", "Jane Doe"],
            ["John Smith", "Bob Lee"],
        )
        assert score == 0.5

    def test_et_al_scenario(self):
        """1 author vs 10 where the 1 is present → 1.0 (resilient to et al.)."""
        source = ["Ashish Vaswani"]
        candidate = [
            "Ashish Vaswani", "Noam Shazeer", "Niki Parmar",
            "Jakob Uszkoreit", "Llion Jones", "Aidan N. Gomez",
            "Lukasz Kaiser", "Illia Polosukhin", "Jordan Lee",
            "Catherine Chen",
        ]
        score = author_overlap_score(source, candidate)
        assert score == 1.0

    def test_zero_overlap(self):
        """No common last names → 0.0."""
        score = author_overlap_score(
            ["Alice Smith"],
            ["Bob Jones"],
        )
        assert score == 0.0

    def test_both_empty(self):
        """Both lists empty → 0.0."""
        assert author_overlap_score([], []) == 0.0

    def test_one_empty(self):
        """One list empty → 0.0."""
        assert author_overlap_score(["John Smith"], []) == 0.0
        assert author_overlap_score([], ["John Smith"]) == 0.0

    def test_with_prefix_lastnames(self):
        """Overlap is computed on prefixed last names."""
        score = author_overlap_score(
            ["Alice van Rossum"],
            ["Alice van Rossum", "Bob Lee"],
        )
        assert score == 1.0  # "van rossum" appears in both sets


# --------------------------------------------------------------------------- #
# classify_venue
# --------------------------------------------------------------------------- #

class TestClassifyVenue:
    """Tests for classify_venue()."""

    @pytest.fixture
    def venue_config(self):
        """Standard venue config for testing."""
        return {
            "neurips": {
                "match_keywords": [
                    "neurips",
                    "nips",
                    "advances in neural information processing systems",
                    "neural information processing systems",
                ],
                "match_mode": "word_boundary",
            },
            "iclr": {
                "match_keywords": [
                    "iclr",
                    "international conference on learning representations",
                ],
                "match_mode": "word_boundary",
            },
        }

    def test_exact_neurips_match(self, venue_config):
        """'NeurIPS' matches the neurips venue key."""
        assert classify_venue("NeurIPS", venue_config) == "neurips"

    def test_nips_keyword_match(self, venue_config):
        """'NIPS' keyword matches neurips."""
        assert classify_venue("NIPS 2023", venue_config) == "neurips"

    def test_word_boundary_prevents_false_positive(self, venue_config):
        """'nips' inside 'manipulative' should NOT match (word boundary)."""
        assert classify_venue("manipulative", venue_config) is None

    def test_null_venue_returns_none(self, venue_config):
        """None venue returns None."""
        assert classify_venue(None, venue_config) is None

    def test_empty_venue_returns_none(self, venue_config):
        """Empty string venue returns None."""
        assert classify_venue("", venue_config) is None

    def test_venue_not_in_config(self, venue_config):
        """A venue not in the config returns None."""
        assert classify_venue("ICML 2023", venue_config) is None

    def test_case_insensitive_matching(self, venue_config):
        """Venue matching is case-insensitive."""
        assert classify_venue("nEuRiPs 2023", venue_config) == "neurips"

    def test_iclr_match(self, venue_config):
        """ICLR venue matches its key."""
        assert classify_venue("ICLR 2024", venue_config) == "iclr"

    def test_substring_mode(self):
        """Substring match_mode falls back to simple 'in' check."""
        config = {
            "test_venue": {
                "match_keywords": ["test"],
                "match_mode": "substring",
            },
        }
        # "test" is a substring of "testing"
        assert classify_venue("testing conference", config) == "test_venue"

    def test_substring_mode_no_false_positive_word_boundary(self):
        """Substring mode does NOT use word boundary — 'test' matches 'testing'."""
        config = {
            "test_venue": {
                "match_keywords": ["test"],
                "match_mode": "substring",
            },
        }
        assert classify_venue("testing conference", config) == "test_venue"

    def test_default_match_mode_is_word_boundary(self):
        """When match_mode is omitted, word_boundary is the default."""
        config = {
            "neurips": {
                "match_keywords": ["nips"],
            },
        }
        assert classify_venue("nips conference", config) == "neurips"
        assert classify_venue("manipulative", config) is None

    def test_multi_word_keyword(self, venue_config):
        """Multi-word keyword like 'neural information processing systems' matches."""
        assert classify_venue(
            "Advances in Neural Information Processing Systems",
            venue_config,
        ) == "neurips"
