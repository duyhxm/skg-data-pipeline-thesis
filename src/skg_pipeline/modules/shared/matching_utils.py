"""Shared matching utilities for title/author gestalt matching across pipeline modules.

These functions are extracted from `arxiv_enrichment/matcher.py` and are designed
to be reusable by any module that needs fuzzy string matching or author name parsing,
including `citation_matching` in Stage 5.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

LASTNAME_PREFIXES: set[str] = {
    "al",
    "de",
    "del",
    "della",
    "den",
    "der",
    "di",
    "la",
    "le",
    "st",
    "van",
    "von",
}


def normalize_title(title: str) -> str:
    """Normalize a title by lowercasing and stripping all non-alphanumeric characters.

    Args:
        title: The raw title string. May be None or empty.

    Returns:
        Normalized string containing only lowercase alphanumeric characters,
        or an empty string if input is None or empty.
    """
    lowered = str(title or "").lower()
    return re.sub(r"[^a-z0-9]+", "", lowered)


def title_similarity(source_title: str, candidate_title: str) -> float:
    """Compute gestalt similarity ratio between two titles.

    Uses SequenceMatcher.ratio() on normalized titles.
    Handles edge cases: both empty → 1.0; one empty → 0.0.

    Args:
        source_title: The reference title.
        candidate_title: The candidate title to compare against.

    Returns:
        Similarity score in range [0.0, 1.0].
    """
    left = normalize_title(source_title)
    right = normalize_title(candidate_title)
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def extract_author_name(author: str | dict | Any) -> str:
    """Extract the full name string from an author representation.

    Accepts either a plain string or a dict with a ``"name"`` key.

    Args:
        author: An author represented as a string or ``{"name": "..."}`` mapping.

    Returns:
        The stripped author name string, or an empty string if extraction fails.
    """
    if isinstance(author, str):
        return author.strip()
    if isinstance(author, dict):
        name = author.get("name")
        if isinstance(name, str):
            return name.strip()
    return ""


def lastname(author: str | dict | Any) -> str:
    """Extract the normalized last name from an author, handling family-name prefixes.

    Recognises prefixes such as "van", "von", "de", "der", "della", etc.
    Walks backward through name tokens and collects all consecutive prefix tokens
    before the family name core.

    Args:
        author: An author represented as a string or ``{"name": "..."}`` mapping.

    Returns:
        Lowercase last name including recognised prefix tokens (e.g.
        ``"van der waals"``, ``"smith"``), or an empty string if the name
        cannot be parsed.

    Examples:
        >>> lastname("John Smith")
        'smith'
        >>> lastname("van der Waals")
        'van der waals'
        >>> lastname("Alice van Rossum")
        'van rossum'
    """
    name = extract_author_name(author)
    if not name:
        return ""

    parts = [p for p in re.split(r"\s+", name.strip()) if p]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0].lower()

    # Walk backward collecting prefix tokens, then the family-name core.
    idx = len(parts) - 1
    last = parts[idx].lower()
    collected: list[str] = [last]
    idx -= 1
    while idx >= 0:
        cleaned = parts[idx].lower().rstrip(".")
        if cleaned not in LASTNAME_PREFIXES:
            break
        collected.insert(0, cleaned)
        idx -= 1

    return " ".join(collected)


def author_lastnames(authors: list | Any) -> set[str]:
    """Extract the set of normalized last names from a list of authors.

    Args:
        authors: A list of author representations (strings or dicts).

    Returns:
        A set of lowercase last-name strings (empty set if input is not a list
        or all authors have empty names).
    """
    if not isinstance(authors, list):
        return set()
    return {ln for ln in (lastname(a) for a in authors) if ln}


def author_overlap_score(
    source_authors: list | Any,
    candidate_authors: list | Any,
) -> float:
    """Compute author overlap coefficient between two author lists.

    Uses the overlap coefficient: ``|A ∩ B| / min(|A|, |B|)``.
    This is resilient to "et al." truncations — if a citation lists 1 author
    and the database record lists 10, and that 1 author appears in the 10,
    the score is ``1.0``.

    Args:
        source_authors: Authors from the source reference.
        candidate_authors: Authors from the candidate record.

    Returns:
        Overlap score in range [0.0, 1.0]. Returns 0.0 if either list is
        empty or yields no valid last names.
    """
    source_lastnames = author_lastnames(source_authors)
    candidate_lastnames = author_lastnames(candidate_authors)
    if not source_lastnames or not candidate_lastnames:
        return 0.0

    denominator = min(len(source_lastnames), len(candidate_lastnames))
    if denominator == 0:
        return 0.0

    intersection = source_lastnames.intersection(candidate_lastnames)
    return len(intersection) / denominator


def classify_venue(
    venue_name: str | None,
    internal_venues: dict,
) -> str | None:
    """Classify a reference's venue against configured internal venue profiles.

    Uses word-boundary regex matching by default to avoid false positives
    (e.g. ``"nips"`` should not match ``"manipulative"``).  Falls back to
    simple substring matching when the profile's ``match_mode`` is
    ``"substring"``.

    .. note::
        Callers should guard against ``None``/empty input before calling
        this function, as the contract interpretation of ``None`` depends on
        the pre-filter policy of the calling module.  When called with
        ``None`` or empty string, this function returns ``None`` as a
        defensive default.

    Args:
        venue_name: Extracted venue name from a reference.
        internal_venues: Dict keyed by venue key (e.g. ``"neurips"``) with
            each value containing ``match_keywords`` (list of str) and
            optional ``match_mode`` (``"word_boundary"`` or ``"substring"``).

    Returns:
        The matching venue key string (e.g. ``"neurips"``) if a keyword
        matches, or ``None`` if no match is found.

    Examples:
        >>> cfg = {"neurips": {"match_keywords": ["neurips", "nips"], "match_mode": "word_boundary"}}
        >>> classify_venue("NeurIPS 2023", cfg)
        'neurips'
        >>> classify_venue("manipulative", cfg)
        None
        >>> classify_venue(None, cfg)
        None
        >>> classify_venue("", cfg)
        None
    """
    if not venue_name:
        return None

    normalized = venue_name.lower()

    for venue_key, profile in internal_venues.items():
        keywords: list = profile.get("match_keywords", [])
        mode: str = profile.get("match_mode", "word_boundary")

        for keyword in keywords:
            kw_lower = keyword.lower()
            if mode == "word_boundary":
                if re.search(r"\b" + re.escape(kw_lower) + r"\b", normalized):
                    return venue_key
            else:
                if kw_lower in normalized:
                    return venue_key

    return None
