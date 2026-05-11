"""Affiliation matching module package."""

from .normalizer import normalize_author_name
from .strategies import (
    ExactMatchStrategy,
    FuzzyMatchStrategy,
    MatchResult,
    PositionalHeuristicStrategy,
)
from .worker import AffiliationMatchingWorker

__all__ = [
    "normalize_author_name",
    "MatchResult",
    "ExactMatchStrategy",
    "FuzzyMatchStrategy",
    "PositionalHeuristicStrategy",
    "AffiliationMatchingWorker",
]
