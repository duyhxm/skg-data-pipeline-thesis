"""Citation matching module for Stage 5 — Semantic Extraction."""

from .matcher import CitationMatcher, PaperIndexEntry
from .worker import CitationMatchingWorker

__all__ = [
    "CitationMatcher",
    "CitationMatchingWorker",
    "PaperIndexEntry",
]
