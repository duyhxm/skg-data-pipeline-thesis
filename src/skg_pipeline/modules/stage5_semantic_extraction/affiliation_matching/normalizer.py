"""Deterministic normalization helpers for affiliation matching."""

from __future__ import annotations

import re

from unidecode import unidecode

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_RE = re.compile(r"[^\w\s]")


def normalize_author_name(name: str) -> str:
    """Normalize author names for deterministic string comparison."""
    normalized = unidecode(str(name).strip())
    normalized = normalized.lower()
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    normalized = _PUNCTUATION_RE.sub("", normalized)
    return normalized.strip()
