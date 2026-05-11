"""
Purpose: Shared deterministic metrics for quality experiment runners.
Lifecycle: PERMANENT
"""

from __future__ import annotations


def fraction_non_empty(values: list[str]) -> float:
    """Compute the share of non-empty strings in a deterministic way."""

    if not values:
        return 0.0

    non_empty_count = sum(1 for value in values if value.strip())
    return non_empty_count / len(values)
