from __future__ import annotations

from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.normalizer import (
    normalize_country,
)


def test_normalize_country_maps_usa_to_united_states() -> None:
    assert normalize_country("USA") == "United States"
    assert normalize_country("US") == "United States"


def test_normalize_country_keeps_full_name_unchanged() -> None:
    assert normalize_country("United States") == "United States"


def test_normalize_country_none_stays_none() -> None:
    assert normalize_country(None) is None


def test_normalize_country_unknown_returns_original_trimmed() -> None:
    assert normalize_country("  Neverland  ") == "Neverland"


def test_normalize_country_is_idempotent() -> None:
    normalized = normalize_country("USA")
    assert normalized == "United States"
    assert normalize_country(normalized) == normalized

