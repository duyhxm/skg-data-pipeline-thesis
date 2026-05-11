from __future__ import annotations

from skg_pipeline.modules.stage5_semantic_extraction.affiliation_matching import (
    normalize_author_name,
)


def test_normalize_author_name_removes_diacritics_and_punctuation() -> None:
    assert normalize_author_name(" José García-López ") == "jose garcialopez"


def test_normalize_author_name_collapses_whitespace_and_lowercases() -> None:
    assert normalize_author_name("  Alice   VAN   PELT  ") == "alice van pelt"


def test_normalize_author_name_transliterates_cjk_text() -> None:
    assert normalize_author_name("王 小明") == "wang xiao ming"


def test_normalize_author_name_supports_mononyms() -> None:
    assert normalize_author_name("Madonna") == "madonna"
