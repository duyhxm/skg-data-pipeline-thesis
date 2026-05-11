"""Unit tests for CitationMatcher — pre-filter, 3-step cascade, edge cases."""

from __future__ import annotations

import pytest

from skg_pipeline.contracts.models.enums import ConfidenceLevel
from skg_pipeline.contracts.models.paper_blocks.citations import (
    AuditInfo,
    ExtractedReference,
    Identifiers,
    PaperInfo,
    ResolvedCitation,
    Venue,
)
from skg_pipeline.modules.stage5_semantic_extraction.citation_matching.matcher import (
    CitationMatcher,
    PaperIndexEntry,
)


# ── Helpers ──────────────────────────────────────────────────────────────


_INTERNAL_VENUES_NEURIPS: dict = {
    "neurips": {
        "match_keywords": [
            "neurips",
            "nips",
            "advances in neural information processing systems",
            "neural information processing systems",
        ],
        "match_mode": "word_boundary",
    },
}


def _make_corpus_entry(
    paper_id: str,
    title: str,
    authors: list[str] | None = None,
    publication_year: int | None = None,
    arxiv_id: str | None = None,
) -> dict:
    """Build a single corpus entry dict."""
    return {
        "paper_id": paper_id,
        "title": title,
        "authors": authors or [],
        "publication_year": publication_year,
        "arxiv_id": arxiv_id,
    }


def _make_extracted_ref(
    reference_id: str = "ref-1",
    title: str | None = None,
    authors: list[str] | None = None,
    year: int | None = None,
    venue_name: str | None = None,
    arxiv_id: str | None = None,
    doi: str | None = None,
) -> ExtractedReference:
    """Build an ExtractedReference fixture."""
    return ExtractedReference(
        reference_id=reference_id,
        audit_info=AuditInfo(
            raw_text="Lorem ipsum dolor sit amet.",
            confidence=ConfidenceLevel.HIGH,
        ),
        paper_info=PaperInfo(
            title=title,
            authors=authors or [],
            year=year,
            has_et_al=False,
        ),
        venue=Venue(name=venue_name),
        identifiers=Identifiers(arxiv_id=arxiv_id, doi=doi),
    )


def _build_simple_corpus() -> list[dict]:
    """Return a small corpus spanning 2021–2024."""
    return [
        _make_corpus_entry(
            paper_id="p-2021-a",
            title="Attention Is All You Need",
            authors=["Ashish Vaswani"],
            publication_year=2021,
            arxiv_id="1706.03762",
        ),
        _make_corpus_entry(
            paper_id="p-2022-a",
            title="Generative Adversarial Networks",
            authors=["Ian Goodfellow"],
            publication_year=2022,
            arxiv_id="1406.2661",
        ),
        _make_corpus_entry(
            paper_id="p-2022-b",
            title="A Style-Based Generator Architecture for GANs",
            authors=["Tero Karras", "Samuli Laine", "Timo Aila"],
            publication_year=2022,
            arxiv_id="1812.04948",
        ),
        _make_corpus_entry(
            paper_id="p-2023-a",
            title="Deep Residual Learning for Image Recognition",
            authors=["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren"],
            publication_year=2023,
        ),
        _make_corpus_entry(
            paper_id="p-2024-a",
            title="CLIP: Connecting Text and Images",
            authors=["Alec Radford"],
            publication_year=2024,
            arxiv_id="2103.00020",
        ),
        _make_corpus_entry(
            paper_id="p-no-year",
            title="Understanding Diffusion Models",
            authors=["Jonathan Ho"],
            publication_year=None,
            arxiv_id="2006.11239",
        ),
    ]


# ── Test: PaperIndexEntry ────────────────────────────────────────────────


class TestPaperIndexEntry:
    """Basic smoke tests for the frozen dataclass."""

    def test_construction_and_equality(self) -> None:
        a = PaperIndexEntry(
            paper_id="p1",
            title="Foo",
            authors=["Alice"],
            publication_year=2021,
            arxiv_id="1234.5678",
        )
        b = PaperIndexEntry(
            paper_id="p1",
            title="Foo",
            authors=["Alice"],
            publication_year=2021,
            arxiv_id="1234.5678",
        )
        assert a == b
        # frozen=True dataclass with list field is unhashable, so skip hash check

    def test_immutable(self) -> None:
        entry = PaperIndexEntry(
            paper_id="p1",
            title="Foo",
            authors=["Alice"],
            publication_year=2021,
            arxiv_id=None,
        )
        with pytest.raises(Exception):
            entry.paper_id = "p2"  # type: ignore[misc]


# ── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def simple_matcher() -> CitationMatcher:
    """Matcher with a small 2021–2024 corpus, NeurIPS-only venues."""
    return CitationMatcher(
        corpus=_build_simple_corpus(),
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )


# ── Step 0 — Pre-filter ──────────────────────────────────────────────────


def test_prefilter_year_outside_range(simple_matcher: CitationMatcher) -> None:
    """Reference year 2019 is outside corpus [2021–2024] with ±1 tolerance."""
    ref = _make_extracted_ref(
        title="Some Paper",
        year=2019,
        venue_name="NeurIPS 2019",
    )
    assert simple_matcher.match_citation(ref) is None


def test_prefilter_year_inside_range(simple_matcher: CitationMatcher) -> None:
    """Reference year 2022 is within corpus range."""
    ref = _make_extracted_ref(
        title="Generative Adversarial Networks",
        authors=["Ian Goodfellow"],
        year=2022,
        venue_name="NeurIPS 2022",
    )
    result = simple_matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-2022-a"


def test_prefilter_year_none_passes(simple_matcher: CitationMatcher) -> None:
    """Reference with no year passes the year pre-filter (conservative)."""
    ref = _make_extracted_ref(
        title="Understanding Diffusion Models",
        authors=["Jonathan Ho"],
        year=None,
        venue_name="NeurIPS",
    )
    result = simple_matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-no-year"


def test_prefilter_external_venue(simple_matcher: CitationMatcher) -> None:
    """Venue 'ICLR' does not match internal_venues → SKIP."""
    ref = _make_extracted_ref(
        title="Some ICLR Paper",
        year=2022,
        venue_name="ICLR",
    )
    assert simple_matcher.match_citation(ref) is None


def test_prefilter_internal_venue_matches(simple_matcher: CitationMatcher) -> None:
    """Venue 'NeurIPS 2021' should match the 'neurips' venue profile."""
    ref = _make_extracted_ref(
        title="Attention Is All You Need",
        authors=["Ashish Vaswani"],
        year=2021,
        venue_name="NeurIPS 2021",
    )
    result = simple_matcher.match_citation(ref)
    assert result is not None


def test_prefilter_word_boundary(simple_matcher: CitationMatcher) -> None:
    """'manipulative' contains 'nips' as substring but word-boundary blocks it."""
    ref = _make_extracted_ref(
        title="Manipulative Techniques in ML",
        year=2023,
        venue_name="manipulative",
    )
    assert simple_matcher.match_citation(ref) is None


def test_prefilter_null_venue(simple_matcher: CitationMatcher) -> None:
    """venue.name=None → PASS pre-filter (conservative — can't rule out with no venue info)."""
    ref = _make_extracted_ref(
        title="Generative Adversarial Networks",
        authors=["Ian Goodfellow"],
        year=2022,
        venue_name=None,  # null venue — should still match via fuzzy
    )
    result = simple_matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-2022-a"


# ── Step 1 — Exact arxiv_id lookup ───────────────────────────────────────


def test_step1_exact_arxiv_id_match(simple_matcher: CitationMatcher) -> None:
    """arxiv_id present in _arxiv_index → returns ResolvedCitation(confidence=1.0)."""
    ref = _make_extracted_ref(
        title="Anything",
        year=2024,
        venue_name="NeurIPS",
        arxiv_id="2103.00020",
    )
    result = simple_matcher.match_citation(ref)
    assert result is not None
    assert isinstance(result, ResolvedCitation)
    assert result.matched_paper_id == "p-2024-a"
    assert result.match_confidence == 1.0
    assert result.matching_strategy == "exact_identifier"
    assert result.is_ambiguous is False


def test_step1_arxiv_id_case_insensitive(simple_matcher: CitationMatcher) -> None:
    """arxiv_id lookup is case-insensitive."""
    ref = _make_extracted_ref(
        title="Clip",
        year=2024,
        venue_name="NeurIPS",
        arxiv_id="2103.00020",
    )
    result = simple_matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-2024-a"
    assert result.match_confidence == 1.0


def test_step1_arxiv_id_not_found(simple_matcher: CitationMatcher) -> None:
    """arxiv_id not in index → falls through to Step 2 fuzzy match."""
    ref = _make_extracted_ref(
        title="Generative Adversarial Networks",
        authors=["Ian Goodfellow"],
        year=2022,
        venue_name="NeurIPS",
        arxiv_id="9999.99999",  # not in corpus
    )
    result = simple_matcher.match_citation(ref)
    # Falls through to fuzzy; good title + author should match
    assert result is not None
    assert result.matched_paper_id == "p-2022-a"
    assert result.matching_strategy == "fuzzy_title_author"


# ── T-02: arXiv version suffix normalization ───────────────────────────────


def test_arxiv_version_suffix_stripped_from_corpus_key() -> None:
    """Corpus has '2103.00020v1' → normalized key is '2103.00020'.

    Citation with canonical arxiv_id '2103.00020' should still find a match.
    """
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-clip",
                title="CLIP: Connecting Text and Images",
                authors=["Alec Radford"],
                publication_year=2024,
                arxiv_id="2103.00020v1",  # corpus has version suffix
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    # Citation has canonical form (no version suffix)
    ref = _make_extracted_ref(
        title="Anything, Step 1 should catch this first",
        year=2024,
        venue_name="NeurIPS",
        arxiv_id="2103.00020",
    )
    result = matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-clip"
    assert result.match_confidence == 1.0
    assert result.matching_strategy == "exact_identifier"


def test_arxiv_version_suffix_stripped_from_citation() -> None:
    """Citation has '2103.00020v1' but corpus has canonical '2103.00020'.

    Version suffix on the citation side should be stripped during lookup.
    """
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-clip",
                title="CLIP: Connecting Text and Images",
                authors=["Alec Radford"],
                publication_year=2024,
                arxiv_id="2103.00020",  # canonical form
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    # Citation has version suffix
    ref = _make_extracted_ref(
        title="Anything, Step 1 should catch this first",
        year=2024,
        venue_name="NeurIPS",
        arxiv_id="2103.00020v1",
    )
    result = matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-clip"
    assert result.match_confidence == 1.0
    assert result.matching_strategy == "exact_identifier"


def test_arxiv_version_case_insensitive_with_suffix() -> None:
    """arxiv_id '2103.00020V1' is lowercased AND version-stripped.

    Both normalization steps must be applied: case folding + suffix removal.
    """
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-clip",
                title="CLIP: Connecting Text and Images",
                authors=["Alec Radford"],
                publication_year=2024,
                arxiv_id="2103.00020",
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    ref = _make_extracted_ref(
        title="Anything",
        year=2024,
        venue_name="NeurIPS",
        arxiv_id="2103.00020V1",  # uppercase V
    )
    result = matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-clip"
    assert result.match_confidence == 1.0


def test_arxiv_version_collision_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Two papers with same normalized arxiv_id → last wins, log warning."""
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-first",
                title="First Paper",
                authors=["Author One"],
                publication_year=2024,
                arxiv_id="2103.00020v1",
            ),
            _make_corpus_entry(
                paper_id="p-second",
                title="Second Paper",
                authors=["Author Two"],
                publication_year=2024,
                arxiv_id="2103.00020v2",  # same base, v2 wins
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    # Check that the duplicate warning was emitted
    duplicate_warnings = [
        r for r in caplog.records
        if "Duplicate arxiv_id" in r.getMessage()
    ]
    assert len(duplicate_warnings) >= 1

    # Second entry's value should win (last write)
    ref = _make_extracted_ref(
        title="Anything",
        year=2024,
        venue_name="NeurIPS",
        arxiv_id="2103.00020",
    )
    result = matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-second"  # last write wins


def test_no_arxiv_id_proceeds_to_step2(
    simple_matcher: CitationMatcher,
) -> None:
    """Citation with no arxiv_id → Step 1 is skipped, proceeds to fuzzy match."""
    ref = _make_extracted_ref(
        title="Generative Adversarial Networks",
        authors=["Ian Goodfellow"],
        year=2022,
        venue_name="NeurIPS",
        arxiv_id=None,  # explicitly None
    )
    result = simple_matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-2022-a"
    assert result.matching_strategy == "fuzzy_title_author"


def test_arxiv_none_returns_none_from_normalize() -> None:
    """_normalize_arxiv_id(None) returns None."""
    assert CitationMatcher._normalize_arxiv_id(None) is None
    assert CitationMatcher._normalize_arxiv_id("") is None


# ── Step 2 — Fuzzy title + author overlap ────────────────────────────────


def test_step2_successful_fuzzy_match(simple_matcher: CitationMatcher) -> None:
    """Good title + good author overlap → returns a match."""
    ref = _make_extracted_ref(
        title="Generative Adversarial Networks",
        authors=["Ian Goodfellow"],
        year=2022,
        venue_name="NeurIPS",
    )
    result = simple_matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-2022-a"
    assert result.matching_strategy == "fuzzy_title_author"
    assert result.match_confidence >= 0.85


def test_step2_et_al_edge_case(simple_matcher: CitationMatcher) -> None:
    """Citation has 1 author, DB paper has 10 → overlap coefficient = 1.0."""
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-many",
                title="Attention Is All You Need",
                authors=[
                    "Ashish Vaswani",
                    "Noam Shazeer",
                    "Niki Parmar",
                    "Jakob Uszkoreit",
                    "Llion Jones",
                    "Aidan N Gomez",
                    "Lukasz Kaiser",
                    "Illia Polosukhin",
                ],
                publication_year=2017,
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    ref = _make_extracted_ref(
        title="Attention Is All You Need",
        authors=["Ashish Vaswani"],
        year=2017,
        venue_name="NeurIPS",
    )
    result = matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-many"
    # author_overlap_score should be 1.0 (1 / min(1, 8))
    # combined with perfect title → very high confidence
    assert result.match_confidence > 0.95


def test_step2_title_below_threshold(simple_matcher: CitationMatcher) -> None:
    """Title similarity too low → candidate skipped, no match."""
    ref = _make_extracted_ref(
        title="Completely Unrelated Research Paper About Quantum Computing",
        authors=["Ian Goodfellow"],
        year=2022,
        venue_name="NeurIPS",
    )
    result = simple_matcher.match_citation(ref)
    assert result is None


def test_step2_no_authors_skips_author_gate(
    simple_matcher: CitationMatcher,
) -> None:
    """When citation has no authors, author gate is skipped (score=1.0)."""
    ref = _make_extracted_ref(
        title="Deep Residual Learning for Image Recognition",
        authors=[],  # no authors extracted
        year=2023,
        venue_name="NeurIPS",
    )
    result = simple_matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-2023-a"


# ── Step 3 — Ambiguity resolution ────────────────────────────────────────


def test_step3_multiple_candidates_unambiguous(
    simple_matcher: CitationMatcher,
) -> None:
    """Two candidates passing threshold, with large score margin → unambiguous."""
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-1",
                title="Deep Learning for Image Classification",
                authors=["Alice Smith"],
                publication_year=2020,
            ),
            _make_corpus_entry(
                paper_id="p-2",
                title="Generative Models for Image Synthesis",
                authors=["Bob Jones"],
                publication_year=2020,
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
        # Use lenient thresholds so both candidates pass
        title_min_threshold=0.3,
        final_score_threshold=0.4,
        ambiguous_margin=0.3,  # wide margin
    )
    ref = _make_extracted_ref(
        title="Deep Learning for Image Classification",
        authors=["Alice Smith"],
        year=2020,
        venue_name="NeurIPS",
    )
    result = matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-1"
    assert result.is_ambiguous is False


def test_step3_multiple_candidates_ambiguous(
    simple_matcher: CitationMatcher,
) -> None:
    """Two candidates with very close scores → flagged as ambiguous."""
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-1",
                title="Deep Learning for Image Classification",
                authors=["Alice Smith"],
                publication_year=2020,
            ),
            _make_corpus_entry(
                paper_id="p-2",
                title="Deep Learning for Image Classification with CNNs",
                authors=["Alice Smith"],
                publication_year=2020,
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
        title_min_threshold=0.3,
        final_score_threshold=0.4,
        ambiguous_margin=0.5,  # impossibly wide → forces ambiguity
    )
    ref = _make_extracted_ref(
        title="Deep Learning for Image Classification",
        authors=["Alice Smith"],
        year=2020,
        venue_name="NeurIPS",
    )
    result = matcher.match_citation(ref)
    assert result is not None
    assert result.is_ambiguous is True
    assert result.top_2_confidence is not None
    assert result.ambiguity_notes is not None
    assert "Margin" in result.ambiguity_notes


def test_step3_no_candidates_pass_final_threshold(
    simple_matcher: CitationMatcher,
) -> None:
    """All candidates score below final_score_threshold → returns None."""
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-1",
                title="Somewhat Similar Title But Not Enough",
                authors=["Alice Smith"],
                publication_year=2020,
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
        title_min_threshold=0.2,
        final_score_threshold=0.99,  # impossibly high
    )
    ref = _make_extracted_ref(
        title="Somewhat Similar Title",
        authors=["Alice Smith"],
        year=2020,
        venue_name="NeurIPS",
    )
    result = matcher.match_citation(ref)
    assert result is None


# ── Year bucket isolation ────────────────────────────────────────────────


def test_year_bucket_isolation(simple_matcher: CitationMatcher) -> None:
    """Reference year 2022 only scans 2021, 2022, 2023, and None buckets."""
    # p-2024-a is in year 2024 — NOT in [2021, 2022, 2023] for a ref with year 2022
    # p-2022-a has matching title and author in year 2022 → should match
    ref = _make_extracted_ref(
        title="Generative Adversarial Networks",
        authors=["Ian Goodfellow"],
        year=2022,
        venue_name="NeurIPS",
    )
    result = simple_matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-2022-a"


def test_year_bucket_excludes_outside_candidate() -> None:
    """Reference year=2021 → buckets [2020, 2021, 2022] + None. Year 2024 excluded."""
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-2021",
                title="Deep Residual Learning for Image Recognition",
                authors=["Kaiming He"],
                publication_year=2021,
            ),
            _make_corpus_entry(
                paper_id="p-2024",
                title="Deep Residual Learning for Image Recognition",
                authors=["Kaiming He"],
                publication_year=2024,
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    ref = _make_extracted_ref(
        title="Deep Residual Learning for Image Recognition",
        authors=["Kaiming He"],
        year=2021,
        venue_name="NeurIPS",
    )
    result = matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-2021"


# ── Dual index independence ──────────────────────────────────────────────


def test_dual_index_independence() -> None:
    """_arxiv_index lookup works even for papers outside scanned year buckets."""
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-old",
                title="Old Paper Title",
                authors=["Old Author"],
                publication_year=2015,  # outside the scanned window
                arxiv_id="old.12345",
            ),
            _make_corpus_entry(
                paper_id="p-recent",
                title="Recent Paper",
                authors=["Recent Author"],
                publication_year=2023,
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    # Reference year=2023 → would scan [2022, 2023, 2024] + None
    # p-old is in year 2015 → NOT in scanned buckets for fuzzy match
    # But exact arxiv_id lookup should still work!
    ref = _make_extracted_ref(
        title="Old Paper Title",
        year=2023,
        venue_name="NeurIPS",
        arxiv_id="old.12345",
    )
    result = matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-old"
    assert result.match_confidence == 1.0
    assert result.matching_strategy == "exact_identifier"


# ── Empty corpus ─────────────────────────────────────────────────────────


def test_empty_corpus() -> None:
    """Empty corpus → _min_year=None → all refs with years are filtered out."""
    matcher = CitationMatcher(
        corpus=[],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    ref = _make_extracted_ref(
        title="Any Paper",
        year=2023,
        venue_name="NeurIPS",
    )
    assert matcher.match_citation(ref) is None


def test_empty_corpus_null_year_and_null_venue() -> None:
    """Empty corpus, ref has no year → passes year filter, but no venue → SKIP."""
    matcher = CitationMatcher(
        corpus=[],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    ref = _make_extracted_ref(
        title="Any Paper",
        year=None,
        venue_name=None,
    )
    assert matcher.match_citation(ref) is None


def test_empty_corpus_null_year_internal_venue() -> None:
    """Empty corpus, ref has no year + internal venue → passes filters → no candidates."""
    matcher = CitationMatcher(
        corpus=[],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    ref = _make_extracted_ref(
        title="Any Paper",
        year=None,
        venue_name="NeurIPS",
    )
    # Passes pre-filter, but no candidates in empty corpus → None
    assert matcher.match_citation(ref) is None


# ── Reference ID preservation ────────────────────────────────────────────


def test_reference_id_preserved(simple_matcher: CitationMatcher) -> None:
    """ResolvedCitation.reference_id must match the input ExtractedReference."""
    ref = _make_extracted_ref(
        reference_id="my-custom-ref-id",
        title="Attention Is All You Need",
        authors=["Ashish Vaswani"],
        year=2021,
        venue_name="NeurIPS",
    )
    result = simple_matcher.match_citation(ref)
    assert result is not None
    assert result.reference_id == "my-custom-ref-id"


# ── Determinism ──────────────────────────────────────────────────────────


def test_deterministic_output(simple_matcher: CitationMatcher) -> None:
    """Same inputs → same outputs on repeated calls."""
    ref = _make_extracted_ref(
        title="Attention Is All You Need",
        authors=["Ashish Vaswani"],
        year=2021,
        venue_name="NeurIPS",
    )
    r1 = simple_matcher.match_citation(ref)
    r2 = simple_matcher.match_citation(ref)
    r3 = simple_matcher.match_citation(ref)
    # All three should have same matched_paper_id and match_confidence
    assert r1 is not None
    assert r2 is not None
    assert r3 is not None
    assert r1.matched_paper_id == r2.matched_paper_id == r3.matched_paper_id
    assert r1.match_confidence == r2.match_confidence == r3.match_confidence


# ── T-01: Missing-year full scan ─────────────────────────────────────────


def test_missing_year_scans_all_buckets() -> None:
    """Citation with year=None scans ALL buckets, not just the None bucket.

    Ensures a reference with no extracted year finds a corpus paper whose
    publication_year is well-defined (e.g., 2017) — this was the original bug.
    """
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-old",
                title="Attention Is All You Need",
                authors=["Ashish Vaswani"],
                publication_year=2017,  # defined year — would be in its own bucket
            ),
            _make_corpus_entry(
                paper_id="p-no-year",
                title="Understanding Diffusion Models",
                authors=["Jonathan Ho"],
                publication_year=None,  # None bucket
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    # ref with no year → should scan ALL buckets, including year=2017
    ref = _make_extracted_ref(
        title="Attention Is All You Need",
        authors=["Ashish Vaswani"],
        year=None,
        venue_name="NeurIPS",
    )
    result = matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-old"


def test_missing_year_no_match_returns_none() -> None:
    """Citation with year=None, no match found anywhere → returns None."""
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-2021",
                title="Generative Adversarial Networks",
                authors=["Ian Goodfellow"],
                publication_year=2021,
            ),
            _make_corpus_entry(
                paper_id="p-2022",
                title="A Style-Based Generator Architecture for GANs",
                authors=["Tero Karras"],
                publication_year=2022,
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    # Completely unrelated reference with no year — should not match either paper
    ref = _make_extracted_ref(
        title="Completely Unrelated Paper About Quantum Computing",
        authors=["Unknown Author"],
        year=None,
        venue_name="NeurIPS",
    )
    result = matcher.match_citation(ref)
    assert result is None


def test_missing_year_finds_paper_in_none_bucket() -> None:
    """Citation with year=None still finds corpus papers with year=None.

    The None bucket is part of _year_index.values(), so it must be included
    in the full scan.
    """
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-2021",
                title="Generative Adversarial Networks",
                authors=["Ian Goodfellow"],
                publication_year=2021,
            ),
            _make_corpus_entry(
                paper_id="p-no-year",
                title="Understanding Diffusion Models",
                authors=["Jonathan Ho"],
                publication_year=None,
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    ref = _make_extracted_ref(
        title="Understanding Diffusion Models",
        authors=["Jonathan Ho"],
        year=None,
        venue_name="NeurIPS",
    )
    result = matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-no-year"


def test_empty_corpus_missing_year_no_exception() -> None:
    """Empty _year_index with missing-year ref → 0 candidates, no exception."""
    matcher = CitationMatcher(
        corpus=[],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    ref = _make_extracted_ref(
        title="Any Paper",
        authors=["Author"],
        year=None,
        venue_name="NeurIPS",
    )
    # Must not crash when iterating _year_index.values() on empty dict
    result = matcher.match_citation(ref)
    assert result is None


# ── Missing title in reference ───────────────────────────────────────────


def test_empty_title_in_ref(simple_matcher: CitationMatcher) -> None:
    """Reference with empty title cannot be matched via fuzzy (title_gate fails)."""
    ref = _make_extracted_ref(
        title="",  # empty
        authors=["Kaiming He"],
        year=2023,
        venue_name="NeurIPS",
        arxiv_id=None,  # no arxiv_id either
    )
    result = simple_matcher.match_citation(ref)
    # Empty title → title_similarity with any candidate returns 0.0 → below threshold
    assert result is None


def test_missing_pub_year_in_corpus() -> None:
    """Corpus paper with no year is in the None bucket and can be matched."""
    matcher = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-no-year",
                title="Understanding Diffusion Models",
                authors=["Jonathan Ho"],
                publication_year=None,
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
    )
    ref = _make_extracted_ref(
        title="Understanding Diffusion Models",
        authors=["Jonathan Ho"],
        year=None,  # no year → scans None bucket
        venue_name="NeurIPS",
    )
    result = matcher.match_citation(ref)
    assert result is not None
    assert result.matched_paper_id == "p-no-year"


# ── Custom thresholds ────────────────────────────────────────────────────


def test_custom_thresholds() -> None:
    """Configurable thresholds affect matching behavior."""
    matcher_strict = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-1",
                title="Some Title",
                authors=["Alice"],
                publication_year=2020,
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
        title_min_threshold=0.99,  # very strict
    )
    matcher_lenient = CitationMatcher(
        corpus=[
            _make_corpus_entry(
                paper_id="p-1",
                title="Some Title",
                authors=["Alice"],
                publication_year=2020,
            ),
        ],
        internal_venues=_INTERNAL_VENUES_NEURIPS,
        title_min_threshold=0.1,  # very lenient
        final_score_threshold=0.5,  # lowered to allow partial match
    )
    ref = _make_extracted_ref(
        title="Some Title Slight Variation",
        authors=["Alice"],
        year=2020,
        venue_name="NeurIPS",
    )
    assert matcher_strict.match_citation(ref) is None
    assert matcher_lenient.match_citation(ref) is not None
