"""Unit tests for CitationMatchingWorker — per-paper bibliography processing."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

from skg_pipeline.contracts.models.enums import ConfidenceLevel
from skg_pipeline.contracts.models.paper_blocks.citations import (
    AuditInfo,
    BibliographyBlock,
    ExtractedReference,
    Identifiers,
    PaperInfo,
    ResolvedCitation,
    ResolvedCitationsBlock,
    Venue,
)
from skg_pipeline.modules.stage5_semantic_extraction.citation_matching.worker import (
    CitationMatchingWorker,
)


# ── Helpers ──────────────────────────────────────────────────────────────


def _make_extracted_ref(
    reference_id: str = "ref-1",
    title: str | None = None,
    authors: list[str] | None = None,
    year: int | None = None,
    venue_name: str | None = None,
    arxiv_id: str | None = None,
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
        identifiers=Identifiers(arxiv_id=arxiv_id),
    )


def _make_bibliography_block(
    refs: list[ExtractedReference],
) -> BibliographyBlock:
    """Wrap extracted references in a BibliographyBlock."""
    return BibliographyBlock(
        extracted_references=refs,
        reference_count=len(refs),
    )


def _make_resolved_citation(
    matched_paper_id: str = "p-test",
    reference_id: str = "ref-1",
    match_confidence: float = 0.9,
    matching_strategy: str = "fuzzy_title_author",
) -> ResolvedCitation:
    """Build a successful ResolvedCitation fixture."""
    return ResolvedCitation(
        matched_paper_id=matched_paper_id,
        reference_id=reference_id,
        match_confidence=match_confidence,
        matching_strategy=matching_strategy,
        matched_at=datetime.now(UTC),
        is_ambiguous=False,
    )


# ── Tests ────────────────────────────────────────────────────────────────


class TestCitationMatchingWorker:
    """Unit tests for CitationMatchingWorker.process_paper."""

    def test_process_paper_with_mixed_results(self) -> None:
        """2 of 3 references match; 1 returns None (pre-filtered).

        matched_count must be 2, resolved_citations list length must be 2.
        """
        refs = [
            _make_extracted_ref(reference_id="ref-a"),
            _make_extracted_ref(reference_id="ref-b"),
            _make_extracted_ref(reference_id="ref-c"),
        ]
        bibliography = _make_bibliography_block(refs)

        mock_matcher = MagicMock()
        mock_matcher.is_pre_filtered.side_effect = [
            False,  # ref-a: try matching
            False,  # ref-b: try matching
            True,   # ref-c: pre-filtered
        ]
        mock_matcher.match_citation.side_effect = [
            _make_resolved_citation(reference_id="ref-a"),
            _make_resolved_citation(reference_id="ref-b"),
            # No third call — ref-c is pre-filtered
        ]

        worker = CitationMatchingWorker(mock_matcher)
        result = worker.process_paper("paper-1", bibliography)

        assert isinstance(result, ResolvedCitationsBlock)
        assert result.matched_count == 2
        assert len(result.resolved_citations) == 2
        assert result.resolved_citations[0].reference_id == "ref-a"
        assert result.resolved_citations[1].reference_id == "ref-b"
        assert result.resolved_at is not None
        assert mock_matcher.is_pre_filtered.call_count == 3
        assert mock_matcher.match_citation.call_count == 2

    def test_process_paper_empty_bibliography(self) -> None:
        """Bibliography with 0 references → matched_count=0, no crashes."""
        bibliography = _make_bibliography_block([])

        mock_matcher = MagicMock()
        worker = CitationMatchingWorker(mock_matcher)
        result = worker.process_paper("paper-1", bibliography)

        assert isinstance(result, ResolvedCitationsBlock)
        assert result.matched_count == 0
        assert result.resolved_citations == []
        assert result.resolved_at is not None
        mock_matcher.match_citation.assert_not_called()

    def test_process_paper_reference_crash(self) -> None:
        """One reference raises an exception — it is logged but paper continues.

        Remaining references are still processed. matched_count reflects
        only the successful ones.
        """
        refs = [
            _make_extracted_ref(reference_id="ref-a"),
            _make_extracted_ref(reference_id="ref-b"),
            _make_extracted_ref(reference_id="ref-c"),
        ]
        bibliography = _make_bibliography_block(refs)

        mock_matcher = MagicMock()
        mock_matcher.is_pre_filtered.return_value = False  # try matching for all
        mock_matcher.match_citation.side_effect = [
            _make_resolved_citation(reference_id="ref-a"),
            RuntimeError("Boom! Simulated match crash"),
            _make_resolved_citation(reference_id="ref-c"),
        ]

        worker = CitationMatchingWorker(mock_matcher)

        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction."
            "citation_matching.worker.logger"
        ) as mock_logger:
            result = worker.process_paper("paper-1", bibliography)

        # Paper completed despite middle reference crashing
        assert isinstance(result, ResolvedCitationsBlock)
        assert result.matched_count == 2
        assert len(result.resolved_citations) == 2
        assert result.resolved_citations[0].reference_id == "ref-a"
        assert result.resolved_citations[1].reference_id == "ref-c"
        assert mock_matcher.is_pre_filtered.call_count == 3
        assert mock_matcher.match_citation.call_count == 3

        # Crash was logged
        mock_logger.warning.assert_called_once()
        warning_call = mock_logger.warning.call_args
        assert "Reference match execution failed." in warning_call[0][0]

    def test_process_paper_all_external(self) -> None:
        """All references are pre-filtered (external — is_pre_filtered=True).

        matched_count=0, resolved_citations=[], no crash, match_citation never called.
        """
        refs = [
            _make_extracted_ref(reference_id="ref-a"),
            _make_extracted_ref(reference_id="ref-b"),
            _make_extracted_ref(reference_id="ref-c"),
        ]
        bibliography = _make_bibliography_block(refs)

        mock_matcher = MagicMock()
        mock_matcher.is_pre_filtered.return_value = True  # all pre-filtered

        worker = CitationMatchingWorker(mock_matcher)
        result = worker.process_paper("paper-1", bibliography)

        assert isinstance(result, ResolvedCitationsBlock)
        assert result.matched_count == 0
        assert result.resolved_citations == []
        assert result.resolved_at is not None
        assert mock_matcher.is_pre_filtered.call_count == 3
        mock_matcher.match_citation.assert_not_called()

    def test_process_paper_all_matched(self) -> None:
        """All references return ResolvedCitation — every ref matched.

        matched_count must equal total references.
        """
        refs = [
            _make_extracted_ref(reference_id="ref-a"),
            _make_extracted_ref(reference_id="ref-b"),
            _make_extracted_ref(reference_id="ref-c"),
        ]
        bibliography = _make_bibliography_block(refs)

        mock_matcher = MagicMock()
        mock_matcher.is_pre_filtered.return_value = False  # try matching for all
        mock_matcher.match_citation.side_effect = [
            _make_resolved_citation(reference_id="ref-a"),
            _make_resolved_citation(reference_id="ref-b"),
            _make_resolved_citation(reference_id="ref-c"),
        ]

        worker = CitationMatchingWorker(mock_matcher)
        result = worker.process_paper("paper-1", bibliography)

        assert isinstance(result, ResolvedCitationsBlock)
        assert result.matched_count == 3
        assert len(result.resolved_citations) == 3
        assert result.resolved_at is not None
        assert mock_matcher.is_pre_filtered.call_count == 3
        assert mock_matcher.match_citation.call_count == 3

    def test_resolution_method_is_set(self) -> None:
        """ResolvedCitationsBlock must have resolution_method set correctly."""
        refs = [_make_extracted_ref(reference_id="ref-a")]
        bibliography = _make_bibliography_block(refs)

        mock_matcher = MagicMock()
        mock_matcher.match_citation.return_value = _make_resolved_citation(
            reference_id="ref-a",
            matching_strategy="exact_identifier",
        )

        worker = CitationMatchingWorker(mock_matcher)
        result = worker.process_paper("paper-1", bibliography)

        assert result.resolution_method == "gestalt_citation_matching_v1"
