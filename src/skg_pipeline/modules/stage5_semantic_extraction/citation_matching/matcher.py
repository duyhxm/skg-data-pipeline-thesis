"""Dual-index citation matcher with a 3-step heuristic matching cascade.

Builds an in-memory index from a corpus of papers and resolves
extracted bibliography references to internal paper IDs using
pre-filtering, exact identifier lookup, fuzzy title/author overlap,
and ambiguity resolution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime

from skg_pipeline.contracts.models.paper_blocks.citations import (
    ExtractedReference,
    ResolvedCitation,
)
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger
from skg_pipeline.modules.shared.matching_utils import (
    author_overlap_score,
    classify_venue,
    title_similarity,
)

logger = get_logger(__name__)

_ARXIV_VERSION_RE = re.compile(r"v\d+$", re.IGNORECASE)


@dataclass(frozen=True)
class PaperIndexEntry:
    """Lightweight in-memory index entry for a single corpus paper.

    Attributes:
        paper_id: Unique identifier for the paper within the corpus.
        title: Normalized paper title (lowered, punctuation stripped).
        authors: List of full author name strings.
        publication_year: Publication year, or ``None`` if missing.
        arxiv_id: arXiv identifier, or ``None`` if unavailable.
    """

    paper_id: str
    title: str
    authors: list[str]
    publication_year: int | None
    arxiv_id: str | None


class CitationMatcher:
    """Resolves extracted bibliography references to internal paper IDs.

    Uses a dual in-memory index (year-bucketed + arXiv O(1)) and a
    3-step matching cascade: pre-filter, exact identifier lookup, and
    fuzzy title/author overlap with ambiguity resolution.

    The matcher is deterministic and idempotent — the same inputs
    always produce the same outputs.
    """

    def __init__(
        self,
        corpus: list[dict],
        internal_venues: dict,
        *,
        title_weight: float = 0.7,
        author_weight: float = 0.3,
        title_min_threshold: float = 0.75,
        author_min_threshold: float = 0.3,
        final_score_threshold: float = 0.85,
        ambiguous_margin: float = 0.03,
    ) -> None:
        """Build dual in-memory indexes from the corpus.

        Args:
            corpus: List of dicts with keys ``paper_id``, ``title``,
                ``authors``, ``publication_year``, and ``arxiv_id``.
            internal_venues: Dict keyed by venue key (e.g. ``"neurips"``)
                with each value containing ``match_keywords`` and
                ``match_mode``. Passed through to :func:`classify_venue`.
            title_weight: Weight for title similarity in composite score.
            author_weight: Weight for author overlap in composite score.
            title_min_threshold: Minimum title similarity for a candidate
                to be considered.
            author_min_threshold: Minimum author overlap for a candidate
                to be considered (when authors are present).
            final_score_threshold: Minimum composite score for a candidate
                to be considered viable.
            ambiguous_margin: Score margin below which multiple top
                candidates are flagged as ambiguous.
        """
        self._year_index: dict[int | None, list[PaperIndexEntry]] = {}
        self._arxiv_index: dict[str, str] = {}
        self._min_year: int | None = None
        self._max_year: int | None = None
        self._internal_venues = internal_venues
        self.arxiv_collision_count: int = 0

        self._title_weight = title_weight
        self._author_weight = author_weight
        self._title_min_threshold = title_min_threshold
        self._author_min_threshold = author_min_threshold
        self._final_score_threshold = final_score_threshold
        self._ambiguous_margin = ambiguous_margin

        for paper in corpus:
            entry = PaperIndexEntry(
                paper_id=paper["paper_id"],
                title=paper.get("title", ""),
                authors=paper.get("authors", []),
                publication_year=paper.get("publication_year"),
                arxiv_id=paper.get("arxiv_id"),
            )

            # Primary: year-bucketed index for fuzzy scan
            year = entry.publication_year
            self._year_index.setdefault(year, []).append(entry)

            # Secondary: O(1) exact arxiv_id lookup (version-suffix normalized)
            if entry.arxiv_id:
                norm_key = self._normalize_arxiv_id(entry.arxiv_id)
                if norm_key:
                    if norm_key in self._arxiv_index:
                        existing_paper_id = self._arxiv_index[norm_key]
                        self.arxiv_collision_count += 1
                        logger.warning(
                            "Duplicate arxiv_id %s in corpus index; last write wins",
                            norm_key,
                            extra=build_event_extra(
                                event="stage5_citation_matching_arxiv_collision",
                                status="warning",
                                arxiv_id=norm_key,
                                existing_paper_id=existing_paper_id,
                                replaced_paper_id=entry.paper_id,
                            ),
                        )
                    self._arxiv_index[norm_key] = entry.paper_id

            # Track year range for pre-filter
            if year is not None:
                if self._min_year is None or year < self._min_year:
                    self._min_year = year
                if self._max_year is None or year > self._max_year:
                    self._max_year = year

        logger.debug(
            "CitationMatcher built: corpus=%d year_index_buckets=%d arxiv_ids=%d "
            "year_range=[%s, %s]",
            len(corpus),
            len(self._year_index),
            len(self._arxiv_index),
            self._min_year,
            self._max_year,
        )

    @staticmethod
    def _normalize_arxiv_id(raw: str | None) -> str | None:
        """Strip optional arXiv version suffix and lowercase.

        Args:
            raw: Raw arXiv identifier, possibly including version suffix
                 (e.g. ``"2103.00020v1"``) or ``None``.

        Returns:
            Normalized arXiv identifier with version suffix removed and
            lowercased, or ``None`` if the input was ``None``.
        """
        if not raw:
            return None
        normalized = raw.strip().lower()
        return _ARXIV_VERSION_RE.sub("", normalized)

    def is_pre_filtered(
        self, extracted_ref: ExtractedReference
    ) -> bool:
        """Check whether a reference would be rejected by the pre-filter (Step 0).

        This allows the caller to distinguish pre-filtered external references
        from genuine matching failures, improving observability counters.

        Args:
            extracted_ref: A parsed bibliography reference.

        Returns:
            ``True`` if the reference would be skipped by the pre-filter,
            ``False`` otherwise.
        """
        ref_year: int | None = extracted_ref.paper_info.year

        # Year range check
        if ref_year is not None:
            if (
                (self._min_year is not None and ref_year < self._min_year - 1)
                or (self._max_year is not None and ref_year > self._max_year + 1)
            ):
                return True

        # Venue classification check
        venue_name: str | None = extracted_ref.venue.name
        if venue_name:
            if classify_venue(venue_name, self._internal_venues) is None:
                return True

        return False

    def match_citation(
        self, extracted_ref: ExtractedReference
    ) -> ResolvedCitation | None:
        """Execute the 3-step matching cascade on a single extracted reference.

        Args:
            extracted_ref: A parsed bibliography reference produced by
                ``citation_extraction``.

        Returns:
            A ``ResolvedCitation`` if a match is found, or ``None`` if the
            reference is external or cannot be matched.
        """
        # ── Step 0 ──────────────────────────────────────────
        # Pre-filter: year range + venue classification

        ref_year: int | None = extracted_ref.paper_info.year

        if ref_year is not None:
            if (
                (self._min_year is not None and ref_year < self._min_year - 1)
                or (self._max_year is not None and ref_year > self._max_year + 1)
            ):
                logger.debug(
                    "Pre-filter SKIP: year %d outside corpus range [%s, %s]",
                    ref_year,
                    self._min_year,
                    self._max_year,
                )
                return None

        venue_name: str | None = extracted_ref.venue.name
        # Design spec §5 Step 0: null/empty venue → PASS (conservative —
        # no venue info means we can't rule out the reference).
        if venue_name:
            venue_result = classify_venue(venue_name, self._internal_venues)
            if venue_result is None:
                logger.debug(
                    "Pre-filter SKIP: venue %r not internal", venue_name
                )
                return None

        # ── Step 1 ──────────────────────────────────────────
        # Exact identifier lookup via _arxiv_index (O(1))

        arxiv_id: str | None = extracted_ref.identifiers.arxiv_id
        if arxiv_id:
            norm_id = self._normalize_arxiv_id(arxiv_id)
            if norm_id:
                matched_paper_id = self._arxiv_index.get(norm_id)
                if matched_paper_id is not None:
                    logger.debug(
                        "Step 1 HIT: arxiv_id=%s → paper_id=%s",
                        arxiv_id,
                        matched_paper_id,
                    )
                    return ResolvedCitation(
                        matched_paper_id=matched_paper_id,
                        reference_id=extracted_ref.reference_id,
                        match_confidence=1.0,
                        matching_strategy="exact_identifier",
                        matched_at=datetime.now(UTC),
                        is_ambiguous=False,
                    )

        # ── Step 2 ──────────────────────────────────────────
        # Fuzzy title + author overlap scan over year-bucketed candidates

        citation_title: str = extracted_ref.paper_info.title or ""
        citation_authors: list[str] = extracted_ref.paper_info.authors

        # Determine year buckets to scan
        if ref_year is not None:
            target_years: list[int | None] = [
                ref_year - 1,
                ref_year,
                ref_year + 1,
            ]
            # Always include the None (missing year) bucket
            if None not in target_years:
                target_years.append(None)

            # Collect candidates from the relevant year buckets
            candidates: list[PaperIndexEntry] = []
            for yr in target_years:
                candidates.extend(self._year_index.get(yr, []))
        else:
            # Citation has no extracted year — scan ALL buckets
            candidates = [
                entry
                for entries in self._year_index.values()
                for entry in entries
            ]
            logger.debug(
                "Missing-year full scan: ref=%s candidates=%d",
                extracted_ref.reference_id,
                len(candidates),
            )

        # Score each candidate
        viable: list[tuple[float, PaperIndexEntry]] = []
        for candidate in candidates:
            title_score = title_similarity(citation_title, candidate.title)
            if title_score < self._title_min_threshold:
                continue

            if citation_authors:
                author_score = author_overlap_score(
                    citation_authors, candidate.authors
                )
                if author_score < self._author_min_threshold:
                    continue
            else:
                # No authors extracted — skip author gate, assume perfect
                author_score = 1.0

            final_score = (
                title_score * self._title_weight
                + author_score * self._author_weight
            )
            if final_score >= self._final_score_threshold:
                viable.append((final_score, candidate))

        # ── Step 3 ──────────────────────────────────────────
        # Ambiguity resolution

        if not viable:
            return None

        viable.sort(key=lambda item: item[0], reverse=True)

        if len(viable) == 1:
            _, candidate = viable[0]
            return ResolvedCitation(
                matched_paper_id=candidate.paper_id,
                reference_id=extracted_ref.reference_id,
                match_confidence=viable[0][0],
                matching_strategy="fuzzy_title_author",
                matched_at=datetime.now(UTC),
                is_ambiguous=False,
            )

        # Multiple candidates — compute margin
        top_score, top_candidate = viable[0]
        second_score, _ = viable[1]
        margin = top_score - second_score

        if margin >= self._ambiguous_margin:
            return ResolvedCitation(
                matched_paper_id=top_candidate.paper_id,
                reference_id=extracted_ref.reference_id,
                match_confidence=top_score,
                matching_strategy="fuzzy_title_author",
                matched_at=datetime.now(UTC),
                is_ambiguous=False,
            )

        # Ambiguous — still return top candidate but flag it
        return ResolvedCitation(
            matched_paper_id=top_candidate.paper_id,
            reference_id=extracted_ref.reference_id,
            match_confidence=top_score,
            matching_strategy="fuzzy_title_author",
            matched_at=datetime.now(UTC),
            is_ambiguous=True,
            top_2_confidence=second_score,
            ambiguity_notes=(
                f"Margin {margin:.4f} < threshold {self._ambiguous_margin}"
            ),
        )
