"""Worker logic for stage5 affiliation matching."""

from __future__ import annotations

from datetime import UTC, datetime

from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_matching.normalizer import (
    normalize_author_name,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_matching.strategies import (
    ExactMatchStrategy,
    FuzzyMatchStrategy,
    MatchResult,
    PositionalHeuristicStrategy,
)

logger = get_logger(__name__)


class AffiliationMatchingWorker:
    """Match extracted authors to canonical authors using a strategy cascade."""

    def __init__(
        self,
        *,
        fuzzy_threshold: float = 0.85,
        positional_confidence: float = 0.6,
        positional_min_similarity: float = 0.5,
    ) -> None:
        self._exact = ExactMatchStrategy()
        self._fuzzy = FuzzyMatchStrategy(threshold=fuzzy_threshold)
        self._positional = PositionalHeuristicStrategy(
            confidence=positional_confidence,
            min_similarity=positional_min_similarity,
        )

    def match(
        self,
        extracted_authors: list[dict],
        extracted_affiliations: dict[str, dict],
        core_authors: list[dict],
        *,
        paper_id: str | None = None,
    ) -> list[dict]:
        """Run the matching cascade and return AuthorAffiliationLink payloads."""
        with scoped_log_context(
            stage="stage5_semantic_extraction",
            module_name="affiliation_matching",
            paper_id=paper_id,
        ):
            logger.info(
                "Affiliation matching started.",
                extra=build_event_extra(
                    event="stage5_affiliation_matching_started",
                    status="started",
                    paper_id=paper_id,
                ),
            )

            normalized_extracted = [
                normalize_author_name(author.get("name", ""))
                for author in extracted_authors
            ]
            normalized_core = [
                normalize_author_name(author.get("name", ""))
                for author in core_authors
            ]

            matched_extracted: set[int] = set()
            matched_core: set[int] = set()
            all_matches: list[MatchResult] = []

            for strategy, event_name in (
                (self._exact, "stage5_affiliation_matching_exact_applied"),
                (self._fuzzy, "stage5_affiliation_matching_fuzzy_applied"),
                (
                    self._positional,
                    "stage5_affiliation_matching_positional_applied",
                ),
            ):
                results = strategy.match(
                    normalized_extracted,
                    normalized_core,
                    excluded_extracted=matched_extracted,
                    excluded_core=matched_core,
                )
                for result in results:
                    matched_extracted.add(result.extracted_author_index)
                    matched_core.add(result.core_author_index)
                    all_matches.append(result)

                logger.info(
                    "Affiliation matching strategy completed.",
                    extra=build_event_extra(
                        event=event_name,
                        status="completed",
                        paper_id=paper_id,
                        matched_count=len(results),
                    ),
                )

            unmatched_indices = sorted(
                set(range(len(extracted_authors))) - matched_extracted
            )
            if unmatched_indices:
                logger.warning(
                    "Unmatched authors detected.",
                    extra=build_event_extra(
                        event="stage5_affiliation_matching_unmatched_authors",
                        status="warning",
                        paper_id=paper_id,
                        unmatched_names=[
                            extracted_authors[index].get("name")
                            for index in unmatched_indices
                        ],
                    ),
                )

            links = self._build_links(
                matches=all_matches,
                extracted_authors=extracted_authors,
                extracted_affiliations=extracted_affiliations,
                core_authors=core_authors,
            )

            logger.info(
                "Affiliation matching completed.",
                extra=build_event_extra(
                    event="stage5_affiliation_matching_completed",
                    status="completed",
                    paper_id=paper_id,
                    total_authors=len(extracted_authors),
                    matched_count=len(matched_extracted),
                    unmatched_count=len(unmatched_indices),
                ),
            )

            return links

    def _build_links(
        self,
        *,
        matches: list[MatchResult],
        extracted_authors: list[dict],
        extracted_affiliations: dict[str, dict],
        core_authors: list[dict],
    ) -> list[dict]:
        matched_at = datetime.now(UTC).isoformat()
        links: list[dict] = []
        missing_affiliation_refs: list[dict[str, str | int | None]] = []

        for match in sorted(
            matches,
            key=lambda item: (item.extracted_author_index, item.core_author_index),
        ):
            extracted_author = extracted_authors[match.extracted_author_index]
            core_author = core_authors[match.core_author_index]
            for affiliation_id in extracted_author.get("affiliation_id_refs", []):
                if affiliation_id not in extracted_affiliations:
                    missing_affiliation_refs.append(
                        {
                            "extracted_author_index": match.extracted_author_index,
                            "author_name": extracted_author.get("name"),
                            "missing_affiliation_id": affiliation_id,
                        }
                    )
                    continue
                links.append(
                    {
                        "author_id": core_author["author_id"],
                        "raw_affiliation_id": affiliation_id,
                        "author_match_confidence": match.confidence,
                        "author_matching_strategy": match.strategy,
                        "matched_at": matched_at,
                    }
                )

        if missing_affiliation_refs:
            logger.warning(
                "Dangling affiliation_id_refs detected.",
                extra=build_event_extra(
                    event="stage5_affiliation_matching_missing_affiliation_refs",
                    status="warning",
                    missing_ref_count=len(missing_affiliation_refs),
                    missing_refs=missing_affiliation_refs,
                ),
            )

        return links
