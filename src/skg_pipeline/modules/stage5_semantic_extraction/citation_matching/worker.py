"""Per-paper citation resolution coordinator for citation_matching.

Delegates individual extracted references to CitationMatcher and
assembles results into a ResolvedCitationsBlock.  Implements per-reference
error swallowing so that a single failed match does not crash the paper.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from skg_pipeline.contracts.models.paper_blocks.citations import (
    BibliographyBlock,
    ExtractedReference,
    ResolvedCitation,
    ResolvedCitationsBlock,
)
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger, scoped_log_context
from skg_pipeline.modules.stage5_semantic_extraction.citation_matching.matcher import (
    CitationMatcher,
)

logger = get_logger(__name__)


def _extract_reference_dicts(
    bibliography: BibliographyBlock | dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract the ``extracted_references`` field from a bibliography, supporting
    both Pydantic :class:`BibliographyBlock` models and raw MongoDB dicts.

    Args:
        bibliography: Either a Pydantic model or a raw dict from MongoDB.

    Returns:
        A list of serialised reference dicts (may be empty).
    """
    if isinstance(bibliography, BibliographyBlock):
        extracted = bibliography.extracted_references
        # When extracted from a model, references are already
        # ExtractedReference instances — serialise them to dicts for
        # downstream uniformity.
        return [ref.model_dump() for ref in extracted]
    # Raw dict path (e.g. from MongoDB)
    return bibliography.get("extracted_references", [])


class CitationMatchingWorker:
    """Per-paper resolution coordinator for bibliography references.

    Iterates over a paper's extracted references, delegates each to
    :class:`CitationMatcher.match_citation`, and builds the resulting
    :class:`ResolvedCitationsBlock`.

    Attributes:
        _matcher: The pre-built in-memory citation matcher (shared across papers).
    """

    def __init__(self, matcher: CitationMatcher) -> None:
        """Initialise the worker with a shared matcher instance.

        Args:
            matcher: A pre-configured :class:`CitationMatcher` whose in-memory
                indexes have already been populated with the full corpus.
        """
        self._matcher = matcher

    def process_paper(
        self,
        paper_id: str,
        bibliography: BibliographyBlock | dict[str, Any],
    ) -> ResolvedCitationsBlock:
        """Process all extracted references for a single paper.

        Args:
            paper_id: The unique identifier of the target paper.
            bibliography: The raw ``citations.bibliography`` dict from MongoDB,
                expected to contain an ``extracted_references`` key with a
                list of serialized :class:`ExtractedReference` dicts.  Also
                accepts a :class:`BibliographyBlock` model for testing.

        Returns:
            A :class:`ResolvedCitationsBlock` holding all successfully matched
            citations.  References that cannot be matched or that trigger
            errors are silently excluded from the block.
        """
        extracted_refs: list[dict[str, Any]] = _extract_reference_dicts(bibliography)
        resolved: list[ResolvedCitation] = []
        pre_filtered: int = 0
        unmatched: int = 0
        failed: int = 0

        with scoped_log_context(
            stage="stage5_semantic_extraction",
            module_name="citation_matching",
            paper_id=paper_id,
        ):
            for ref_dict in extracted_refs:
                ref_id = ref_dict.get("reference_id", "unknown")
                try:
                    extracted_ref = ExtractedReference.model_validate(ref_dict)
                except Exception as exc:
                    failed += 1
                    logger.warning(
                        "Failed to parse extracted reference.",
                        extra=build_event_extra(
                            event="stage5_citation_matching_reference_parse_failed",
                            status="warning",
                            paper_id=paper_id,
                            reference_id=ref_id,
                            error_class=type(exc).__name__,
                            error_message=str(exc),
                        ),
                    )
                    continue

                try:
                    # Check pre-filter first for accurate observability
                    if self._matcher.is_pre_filtered(extracted_ref):
                        pre_filtered += 1
                        continue

                    result = self._matcher.match_citation(extracted_ref)
                except Exception as exc:
                    failed += 1
                    logger.warning(
                        "Reference match execution failed.",
                        extra=build_event_extra(
                            event="stage5_citation_matching_reference_failed",
                            status="failed",
                            paper_id=paper_id,
                            reference_id=extracted_ref.reference_id,
                            error_class=type(exc).__name__,
                            error_message=str(exc),
                        ),
                    )
                    continue

                if result is None:
                    unmatched += 1
                    continue

                resolved.append(result)

            logger.info(
                "Citation matching paper completed.",
                extra=build_event_extra(
                    event="stage5_citation_matching_paper_completed",
                    status="completed",
                    paper_id=paper_id,
                    references_evaluated=len(extracted_refs),
                    pre_filtered_out=pre_filtered,
                    successful_matches=len(resolved),
                    unmatched=unmatched,
                ),
            )

            return ResolvedCitationsBlock(
                resolved_citations=resolved,
                matched_count=len(resolved),
                resolved_at=datetime.now(UTC),
                resolution_method="gestalt_citation_matching_v1",
            )
