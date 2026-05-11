"""Citations mapper: skg:cites edges with confidence-only RDF 1.2 reifier annotations.

See design spec §6.2.5 for the mapping contract:
  - Iterate only ``citations.resolved_citations.resolved_citations[]`` (matched refs).
  - Emit ``paper skg:cites :cited_paper``.
  - RDF-star annotation: only ``skg:confidenceScore`` (no ``matchingStrategy``).
  - Skip unmatched references entirely.
"""

from __future__ import annotations

from logging import Logger

from pyoxigraph import Literal, Store

from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base import (
    MapperContext,
    MapperResult,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder import (
    add_annotation,
    add_triple,
)



class CitationsMapper:
    """Emit ``skg:cites`` edges and confidence-only annotations for matched citations.

    This mapper processes only resolved (matched) citations from the
    ``citations.resolved_citations`` block. Unmatched bibliography entries are
    explicitly skipped — they are external/extraction noise per design spec
    decision §13.1.
    """

    name = "citations"

    def map(
        self,
        paper_proj: dict,
        store: Store,
        context: MapperContext,
    ) -> MapperResult:
        """Convert matched citations to ``skg:cites`` edges with confidence annotations.

        Args:
            paper_proj: Paper projection dict containing ``paper_id`` and
                ``citations.resolved_citations``.
            store: Shared pyoxigraph Store (mappers only write).
            context: Immutable mapper context (namespaces, logger, iri_factory).

        Returns:
            MapperResult with counts of emitted quads and quoted triples.
        """
        result = MapperResult()
        iri = context.iri_factory
        logger: Logger = context.logger

        # Short-circuit: no paper_id
        paper_id = paper_proj.get("paper_id", "")
        if not paper_id:
            return result

        # Short-circuit: paper IRI cannot be minted
        paper_iri = iri.paper(paper_id)
        if paper_iri is None:
            return result

        # Extract resolved citations from the projection
        citations_block = paper_proj.get("citations")
        if not isinstance(citations_block, dict):
            return result

        resolved = citations_block.get("resolved_citations")
        if resolved is None:
            return result

        # resolved_citations may be a dict with nested "resolved_citations" list,
        # a dict with "matched_citations" list, or a list directly.
        resolved_list: list = []
        if isinstance(resolved, dict):
            resolved_list = (
                resolved.get("resolved_citations")
                or resolved.get("matched_citations")
                or []
            )
        elif isinstance(resolved, list):
            resolved_list = resolved

        # Resolve predicate and annotation IRIs once (cache)
        ns = context.namespaces
        cites_pred = ns.curie("skg", "cites")
        confidence_pred = ns.curie("skg", "confidenceScore")
        xsd_decimal = ns.curie("xsd", "decimal")

        if cites_pred is None or confidence_pred is None or xsd_decimal is None:
            # Should never happen with valid namespaces, but guard defensively.
            logger.error(
                "Failed to resolve required CURIEs (cites/confidenceScore/xsd:decimal)"
            )
            return result

        for citation in resolved_list:
            if not isinstance(citation, dict):
                continue

            # Get matched paper ID — check multiple possible field names
            matched_id = (
                citation.get("matched_paper_id")
                or citation.get("matchedPaperId")
                or citation.get("paper_id")
                or citation.get("target_paper_id")
            )
            if not matched_id:
                continue

            # Mint cited paper IRI
            cited_iri = iri.paper(str(matched_id))
            if cited_iri is None:
                continue

            # Emit skg:cites edge
            add_triple(store, paper_iri, cites_pred, cited_iri)
            result.quads_added += 1

            # Confidence annotation — emit only skg:confidenceScore, no matchingStrategy
            confidence = citation.get("confidence")
            if confidence is None:
                confidence = citation.get("confidence_score")
            if confidence is None:
                confidence = citation.get("score")
            if confidence is not None:
                add_annotation(
                    store,
                    paper_iri,
                    cites_pred,
                    cited_iri,
                    confidence_pred,
                    Literal(str(confidence), datatype=xsd_decimal),
                )
                result.quoted_triples_added += 1

        return result
