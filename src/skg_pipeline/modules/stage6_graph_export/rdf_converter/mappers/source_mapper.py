"""Source mapper: identifiers, URLs, presentation type, ArXiv topics.

See ``docs/designs/pipelines/06-graph-export/modules/rdf-converter.md``
§6.2.2 for the mapping table.
"""

from __future__ import annotations

from logging import Logger

from pyoxigraph import Literal, NamedNode, Store

from skg_pipeline.modules.stage6_graph_export.rdf_converter.iri_factory import IriFactory
from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base import (
    MapperContext,
    MapperResult,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder import (
    add_annotations,
    add_triple,
)


class SourceMapper:
    """Emit source identifiers, URLs, presentation type, and ArXiv topics.

    Implements the ``BaseMapper`` protocol. Mappings follow §6.2.2 of
    the rdf_converter design spec.
    """

    name = "source"

    def map(
        self,
        paper_proj: dict,
        store: Store,
        context: MapperContext,
    ) -> MapperResult:
        """Convert source/identifier data to RDF triples.

        Args:
            paper_proj: Paper projection dict with ``source`` and ``core`` blocks.
            store: Shared pyoxigraph Store.
            context: Immutable mapper context.

        Returns:
            MapperResult with emitted triple counters.
        """
        result = MapperResult()
        iri: IriFactory = context.iri_factory
        ns = context.namespaces
        logger: Logger = context.logger
        config: dict = context.config

        # Extract paper_id
        paper_id = paper_proj.get("paper_id", "")
        if not paper_id:
            logger.warning("paper_id is empty, skipping source mapper")
            return result

        paper_iri = iri.paper(paper_id)
        if paper_iri is None:
            return result

        # Pre-resolve commonly used predicate IRIs
        has_id_node = ns.curie("skg", "hasIdentifier")
        has_id_val_node = ns.curie("skg", "hasIdentifierValue")
        source_sys_node = ns.curie("skg", "sourceSystem")
        schema_url_node = ns.curie("schema", "url")
        schema_content_url_node = ns.curie("schema", "contentUrl")
        xsd_any_uri = ns.curie("xsd", "anyURI")
        xsd_decimal = ns.curie("xsd", "decimal")

        # Extract source blocks
        source = paper_proj.get("source") or {}
        core = paper_proj.get("core") or {}
        venue_data = core.get("venue") or {}
        venue_name = venue_data.get("name") if isinstance(venue_data, dict) else None

        # ---- OpenReview identifiers ------------------------------------------
        or_data = source.get("openreview") if isinstance(source, dict) else None
        or_id: str | None = None

        if or_data:
            or_id = or_data.get("openreview_id")
            if or_id:
                self._emit_identifier(
                    store,
                    paper_iri,
                    has_id_node,
                    iri.identifier_scheme("openreview"),
                    has_id_val_node,
                    source_sys_node,
                    str(or_id),
                    "openreview_api",
                    result,
                )

            # OpenReview URLs (always emitted if present)
            or_landing_url = or_data.get("landing_page_url")
            if or_landing_url and schema_url_node is not None and xsd_any_uri is not None:
                add_triple(
                    store,
                    paper_iri,
                    schema_url_node,
                    Literal(str(or_landing_url), datatype=xsd_any_uri),
                )
                result.quads_added += 1

            or_pdf_url = or_data.get("pdf_url")
            if or_pdf_url and schema_content_url_node is not None and xsd_any_uri is not None:
                add_triple(
                    store,
                    paper_iri,
                    schema_content_url_node,
                    Literal(str(or_pdf_url), datatype=xsd_any_uri),
                )
                result.quads_added += 1

            # Presentation type
            pres_type = or_data.get("presentation_type")
            if pres_type and venue_name:
                normalized_type = str(pres_type).strip().title()
                # Read presentation mapping from per-venue config
                venue_mappings = config.get("venue_mappings", {})
                venue_cfg = venue_mappings.get(venue_name.lower(), {})
                pres_mapping = venue_cfg.get("presentation_mapping", {})
                mapped_iri_str: str | None = pres_mapping.get(normalized_type)
                if mapped_iri_str:
                    pres_node = ns.curie(*mapped_iri_str.split(":", 1))
                    has_pres_node = ns.curie("skg", "hasPresentationType")
                    if pres_node is not None and has_pres_node is not None:
                        add_triple(store, paper_iri, has_pres_node, pres_node)
                        result.quads_added += 1

        # ---- ArXiv identifiers -----------------------------------------------
        arxiv_data = source.get("arxiv") if isinstance(source, dict) else None
        arxiv_id: str | None = None

        if arxiv_data:
            arxiv_id = arxiv_data.get("arxiv_id")
            if arxiv_id:
                self._emit_identifier(
                    store,
                    paper_iri,
                    has_id_node,
                    iri.identifier_scheme("arxiv"),
                    has_id_val_node,
                    source_sys_node,
                    str(arxiv_id),
                    "arxiv_api",
                    result,
                )

            # ArXiv DOI
            arxiv_doi = arxiv_data.get("arxiv_doi")
            if arxiv_doi:
                self._emit_identifier(
                    store,
                    paper_iri,
                    has_id_node,
                    iri.identifier_scheme("doi"),
                    has_id_val_node,
                    source_sys_node,
                    str(arxiv_doi),
                    "arxiv_api",
                    result,
                )

            # ArXiv URLs (only if OpenReview equivalent absent)
            or_landing_url = or_data.get("landing_page_url") if or_data else None
            arxiv_landing_url = arxiv_data.get("landing_page_url")
            if (
                arxiv_landing_url
                and not or_landing_url
                and schema_url_node is not None
                and xsd_any_uri is not None
            ):
                add_triple(
                    store,
                    paper_iri,
                    schema_url_node,
                    Literal(str(arxiv_landing_url), datatype=xsd_any_uri),
                )
                result.quads_added += 1

            or_pdf_url = or_data.get("pdf_url") if or_data else None
            arxiv_pdf_url = arxiv_data.get("pdf_url")
            if (
                arxiv_pdf_url
                and not or_pdf_url
                and schema_content_url_node is not None
                and xsd_any_uri is not None
            ):
                add_triple(
                    store,
                    paper_iri,
                    schema_content_url_node,
                    Literal(str(arxiv_pdf_url), datatype=xsd_any_uri),
                )
                result.quads_added += 1

            # ---- ArXiv categories -> SourceTopics ----
            self._emit_arxiv_categories(
                iri,
                store,
                paper_iri,
                arxiv_data,
                ns.curie("skg", "hasSourceTopic"),
                source_sys_node,
                ns.curie("skg", "confidenceScore"),
                xsd_decimal,
                result,
            )

        # ---- Canonical identifier --------------------------------------------
        canonical_priority = config.get(
            "canonical_identifier_priority",
            ["doi", "arxiv", "openreview"],
        )
        canonical_scheme: NamedNode | None = None

        for source_name in canonical_priority:
            if source_name == "doi" and arxiv_data and arxiv_data.get("arxiv_doi"):
                canonical_scheme = iri.identifier_scheme("doi")
                break
            elif source_name == "arxiv" and arxiv_id:
                canonical_scheme = iri.identifier_scheme("arxiv")
                break
            elif source_name == "openreview" and or_id:
                canonical_scheme = iri.identifier_scheme("openreview")
                break

        if canonical_scheme is not None:
            has_canonical_node = ns.curie("skg", "hasCanonicalIdentifier")
            if has_canonical_node is not None:
                add_triple(store, paper_iri, has_canonical_node, canonical_scheme)
                result.quads_added += 1

        return result

    # -- Internal helpers ------------------------------------------------------

    @staticmethod
    def _emit_identifier(
        store: Store,
        paper_iri: NamedNode,
        has_id_node: NamedNode | None,
        scheme_node: NamedNode | None,
        has_id_val_node: NamedNode | None,
        source_sys_node: NamedNode | None,
        identifier_value: str,
        source_system: str,
        result: MapperResult,
    ) -> None:
        """Emit an identifier triple + RDF 1.2 annotations.

        Produces::

            paper skg:hasIdentifier <scheme> .
            _:reifier rdf:reifies <<(paper skg:hasIdentifier <scheme>)>> ;
                skg:hasIdentifierValue "<value>" ;
                skg:sourceSystem "<system>" .

        Args:
            store: pyoxigraph Store.
            paper_iri: Paper NamedNode.
            has_id_node: ``skg:hasIdentifier`` NamedNode.
            scheme_node: Identifier scheme NamedNode (e.g. ``skgr:doiScheme``).
            has_id_val_node: ``skg:hasIdentifierValue`` NamedNode.
            source_sys_node: ``skg:sourceSystem`` NamedNode.
            identifier_value: The actual identifier string.
            source_system: Source system name (e.g. ``"openreview_api"``).
            result: MapperResult to update.
        """
        if has_id_node is None or scheme_node is None:
            return
        add_triple(store, paper_iri, has_id_node, scheme_node)
        result.quads_added += 1

        if has_id_val_node is not None and source_sys_node is not None:
            add_annotations(
                store,
                paper_iri,
                has_id_node,
                scheme_node,
                [
                    (has_id_val_node, Literal(identifier_value)),
                    (source_sys_node, Literal(source_system)),
                ],
            )
            result.quoted_triples_added += 2

    @staticmethod
    def _emit_arxiv_categories(
        iri: IriFactory,
        store: Store,
        paper_iri: NamedNode,
        arxiv_data: dict,
        has_topic_node: NamedNode | None,
        source_sys_node: NamedNode | None,
        conf_score_node: NamedNode | None,
        xsd_decimal: NamedNode | None,
        result: MapperResult,
    ) -> None:
        """Emit ArXiv category SourceTopics with RDF 1.2 annotations.

        Processes both ``primary_category`` (single string) and
        ``categories[]`` (list of dicts), deduplicating by category code.

        Args:
            iri: IriFactory for minting SourceTopic IRIs.
            store: pyoxigraph Store.
            paper_iri: Paper NamedNode.
            arxiv_data: ArXiv source data dict.
            has_topic_node: ``skg:hasSourceTopic`` NamedNode.
            source_sys_node: ``skg:sourceSystem`` NamedNode.
            conf_score_node: ``skg:confidenceScore`` NamedNode.
            xsd_decimal: ``xsd:decimal`` datatype NamedNode.
            result: MapperResult to update.
        """
        if has_topic_node is None:
            return

        seen_codes: set[str] = set()
        categories = arxiv_data.get("categories") or []

        for cat in categories:
            if isinstance(cat, dict):
                cat_code = cat.get("code", "")
            elif isinstance(cat, str):
                cat_code = cat
            else:
                continue

            if not cat_code or cat_code in seen_codes:
                continue
            seen_codes.add(cat_code)

            topic_iri = iri.source_topic(scheme="arxiv", code=cat_code)
            if topic_iri is None:
                continue

            add_triple(store, paper_iri, has_topic_node, topic_iri)
            result.quads_added += 1

            if source_sys_node is not None and conf_score_node is not None:
                add_annotations(
                    store,
                    paper_iri,
                    has_topic_node,
                    topic_iri,
                    [
                        (source_sys_node, Literal("arxiv_api")),
                        (
                            conf_score_node,
                            Literal(
                                "1.0",
                                datatype=xsd_decimal,
                            ),
                        ),
                    ],
                )
                result.quoted_triples_added += 2
