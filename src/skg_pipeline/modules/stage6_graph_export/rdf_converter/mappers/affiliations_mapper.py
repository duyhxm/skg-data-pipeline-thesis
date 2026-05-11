"""Affiliations mapper: Organization nodes and hasAuthor RDF 1.2 reifier annotations.

Emits organization nodes for every resolved author-affiliation link, with
``skg:affiliatedWith`` annotations on the ``<<paper skg:hasAuthor author>>``
reified triple per §6.2.3 of the rdf-converter design spec.

Defensive mapping: missing blocks, fields, or empty lists produce no-ops.
"""

from __future__ import annotations

from typing import Any

from pyoxigraph import Literal, NamedNode, Store

from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base import (
    MapperContext,
    MapperResult,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder import (
    add_annotations,
    add_triple,
)


class AffiliationsMapper:
    """Emit organization nodes and ``hasAuthor`` RDF 1.2 reifier annotations.

    Iterates ``author_affiliation_links[]`` from the affiliations block,
    resolves author IRIs via ``IriFactory.author()``, looks up each link's
    affiliation in ``extracted_affiliations`` (dict), mints organization IRIs
    via ``IriFactory.organization()``, and emits organization type triples
    plus RDF 1.2 reifier annotations.
    """

    name = "affiliations"

    def map(
        self,
        paper_proj: dict[str, Any],
        store: Store,
        context: MapperContext,
    ) -> MapperResult:
        """Convert author affiliation links to RDF organization nodes and annotations.

        Steps per spec §6.2.3:
        1. Iterate ``author_affiliation_links[]``.
        2. Resolve author IRI via ``IriFactory.author()`` using ``core.primary_source``.
        3. Look up each link's affiliation in ``extracted_affiliations`` (dict).
        4. Mint organization IRI via ``IriFactory.organization()``.
        5. Emit organization node + RDF 1.2 reifier annotation.

        Args:
            paper_proj: Paper document projection dict.
            store: Shared pyoxigraph Store for quad emission.
            context: Mapper context with config, IRI factory, namespaces, logger.

        Returns:
            MapperResult with quads_added and quoted_triples_added counters.
        """
        result = MapperResult()
        iri = context.iri_factory
        ns = context.namespaces

        paper_id: str | None = paper_proj.get("paper_id", None)
        if not paper_id:
            return result

        paper_iri = iri.paper(paper_id)
        if paper_iri is None:
            return result

        # Resolve mapper-level config
        mapper_config: dict[str, Any] = context.config.get("mappers", {}) or {}
        aff_config: dict[str, Any] = mapper_config.get("affiliations", {}) or {}
        emit_org_type: bool = aff_config.get("emit_organization_type", True)  # type: ignore[assignment]

        # Build author_id -> author dict from core.authors
        core: dict[str, Any] = paper_proj.get("core", {}) or {}
        authors_list: list[dict[str, Any]] = core.get("authors") or []
        author_map: dict[str, dict[str, Any]] = {}
        for author in authors_list:
            if isinstance(author, dict):
                aid: str | None = author.get("author_id") or author.get("id")
                if aid:
                    author_map[aid] = author

        primary_source: str = core.get("primary_source", "") or ""

        # Get affiliations data
        affiliations_data: dict[str, Any] = paper_proj.get("affiliations", {}) or {}
        extracted_affs: dict[str, Any] = affiliations_data.get("extracted_affiliations") or {}  # type: ignore[assignment]
        aff_links: list[dict[str, Any]] = affiliations_data.get("author_affiliation_links") or []

        if not aff_links:
            return result

        # Publication year for dcterms:issued
        pub_year: int | None = core.get("publication_year", None)

        for link in aff_links:
            if not isinstance(link, dict):
                continue

            # --- Step 2: Resolve author IRI ---
            author_id: str | None = link.get("author_id") or link.get("authorId")
            if not author_id or author_id not in author_map:
                continue

            author_name: str = author_map[author_id].get("name", "") or ""
            author_iri = iri.author(
                author_id=author_id,
                primary_source=primary_source,
                name=author_name,
            )
            if author_iri is None:
                continue

            # --- Step 3: Look up affiliation ---
            raw_aff_id: str | None = link.get("raw_affiliation_id") or link.get("rawAffiliationId")
            if not raw_aff_id:
                continue

            aff_data: Any = extracted_affs.get(raw_aff_id) if isinstance(extracted_affs, dict) else None
            if not aff_data:
                continue

            parsed: dict[str, Any] = aff_data.get("parsed", {}) if isinstance(aff_data, dict) else {}
            institution: str | None = parsed.get("institution", None) if isinstance(parsed, dict) else None
            country: str | None = parsed.get("country", None) if isinstance(parsed, dict) else None
            raw_string: str | None = aff_data.get("raw_string", None) if isinstance(aff_data, dict) else None

            # --- Step 4: Mint organization IRI ---
            org_iri = iri.organization(institution=institution, raw_string=raw_string)
            if org_iri is None:
                continue

            # --- Step 5a: Emit organization node ---
            org_classes: list[str] = ["foaf:Organization", "schema:Organization"]
            if emit_org_type:
                org_classes.insert(0, "skg:Organization")

            rdf_type_node = ns.curie("rdf", "type")
            if rdf_type_node is not None:
                for class_curie in org_classes:
                    class_node = ns.curie(*class_curie.split(":", 1))
                    if class_node is not None:
                        add_triple(store, org_iri, rdf_type_node, class_node)
                        result.quads_added += 1

            # Organization name
            org_name: str = institution or raw_string or ""
            if org_name:
                schema_name = ns.curie("schema", "name")
                if schema_name is not None:
                    add_triple(store, org_iri, schema_name, Literal(str(org_name)))
                    result.quads_added += 1

            # Country
            if country:
                addr_country = ns.curie("schema", "addressCountry")
                if addr_country is not None:
                    add_triple(store, org_iri, addr_country, Literal(str(country)))
                    result.quads_added += 1

            # --- Step 5b: Emit affiliation annotation ---
            confidence: Any = link.get("confidence") or link.get("match_confidence") or link.get("author_match_confidence")
            strategy: Any = link.get("strategy") or link.get("matching_strategy") or link.get("author_matching_strategy")

            annotations: list[tuple[NamedNode, NamedNode | Literal]] = []

            aff_with = ns.curie("skg", "affiliatedWith")
            if aff_with is not None:
                annotations.append((aff_with, org_iri))

            if pub_year is not None:
                issued = ns.curie("dcterms", "issued")
                g_year = ns.curie("xsd", "gYear")
                if issued is not None and g_year is not None:
                    annotations.append((issued, Literal(str(pub_year), datatype=g_year)))

            if confidence is not None:
                conf_pred = ns.curie("skg", "confidenceScore")
                xsd_dec = ns.curie("xsd", "decimal")
                if conf_pred is not None and xsd_dec is not None:
                    annotations.append((conf_pred, Literal(str(confidence), datatype=xsd_dec)))

            if strategy:
                src_sys = ns.curie("skg", "sourceSystem")
                if src_sys is not None:
                    annotations.append((src_sys, Literal(str(strategy))))

            has_author = ns.curie("skg", "hasAuthor")
            if has_author is not None and annotations:
                add_annotations(
                    store,
                    paper_iri,
                    has_author,
                    author_iri,
                    annotations,
                )
                result.quoted_triples_added += len(annotations)

        return result
