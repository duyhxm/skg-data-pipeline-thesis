"""Core mapper: ScholarlyWork metadata, authors, venue, track, and keywords.

See ``docs/designs/pipelines/06-graph-export/modules/rdf-converter.md``
§6.2.1 for the mapping table.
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
    add_annotation,
    add_triple,
)


class CoreMapper:
    """Emit ScholarlyWork metadata, authors, venue, track, and keywords.

    Implements the ``BaseMapper`` protocol. Mappings follow §6.2.1 of
    the rdf_converter design spec.
    """

    name = "core"

    def map(
        self,
        paper_proj: dict,
        store: Store,
        context: MapperContext,
    ) -> MapperResult:
        """Convert core paper metadata to RDF triples.

        Args:
            paper_proj: Paper projection dict.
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
            logger.warning("paper_id is empty, skipping core mapper")
            return result

        paper_iri = iri.paper(paper_id)
        if paper_iri is None:
            return result

        # --- Helpers ----------------------------------------------------------
        rdf_type = ns.curie("rdf", "type")

        def _add_types(
            subject: NamedNode,
            class_curies: list[str],
        ) -> int:
            """Add multiple rdf:type assertions for a subject.

            Args:
                subject: Subject NamedNode.
                class_curies: List of class CURIES.

            Returns:
                Number of triples added.
            """
            count = 0
            if rdf_type is None:
                return 0
            for class_curie in class_curies:
                class_node = ns.curie(*class_curie.split(":", 1))
                if class_node is not None:
                    add_triple(store, subject, rdf_type, class_node)
                    count += 1
            return count

        # ---- 1. Paper type assertions ----
        result.quads_added += _add_types(
            paper_iri,
            ["skg:ScholarlyWork", "fabio:ScholarlyWork", "schema:CreativeWork"],
        )

        # ---- 2. Title ----
        core = paper_proj.get("core") or {}
        title = core.get("title")
        if title:
            title_node = ns.curie("dcterms", "title")
            if title_node is not None:
                add_triple(store, paper_iri, title_node, Literal(str(title)))
                result.quads_added += 1

        # ---- 3. Abstract ----
        abstract = core.get("abstract")
        if abstract:
            abstract_node = ns.curie("dcterms", "abstract")
            if abstract_node is not None:
                add_triple(store, paper_iri, abstract_node, Literal(str(abstract)))
                result.quads_added += 1

        # ---- 4. Publication year ----
        pub_year = core.get("publication_year")
        if pub_year is not None:
            issued_node = ns.curie("dcterms", "issued")
            g_year_dt = ns.curie("xsd", "gYear")
            if issued_node is not None and g_year_dt is not None:
                add_triple(
                    store,
                    paper_iri,
                    issued_node,
                    Literal(str(pub_year), language=None, datatype=g_year_dt),
                )
                result.quads_added += 1

        # ---- 5. Venue (Conference) ----
        venue_data = core.get("venue") or {}
        venue_name = (
            venue_data.get("name") if isinstance(venue_data, dict) else None
        )
        venue_iri = iri.venue(name=venue_name, year=pub_year)

        if venue_iri is not None:
            # Venue type assertions
            result.quads_added += _add_types(
                venue_iri,
                ["skg:Conference", "fabio:Conference", "schema:Event"],
            )

            # Paper → venue edge
            published_in_node = ns.curie("skg", "publishedIn")
            if published_in_node is not None:
                add_triple(store, paper_iri, published_in_node, venue_iri)
                result.quads_added += 1

            # ---- 5a. Track ----
            if isinstance(venue_data, dict):
                track = venue_data.get("track")
                if track:
                    mapper_config = config.get("mappers") or {}
                    core_config = mapper_config.get("core") or {}
                    # Read track mapping from per-venue config
                    venue_mappings = config.get("venue_mappings", {})
                    venue_cfg = venue_mappings.get(venue_name.lower(), {}) if venue_name else {}
                    track_mapping = venue_cfg.get("track_mapping", {})
                    mapped_iri_str: str | None = track_mapping.get(track.lower())
                    if mapped_iri_str:
                        track_node = ns.curie(*mapped_iri_str.split(":", 1))
                        if track_node is not None:
                            has_track_node = ns.curie("skg", "hasTrack")
                            if has_track_node is not None:
                                add_triple(
                                    store, paper_iri, has_track_node, track_node
                                )
                                result.quads_added += 1

        # ---- 6. Authors ----
        authors = core.get("authors") or []
        primary_source = core.get("primary_source", "")
        for author_entry in authors:
            if not isinstance(author_entry, dict):
                continue
            author_id = author_entry.get("author_id") or author_entry.get("id")
            author_name = author_entry.get("name", "")
            author_iri = iri.author(
                author_id=author_id,
                primary_source=primary_source or None,
                name=author_name,
            )
            if author_iri is None:
                continue

            # Author type assertions
            result.quads_added += _add_types(
                author_iri,
                ["skg:Person", "foaf:Person", "schema:Person"],
            )

            # Author name
            if author_name:
                schema_name_node = ns.curie("schema", "name")
                if schema_name_node is not None:
                    add_triple(
                        store,
                        author_iri,
                        schema_name_node,
                        Literal(str(author_name)),
                    )
                    result.quads_added += 1

            # Paper → author edge
            has_author_node = ns.curie("skg", "hasAuthor")
            if has_author_node is not None:
                add_triple(store, paper_iri, has_author_node, author_iri)
                result.quads_added += 1

        # ---- 7. Keywords ----
        mapper_config = config.get("mappers") or {}
        core_config = mapper_config.get("core") or {}
        emit_keywords = core_config.get(
            "emit_author_keywords",
            config.get("emit_author_keywords", True),
        )

        if emit_keywords:
            keywords = core.get("keywords") or []
            keyword_normalize: str = core_config.get(
                "keyword_normalize", "lowercase_strip"
            )
            keyword_min_length: int = core_config.get("keyword_min_length", 2)
            keyword_language_tag: str | None = core_config.get(
                "keyword_language_tag", "en"
            )

            dcterms_subject_node = ns.curie("dcterms", "subject")
            source_system_node = ns.curie("skg", "sourceSystem")
            if dcterms_subject_node is not None and source_system_node is not None:
                seen_keywords: set[str] = set()
                for kw in keywords:
                    if not kw or not isinstance(kw, str):
                        continue

                    # Normalize
                    if keyword_normalize == "lowercase_strip":
                        normalized = kw.strip().lower()
                    else:
                        normalized = kw.strip()

                    if len(normalized) < keyword_min_length:
                        continue
                    if normalized in seen_keywords:
                        continue
                    seen_keywords.add(normalized)

                    # Emit dcterms:subject literal
                    kw_literal = Literal(normalized, language=keyword_language_tag)
                    add_triple(store, paper_iri, dcterms_subject_node, kw_literal)
                    result.quads_added += 1

                    # RDF 1.2 reifier annotation: sourceSystem
                    add_annotation(
                        store,
                        paper_iri,
                        dcterms_subject_node,
                        kw_literal,
                        source_system_node,
                        Literal("author_provided"),
                    )
                    result.quoted_triples_added += 1

        return result
