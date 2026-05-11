"""Tests for rdf_converter source mapper.

Covers all mapping rules from ``docs/designs/pipelines/06-graph-export/modules/rdf-converter.md``
§6.2.2: identifiers, URLs, presentation type, ArXiv topics, canonical identifier.
"""

from __future__ import annotations

from logging import Logger

from pyoxigraph import Literal, NamedNode

from skg_pipeline.modules.stage6_graph_export.rdf_converter.iri_factory import IriFactory
from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base import (
    MapperContext,
    MapperResult,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.source_mapper import (
    SourceMapper,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import Namespaces
from skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder import (
    open_store,
)

# ── Test Constants ────────────────────────────────────────────────────────────

PAPER_ID = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"

# Venue-configured Namespaces for mapper tests that use venue-specific CURIEs
_NEURIPS_BASE = "https://duyhxm.github.io/skg-ontology/resource/neurips/"
_NS_VENUE = Namespaces.from_config({
    "base_iri_by_venue": {
        "neurips": _NEURIPS_BASE,
    },
})

# ── Test Helpers ──────────────────────────────────────────────────────────────


def _nn_from_curie(curie: str, ns: Namespaces) -> NamedNode:
    """Convert a CURIE to a NamedNode for test assertions.

    Delegates to ``ns.curie()`` for canonical resolution. Falls back to
    treating the raw CURIE string as an IRI when the prefix is unknown.

    Args:
        curie: CURIE string.
        ns: Namespaces instance.

    Returns:
        NamedNode for the CURIE.
    """
    if ":" in curie:
        prefix, local = curie.split(":", 1)
        result = ns.curie(prefix, local)
        if result is not None:
            return result
    return NamedNode(curie)


def _make_paper_proj(overrides: dict | None = None) -> dict:
    """Create a paper projection with full source data for testing.

    Args:
        overrides: Partial overrides to merge into the default projection.

    Returns:
        Paper projection dict.
    """
    proj: dict = {
        "paper_id": PAPER_ID,
        "core": {
            "venue": {
                "name": "neurips",
            },
        },
        "source": {
            "openreview": {
                "openreview_id": "OR-2024-abc123",
                "landing_page_url": "https://openreview.net/forum?id=abc123",
                "pdf_url": "https://openreview.net/pdf/abc123",
                "presentation_type": "oral",
            },
            "arxiv": {
                "arxiv_id": "2401.12345",
                "arxiv_doi": "10.48550/arXiv.2401.12345",
                "landing_page_url": "https://arxiv.org/abs/2401.12345",
                "pdf_url": "https://arxiv.org/pdf/2401.12345",
                "primary_category": "cs.AI",
                "categories": [
                    {"code": "cs.AI", "description": "Artificial Intelligence"},
                    {"code": "cs.LG", "description": "Machine Learning"},
                    {"code": "cs.AI", "description": "AI (duplicate)"},
                ],
            },
        },
    }
    if overrides:
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(proj.get(key), dict):
                proj[key].update(value)
            else:
                proj[key] = value
    return proj


def _make_context(config_override: dict | None = None) -> MapperContext:
    """Create a test MapperContext with source mapper config.

    Args:
        config_override: Configuration overrides.

    Returns:
        MapperContext instance.
    """
    ns = _NS_VENUE
    iri = IriFactory(base_iri=ns.skgr, namespaces=ns)
    config: dict = {
        "venue_mappings": {
            "neurips": {
                "presentation_mapping": {
                    "Oral": "skgr-neurips:presentationOral",
                    "Poster": "skgr-neurips:presentationPoster",
                    "Spotlight": "skgr-neurips:presentationSpotlight",
                },
            },
        },
        "canonical_identifier_priority": ["doi", "arxiv", "openreview"],
    }
    if config_override:
        for key, value in config_override.items():
            if isinstance(value, dict) and isinstance(config.get(key), dict):
                config[key].update(value)
            else:
                config[key] = value
    logger = Logger("test")
    return MapperContext(
        config=config, iri_factory=iri, namespaces=ns, logger=logger, venue="test"
    )


def _count_quads_for_pattern(
    store,
    subject: NamedNode | None = None,
    predicate: NamedNode | None = None,
    object_: NamedNode | Literal | None = None,
) -> int:
    """Count quads matching a pattern in the store.

    Args:
        store: pyoxigraph Store.
        subject: Optional subject filter.
        predicate: Optional predicate filter.
        object_: Optional object filter.

    Returns:
        Number of matching quads.
    """
    return len(list(store.quads_for_pattern(subject, predicate, object_, None)))


# ── Tests ─────────────────────────────────────────────────────────────────────


class TestSourceMapperIdentifiers:
    """Verify identifier emission and canonical identifier logic."""

    def test_all_identifiers_canonical_doi(self) -> None:
        """All 3 identifier schemes present -> canonical = DOI (first in priority)."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)

        # Verify all 3 identifier schemes are present
        has_identifier = _nn_from_curie("skg:hasIdentifier", ns)

        doi_scheme = _nn_from_curie("skgr:doiScheme", ns)
        arxiv_scheme = _nn_from_curie("skgr:arxivScheme", ns)
        or_scheme = _nn_from_curie("skgr:openReviewScheme", ns)

        assert _count_quads_for_pattern(
            store, paper_iri, has_identifier, doi_scheme
        ) == 1, "DOI scheme should be present"
        assert _count_quads_for_pattern(
            store, paper_iri, has_identifier, arxiv_scheme
        ) == 1, "ArXiv scheme should be present"
        assert _count_quads_for_pattern(
            store, paper_iri, has_identifier, or_scheme
        ) == 1, "OpenReview scheme should be present"

        # Verify canonical = DOI (first in priority list)
        has_canonical = _nn_from_curie("skg:hasCanonicalIdentifier", ns)
        canonical_quads = list(
            store.quads_for_pattern(paper_iri, has_canonical, None, None)
        )
        assert len(canonical_quads) == 1, "Exactly one canonical identifier expected"
        assert canonical_quads[0].object == doi_scheme, (
            f"Expected DOI as canonical, got {canonical_quads[0].object}"
        )

    def test_missing_doi_canonical_arxiv(self) -> None:
        """DOI missing -> canonical = arXiv."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        # Remove DOI from arxiv block
        proj["source"]["arxiv"]["arxiv_doi"] = None
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_canonical = _nn_from_curie("skg:hasCanonicalIdentifier", ns)
        arxiv_scheme = _nn_from_curie("skgr:arxivScheme", ns)

        canonical_quads = list(
            store.quads_for_pattern(paper_iri, has_canonical, None, None)
        )
        assert len(canonical_quads) == 1, "Exactly one canonical identifier expected"
        assert canonical_quads[0].object == arxiv_scheme, (
            f"Expected ArXiv as canonical, got {canonical_quads[0].object}"
        )

    def test_only_openreview_canonical(self) -> None:
        """Only OpenReview identifier -> canonical = OpenReview."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        # Remove arxiv entirely
        proj["source"]["arxiv"] = None
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_canonical = _nn_from_curie("skg:hasCanonicalIdentifier", ns)
        or_scheme = _nn_from_curie("skgr:openReviewScheme", ns)

        canonical_quads = list(
            store.quads_for_pattern(paper_iri, has_canonical, None, None)
        )
        assert len(canonical_quads) == 1
        assert canonical_quads[0].object == or_scheme

    def test_no_identifiers_no_canonical(self) -> None:
        """All identifiers missing -> no canonical edge."""
        mapper = SourceMapper()
        proj = _make_paper_proj({
            "source": {
                "openreview": {"openreview_id": None},
                "arxiv": {"arxiv_id": None, "arxiv_doi": None},
            },
        })
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_canonical = _nn_from_curie("skg:hasCanonicalIdentifier", ns)

        canonical_quads = list(
            store.quads_for_pattern(paper_iri, has_canonical, None, None)
        )
        assert len(canonical_quads) == 0, (
            "No canonical edge should exist when all identifiers are missing"
        )

    def test_arxiv_no_doi_canonical_arxiv(self) -> None:
        """source.arxiv has arxiv_id but no doi -> canonical = arXiv."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        # Remove DOI, keep arxiv_id
        proj["source"]["arxiv"]["arxiv_doi"] = None
        # Remove OpenReview
        proj["source"]["openreview"]["openreview_id"] = None
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_canonical = _nn_from_curie("skg:hasCanonicalIdentifier", ns)
        arxiv_scheme = _nn_from_curie("skgr:arxivScheme", ns)

        canonical_quads = list(
            store.quads_for_pattern(paper_iri, has_canonical, None, None)
        )
        assert len(canonical_quads) == 1
        assert canonical_quads[0].object == arxiv_scheme


class TestSourceMapperUrls:
    """Verify URL emission and deduplication between OpenReview and ArXiv."""

    def test_or_urls_always_emitted(self) -> None:
        """OpenReview URLs always emitted when present."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        schema_url = _nn_from_curie("schema:url", ns)
        schema_content_url = _nn_from_curie("schema:contentUrl", ns)
        xsd_any_uri = _nn_from_curie("xsd:anyURI", ns)

        # OR landing page
        or_landing_literal = Literal(
            "https://openreview.net/forum?id=abc123",
            datatype=xsd_any_uri,
        )
        assert _count_quads_for_pattern(
            store, paper_iri, schema_url, or_landing_literal
        ) == 1, "OR landing page URL should be present"

        # OR PDF URL
        or_pdf_literal = Literal(
            "https://openreview.net/pdf/abc123",
            datatype=xsd_any_uri,
        )
        assert _count_quads_for_pattern(
            store, paper_iri, schema_content_url, or_pdf_literal
        ) == 1, "OR PDF URL should be present"

    def test_url_dedup_or_wins(self) -> None:
        """OR URL present, ArXiv URL also present -> emitted once (OR wins)."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)

        # Count total schema:url and schema:contentUrl triples
        schema_url = _nn_from_curie("schema:url", ns)
        schema_content_url = _nn_from_curie("schema:contentUrl", ns)

        url_count = _count_quads_for_pattern(store, paper_iri, schema_url, None)
        content_url_count = _count_quads_for_pattern(
            store, paper_iri, schema_content_url, None
        )

        # Both OpenReview URLs present, ArXiv URLs dedup'd -> each appears once
        assert url_count == 1, (
            f"Expected 1 schema:url (OR wins), got {url_count}"
        )
        assert content_url_count == 1, (
            f"Expected 1 schema:contentUrl (OR wins), got {content_url_count}"
        )

    def test_arxiv_urls_when_or_absent(self) -> None:
        """ArXiv URLs emitted when OpenReview data is entirely absent."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        # Remove OpenReview block entirely
        proj["source"]["openreview"] = None
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        schema_url = _nn_from_curie("schema:url", ns)
        schema_content_url = _nn_from_curie("schema:contentUrl", ns)
        xsd_any_uri = _nn_from_curie("xsd:anyURI", ns)

        # ArXiv landing page
        arxiv_landing_literal = Literal(
            "https://arxiv.org/abs/2401.12345",
            datatype=xsd_any_uri,
        )
        assert _count_quads_for_pattern(
            store, paper_iri, schema_url, arxiv_landing_literal
        ) == 1, "ArXiv landing page should be present when OR absent"

        # ArXiv PDF URL
        arxiv_pdf_literal = Literal(
            "https://arxiv.org/pdf/2401.12345",
            datatype=xsd_any_uri,
        )
        assert _count_quads_for_pattern(
            store, paper_iri, schema_content_url, arxiv_pdf_literal
        ) == 1, "ArXiv PDF URL should be present when OR absent"

    def test_arxiv_urls_when_or_no_urls(self) -> None:
        """ArXiv URLs emitted when OR block exists but has no URLs."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        # OR block has no URLs
        proj["source"]["openreview"] = {
            "openreview_id": "OR-2024-abc123",
            "presentation_type": "oral",
        }
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        schema_url = _nn_from_curie("schema:url", ns)
        schema_content_url = _nn_from_curie("schema:contentUrl", ns)
        xsd_any_uri = _nn_from_curie("xsd:anyURI", ns)

        # ArXiv URLs should be emitted since OR has no URLs
        arxiv_landing_literal = Literal(
            "https://arxiv.org/abs/2401.12345",
            datatype=xsd_any_uri,
        )
        assert _count_quads_for_pattern(
            store, paper_iri, schema_url, arxiv_landing_literal
        ) == 1, "ArXiv landing page should be present when OR has no URL"

        arxiv_pdf_literal = Literal(
            "https://arxiv.org/pdf/2401.12345",
            datatype=xsd_any_uri,
        )
        assert _count_quads_for_pattern(
            store, paper_iri, schema_content_url, arxiv_pdf_literal
        ) == 1, "ArXiv PDF URL should be present when OR has no URL"


class TestSourceMapperPresentationType:
    """Verify presentation type mapping."""

    def test_presentation_type_mapped(self) -> None:
        """Presentation type mapped correctly via config lookup."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_pres_type = _nn_from_curie("skg:hasPresentationType", ns)
        pres_iri = _nn_from_curie("skgr-neurips:presentationOral", ns)

        assert _count_quads_for_pattern(
            store, paper_iri, has_pres_type, pres_iri
        ) == 1, "Presentation type should be mapped to Oral"

    def test_presentation_type_normalized(self) -> None:
        """Presentation type normalized with .strip().title() before lookup."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        # Use uppercase and extra whitespace
        proj["source"]["openreview"]["presentation_type"] = "  POSTER  "
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_pres_type = _nn_from_curie("skg:hasPresentationType", ns)
        pres_iri = _nn_from_curie("skgr-neurips:presentationPoster", ns)

        assert _count_quads_for_pattern(
            store, paper_iri, has_pres_type, pres_iri
        ) == 1, "Presentation type '  POSTER  ' should normalize to Poster"

    def test_presentation_type_no_match_skipped(self) -> None:
        """Unknown presentation type -> skipped."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        proj["source"]["openreview"]["presentation_type"] = "unknown_format"
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_pres_type = _nn_from_curie("skg:hasPresentationType", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, has_pres_type, None, None)
        )
        assert len(quads) == 0, "Unknown presentation type should be skipped"


class TestSourceMapperArxivCategories:
    """Verify ArXiv category SourceTopic emission."""

    def test_arxiv_categories_emitted(self) -> None:
        """ArXiv categories minted as SourceTopics with annotations."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_source_topic = _nn_from_curie("skg:hasSourceTopic", ns)

        # cs.AI topic IRI
        cs_ai_iri = _nn_from_curie("skgr:arxiv_cs_ai", ns)
        assert _count_quads_for_pattern(
            store, paper_iri, has_source_topic, cs_ai_iri
        ) == 1, "cs.AI SourceTopic should be present"

        # cs.LG topic IRI
        cs_lg_iri = _nn_from_curie("skgr:arxiv_cs_lg", ns)
        assert _count_quads_for_pattern(
            store, paper_iri, has_source_topic, cs_lg_iri
        ) == 1, "cs.LG SourceTopic should be present"

    def test_arxiv_categories_dedup_by_code(self) -> None:
        """ArXiv categories deduplicated by category.code before minting."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        # Add more duplicates of cs.AI
        proj["source"]["arxiv"]["categories"].append(
            {"code": "cs.AI", "description": "More AI"}
        )
        proj["source"]["arxiv"]["categories"].append(
            {"code": "cs.AI", "description": "Yet more AI"}
        )
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_source_topic = _nn_from_curie("skg:hasSourceTopic", ns)
        cs_ai_iri = _nn_from_curie("skgr:arxiv_cs_ai", ns)

        # cs.AI should appear exactly once despite 3 entries
        assert _count_quads_for_pattern(
            store, paper_iri, has_source_topic, cs_ai_iri
        ) == 1, "cs.AI should appear exactly once after dedup"

        # Total source topics: 2 unique (cs.AI, cs.LG)
        all_topics = list(
            store.quads_for_pattern(paper_iri, has_source_topic, None, None)
        )
        assert len(all_topics) == 2, (
            f"Expected 2 unique SourceTopics, got {len(all_topics)}"
        )

    def test_categories_has_confidence_annotation(self) -> None:
        """ArXiv category topic has skg:confidenceScore 1.0 annotation."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        # Search for confidenceScore annotation
        conf_score = _nn_from_curie("skg:confidenceScore", ns)
        xsd_decimal = _nn_from_curie("xsd:decimal", ns)
        conf_literal = Literal("1.0", datatype=xsd_decimal)

        found = False
        for quad in store.quads_for_pattern(None, conf_score, conf_literal, None):
            found = True
        assert found, "No skg:confidenceScore '1.0' annotation found"


class TestSourceMapperEdgeCases:
    """Verify defensive behavior with missing or partial data."""

    def test_source_block_missing_noop(self) -> None:
        """source block entirely missing -> no-op (no triples added)."""
        mapper = SourceMapper()
        proj = {"paper_id": PAPER_ID}
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)

        # Should not raise; no triples added since no source data
        assert result.quads_added == 0, (
            f"Expected 0 quads when source is missing, got {result.quads_added}"
        )
        assert result.quoted_triples_added == 0

    def test_empty_paper_id_noop(self) -> None:
        """Empty paper_id results in no-op."""
        mapper = SourceMapper()
        proj = {"paper_id": ""}
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0

    def test_rdf_star_annotations_present(self) -> None:
        """RDF 1.2 reifier annotations present for identifiers and topics."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        # Verify reifier pattern exists: search for rdf:reifies
        rdf_reifies = _nn_from_curie("rdf:reifies", ns)
        reifier_count = _count_quads_for_pattern(store, None, rdf_reifies, None)
        assert reifier_count > 0, "Should have reifier quads"

        # Verify identifier value annotations exist
        has_id_value = _nn_from_curie("skg:hasIdentifierValue", ns)
        id_value_count = _count_quads_for_pattern(
            store, None, has_id_value, None
        )
        assert id_value_count >= 3, (
            f"Expected 3+ identifier values (DOI, ArXiv, OR), got {id_value_count}"
        )

        # Verify source system annotations exist
        source_system = _nn_from_curie("skg:sourceSystem", ns)
        sys_count = _count_quads_for_pattern(store, None, source_system, None)
        # 3 identifiers + 2 topics = 5 sourceSystem annotations
        # But OR has openreview_api, ArXiv has arxiv_api
        assert sys_count >= 5, (
            f"Expected 5+ sourceSystem annotations, got {sys_count}"
        )

    def test_source_mapper_has_name(self) -> None:
        """SourceMapper has the correct name attribute."""
        mapper = SourceMapper()
        assert mapper.name == "source"
        assert isinstance(mapper.name, str)

    def test_source_mapper_map_returns_mapper_result(self) -> None:
        """SourceMapper.map returns a MapperResult instance."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)
        assert isinstance(result, MapperResult)


class TestSourceMapperIntegration:
    """Integration-style tests exercising multiple features together."""

    def test_full_projection_emits_all_expected(self) -> None:
        """Full source projection emits quads + quoted triples."""
        mapper = SourceMapper()
        proj = _make_paper_proj()
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)

        # Expect:
        # - 3 base hasIdentifier triples (DOI, ArXiv, OR)
        # - 2 URL triples (landing_page + pdf)
        # - 1 presentation type triple
        # - 2 SourceTopic triples (cs.AI, cs.LG)
        # - 1 canonical identifier triple
        # Total quads: 3 + 2 + 1 + 2 + 1 = 9
        # Quoted triples:
        # - 3 identifiers * 2 annotations each = 6
        # - 2 topics * 2 annotations each = 4
        # Total: 10
        assert result.quads_added >= 9, (
            f"Expected >= 9 quads, got {result.quads_added}"
        )
        assert result.quoted_triples_added >= 10, (
            f"Expected >= 10 quoted triples, got {result.quoted_triples_added}"
        )
