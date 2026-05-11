"""Tests for rdf_converter core mapper.

Covers all mapping rules from ``docs/designs/pipelines/06-graph-export/modules/rdf-converter.md`` §6.2.1.
"""

from __future__ import annotations

from logging import Logger

from pyoxigraph import Literal, NamedNode, Triple

from skg_pipeline.modules.stage6_graph_export.rdf_converter.iri_factory import IriFactory
from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base import (
    MapperContext,
    MapperResult,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.core_mapper import (
    CoreMapper,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import Namespaces
from skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder import (
    add_triple,
    open_store,
)

# ── Test Helpers ──────────────────────────────────────────────────────────────

PAPER_ID = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"

# Venue-configured Namespaces for mapper tests that use venue-specific CURIEs
_NEURIPS_BASE = "https://duyhxm.github.io/skg-ontology/resource/neurips/"
_NS_VENUE = Namespaces.from_config({
    "base_iri_by_venue": {
        "neurips": _NEURIPS_BASE,
    },
})


def _make_paper_proj(overrides: dict | None = None) -> dict:
    """Create a minimal paper projection for testing.

    Args:
        overrides: Partial overrides to merge into the default projection.

    Returns:
        Paper projection dict.
    """
    proj: dict = {
        "paper_id": PAPER_ID,
        "core": {
            "title": "Test Paper Title",
            "abstract": "This is a test abstract.",
            "publication_year": 2024,
            "venue": {
                "name": "neurips",
                "track": "main",
            },
            "primary_source": "openreview",
            "authors": [
                {"author_id": "author1", "name": "Alice Smith"},
                {"author_id": "author2", "name": "Bob Jones"},
            ],
            "keywords": [
                "deep learning",
                "Self-Supervised",
                "self-supervised",
                "nlp",
                "transformer",
            ],
        },
    }
    if overrides:
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(proj.get(key), dict):
                proj[key].update(value)  # type: ignore[typeddict-unknown-key]
            else:
                proj[key] = value
    return proj


def _make_context(config_override: dict | None = None) -> MapperContext:
    """Create a test MapperContext.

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
                "track_mapping": {
                    "main": "skgr-neurips:trackMain",
                    "workshop": "skgr-neurips:trackWorkshop",
                },
            },
        },
        "mappers": {
            "core": {
                "enabled": True,
                "emit_author_keywords": True,
                "keyword_normalize": "lowercase_strip",
                "keyword_min_length": 2,
                "keyword_language_tag": "en",
            },
        },
    }
    if config_override:
        # Deep merge for nested dicts
        for key, value in config_override.items():
            if isinstance(value, dict) and isinstance(config.get(key), dict):
                config[key].update(value)  # type: ignore[typeddict-unknown-key]
            else:
                config[key] = value
    logger = Logger("test")
    return MapperContext(
        config=config, iri_factory=iri, namespaces=ns, logger=logger, venue="test"
    )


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


# ── Tests ────────────────────────────────────────────────────────────────────


class TestCoreMapperFullPaper:
    """Verify the full paper projection emits all expected triples."""

    def test_paper_type_assertions(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)

        assert result.quads_added > 0
        assert result.quoted_triples_added > 0

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        rdf_type = _nn_from_curie("rdf:type", ns)

        for class_curie in [
            "skg:ScholarlyWork",
            "fabio:ScholarlyWork",
            "schema:CreativeWork",
        ]:
            class_node = _nn_from_curie(class_curie, ns)
            quads = list(
                store.quads_for_pattern(paper_iri, rdf_type, class_node, None)
            )
            assert len(quads) == 1, (
                f"Missing type assertion: {class_curie}"
            )

    def test_title_emitted(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        dcterms_title = _nn_from_curie("dcterms:title", ns)
        title_literal = Literal("Test Paper Title")
        quads = list(
            store.quads_for_pattern(paper_iri, dcterms_title, title_literal, None)
        )
        assert len(quads) == 1

    def test_abstract_emitted(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        dcterms_abstract = _nn_from_curie("dcterms:abstract", ns)
        abs_literal = Literal("This is a test abstract.")
        quads = list(
            store.quads_for_pattern(
                paper_iri, dcterms_abstract, abs_literal, None
            )
        )
        assert len(quads) == 1

    def test_publication_year_emitted(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        dcterms_issued = _nn_from_curie("dcterms:issued", ns)
        g_year_dt = _nn_from_curie("xsd:gYear", ns)
        year_literal = Literal("2024", language=None, datatype=g_year_dt)
        quads = list(
            store.quads_for_pattern(
                paper_iri, dcterms_issued, year_literal, None
            )
        )
        assert len(quads) == 1

    def test_venue_node_has_correct_types(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        venue_iri = _nn_from_curie("skgr:venue_neurips_2024", ns)
        rdf_type = _nn_from_curie("rdf:type", ns)

        for class_curie in [
            "skg:Conference",
            "fabio:Conference",
            "schema:Event",
        ]:
            class_node = _nn_from_curie(class_curie, ns)
            quads = list(
                store.quads_for_pattern(venue_iri, rdf_type, class_node, None)
            )
            assert len(quads) == 1, f"Venue missing type: {class_curie}"

    def test_paper_publishedIn_venue(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        venue_iri = _nn_from_curie("skgr:venue_neurips_2024", ns)
        published_in = _nn_from_curie("skg:publishedIn", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, published_in, venue_iri, None)
        )
        assert len(quads) == 1

    def test_author_multi_inheritance(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        author_iri = _nn_from_curie("skgr:author_openreview_author1", ns)
        rdf_type = _nn_from_curie("rdf:type", ns)

        for class_curie in ["skg:Person", "foaf:Person", "schema:Person"]:
            class_node = _nn_from_curie(class_curie, ns)
            quads = list(
                store.quads_for_pattern(author_iri, rdf_type, class_node, None)
            )
            assert len(quads) == 1, f"Author missing type: {class_curie}"

    def test_author_name_emitted(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        author_iri = _nn_from_curie("skgr:author_openreview_author1", ns)
        schema_name = _nn_from_curie("schema:name", ns)
        name_literal = Literal("Alice Smith")
        quads = list(
            store.quads_for_pattern(author_iri, schema_name, name_literal, None)
        )
        assert len(quads) == 1

    def test_hasAuthor_edge_for_each_author(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_author = _nn_from_curie("skg:hasAuthor", ns)

        author1_iri = _nn_from_curie("skgr:author_openreview_author1", ns)
        author2_iri = _nn_from_curie("skgr:author_openreview_author2", ns)

        q1 = list(
            store.quads_for_pattern(paper_iri, has_author, author1_iri, None)
        )
        q2 = list(
            store.quads_for_pattern(paper_iri, has_author, author2_iri, None)
        )
        assert len(q1) == 1
        assert len(q2) == 1

    def test_valid_track_mapping(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_track = _nn_from_curie("skg:hasTrack", ns)
        track_iri = _nn_from_curie("skgr-neurips:trackMain", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, has_track, track_iri, None)
        )
        assert len(quads) == 1, "Track mapping should produce skg:hasTrack triple"

        # Also verify the track was counted
        assert result.quads_added > 0

    def test_keywords_have_source_system_annotation(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        # Search for annotation: skg:sourceSystem "author_provided"
        source_system = _nn_from_curie("skg:sourceSystem", ns)
        source_literal = Literal("author_provided")
        found = False
        for quad in store.quads_for_pattern(None, source_system, source_literal, None):
            found = True
        assert found, "No skg:sourceSystem 'author_provided' annotation found"


class TestCoreMapperMissingFields:
    """Verify defensive behavior when fields are missing or None."""

    def test_missing_title_skipped(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj({"core": {"title": None}})
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)

        # Still emits other triples (abstract, venue, authors, keywords)
        assert result.quads_added >= 20

        # Title triple should NOT exist
        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        dcterms_title = _nn_from_curie("dcterms:title", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, dcterms_title, None, None)
        )
        assert len(quads) == 0

    def test_missing_abstract_skipped(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj({"core": {"abstract": None}})
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)

        assert result.quads_added >= 20, "Other triples should still be emitted"

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        dcterms_abstract = _nn_from_curie("dcterms:abstract", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, dcterms_abstract, None, None)
        )
        assert len(quads) == 0

    def test_empty_authors_no_hasAuthor(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj({"core": {"authors": []}})
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_author = _nn_from_curie("skg:hasAuthor", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, has_author, None, None)
        )
        assert len(quads) == 0, "No hasAuthor edges should be emitted"

        # Keywords should still be emitted
        assert result.quoted_triples_added > 0

    def test_missing_core_block_noop(self) -> None:
        mapper = CoreMapper()
        proj = {"paper_id": PAPER_ID}
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)

        # Should not raise; may emit paper type triples
        assert isinstance(result.quads_added, int)
        # Actually, without core block, only paper type assertions are emitted
        # core = {} gives None title, abstract, authors, keywords all empty
        # pub_year is None
        # venue_data = {} -> venue_name is None -> venue_iri is None
        assert result.quads_added == 3  # Just the 3 paper type triples
        assert result.quoted_triples_added == 0

    def test_empty_paper_id_noop(self) -> None:
        mapper = CoreMapper()
        proj = {"paper_id": ""}
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)
        assert result.quads_added == 0
        assert result.quoted_triples_added == 0

    def test_empty_venue_no_venue_triples(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj({"core": {"venue": None}})
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        venue_iri = _nn_from_curie("skgr:venue_neurips_2024", ns)
        rdf_type = _nn_from_curie("rdf:type", ns)
        quads = list(
            store.quads_for_pattern(venue_iri, rdf_type, None, None)
        )
        # No venue should exist
        assert len(quads) == 0


class TestCoreMapperKeywords:
    """Verify keyword normalization, deduplication, and filtering."""

    def test_emit_author_keywords_false(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        config = {
            "mappers": {
                "core": {
                    "enabled": True,
                    "emit_author_keywords": False,
                },
            },
        }
        context = _make_context(config)
        ns = _NS_VENUE
        with open_store("memory") as store:
            result = mapper.map(proj, store, context)

        # No dcterms:subject triples for keywords should exist
        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        dcterms_subject = _nn_from_curie("dcterms:subject", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, dcterms_subject, None, None)
        )
        assert len(quads) == 0, "Keywords should not be emitted when disabled"
        assert result.quoted_triples_added == 0

    def test_keyword_below_min_length_dropped(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj({"core": {"keywords": ["a", "ab", "abc", "abcd"]}})
        config = {
            "mappers": {
                "core": {
                    "enabled": True,
                    "keyword_min_length": 3,
                },
            },
        }
        context = _make_context(config)
        ns = _NS_VENUE
        with open_store("memory") as store:
            result = mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        dcterms_subject = _nn_from_curie("dcterms:subject", ns)

        # "a" and "ab" dropped (len < 3); "abc" and "abcd" kept
        quads = list(
            store.quads_for_pattern(paper_iri, dcterms_subject, None, None)
        )
        assert len(quads) == 2, (
            f"Expected 2 keywords (abc, abcd), got {len(quads)}"
        )

        # Verify the actual keyword literals
        keyword_literals = {q.object.value for q in quads if isinstance(q.object, Literal)}
        assert "abc" in keyword_literals
        assert "abcd" in keyword_literals
        assert "a" not in keyword_literals
        assert "ab" not in keyword_literals

        # Verify annotations too
        assert result.quoted_triples_added == 2

    def test_keyword_dedup_by_normalization(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj({"core": {"keywords": ["keyword", "KEYWORD", "Keyword"]}})
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)

        # After lowercase_strip normalization, all 3 become "keyword" → 1 emitted
        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        dcterms_subject = _nn_from_curie("dcterms:subject", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, dcterms_subject, None, None)
        )
        assert len(quads) == 1, (
            f"Expected 1 unique keyword after dedup, got {len(quads)}"
        )

        # Verify the keyword is lowercased
        kw_literal = quads[0].object
        assert isinstance(kw_literal, Literal)
        assert kw_literal.value == "keyword"
        assert kw_literal.language == "en"

    def test_keyword_has_language_tag(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj({"core": {"keywords": ["test keyword"]}})
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        dcterms_subject = _nn_from_curie("dcterms:subject", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, dcterms_subject, None, None)
        )
        assert len(quads) >= 1
        kw_literal = quads[0].object
        assert isinstance(kw_literal, Literal)
        assert kw_literal.language == "en"


class TestCoreMapperInvalidTrackMapping:
    """Verify behavior when track mapping is missing."""

    def test_unknown_track_skipped(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj({"core": {"venue": {"name": "neurips", "track": "unknown_track"}}})
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_track = _nn_from_curie("skg:hasTrack", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, has_track, None, None)
        )
        assert len(quads) == 0, "Unknown track should not produce skg:hasTrack"

    def test_no_track_field_skipped(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj({"core": {"venue": {"name": "neurips"}}})
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_track = _nn_from_curie("skg:hasTrack", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, has_track, None, None)
        )
        assert len(quads) == 0


class TestCoreMapperEdgeCases:
    """Additional edge case tests."""

    def test_non_dict_author_entry_skipped(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj({"core": {"authors": ["not_a_dict", None, 42]}})
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)

        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        has_author = _nn_from_curie("skg:hasAuthor", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, has_author, None, None)
        )
        assert len(quads) == 0, "Non-dict authors should be skipped"

    def test_author_with_empty_name_fallback_iri(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj(
            {"core": {"authors": [{"author_id": "id1", "name": ""}]}}
        )
        ns = _NS_VENUE
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)

        # author has author_id and primary_source (from the default core),
        # so IriFactory.author() should use preferred pattern
        paper_iri = _nn_from_curie(f"skgr:paper_{PAPER_ID}", ns)
        author_iri = _nn_from_curie("skgr:author_openreview_id1", ns)
        has_author = _nn_from_curie("skg:hasAuthor", ns)
        quads = list(
            store.quads_for_pattern(paper_iri, has_author, author_iri, None)
        )
        assert len(quads) == 1, "Author should still be linked even with empty name"

        # But no schema:name triple should exist
        schema_name = _nn_from_curie("schema:name", ns)
        name_quads = list(
            store.quads_for_pattern(author_iri, schema_name, None, None)
        )
        assert len(name_quads) == 0, "Empty author name should not produce schema:name"

    def test_result_iadd_accumulates(self) -> None:
        r1 = MapperResult(quads_added=5, quoted_triples_added=2, predicate_invalid_count=1)
        r2 = MapperResult(quads_added=3, quoted_triples_added=1, predicate_invalid_count=0)
        r1 += r2
        assert r1.quads_added == 8
        assert r1.quoted_triples_added == 3
        assert r1.predicate_invalid_count == 1


class TestCoreMapperProtocol:
    """Verify CoreMapper satisfies the BaseMapper protocol."""

    def test_core_mapper_has_name(self) -> None:
        mapper = CoreMapper()
        assert mapper.name == "core"
        assert isinstance(mapper.name, str)

    def test_core_mapper_map_returns_mapper_result(self) -> None:
        mapper = CoreMapper()
        proj = _make_paper_proj()
        with open_store("memory") as store:
            context = _make_context()
            result = mapper.map(proj, store, context)
        assert isinstance(result, MapperResult)
