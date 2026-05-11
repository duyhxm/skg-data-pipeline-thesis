"""Unit tests for IriFactory — deterministic IRI minting.

Covers:
  - Helper functions: ``slug``, ``short_hash``
  - All IriFactory methods (paper, author, organization, venue, source_topic,
    ml_entity, venue_track, venue_presentation, identifier_scheme)
  - Determinism, None returns, fallback patterns, collision disambiguation
"""

from __future__ import annotations

from hashlib import blake2s

import pytest
from pyoxigraph import NamedNode

from skg_pipeline.modules.stage6_graph_export.rdf_converter.iri_factory import (
    IriFactory,
    short_hash,
    slug,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import (
    Namespaces,
)


# ── Helper: slug ──────────────────────────────────────────────────────────────


class TestSlug:
    """Verify slug() helper function."""

    def test_lowercases(self) -> None:
        assert slug("HELLO") == "hello"

    def test_replaces_spaces_with_underscore(self) -> None:
        assert slug("hello world") == "hello_world"

    def test_collapses_runs_of_non_alpha(self) -> None:
        assert slug("hello   world!!!") == "hello_world"

    def test_strips_leading_trailing_underscores(self) -> None:
        assert slug("__hello_world__") == "hello_world"

    def test_nfkd_normalizes_accented_chars(self) -> None:
        # "café" NFKD → "cafe\u0301" → 'e' kept, combining acute becomes _
        result = slug("café")
        assert result == "cafe"

    def test_returns_underscore_for_entirely_non_ascii(self) -> None:
        assert slug("🚀✨") == "_"

    def test_punctuation_becomes_underscore(self) -> None:
        assert slug("hello-world") == "hello_world"
        assert slug("a,b.c") == "a_b_c"


# ── Helper: short_hash ────────────────────────────────────────────────────────


class TestShortHash:
    """Verify short_hash() helper function."""

    def test_deterministic(self) -> None:
        assert short_hash("hello") == short_hash("hello")

    def test_different_inputs_different_hashes(self) -> None:
        assert short_hash("hello") != short_hash("world")

    def test_default_length_is_8(self) -> None:
        result = short_hash("test")
        assert len(result) == 8

    def test_custom_length(self) -> None:
        result = short_hash("test", length=16)
        assert len(result) == 16

    def test_uses_blake2s(self) -> None:
        expected = blake2s(b"hello", digest_size=8).hexdigest()[:8]
        assert short_hash("hello") == expected

    def test_empty_string_hashes(self) -> None:
        result = short_hash("")
        assert len(result) == 8
        assert isinstance(result, str)


# ── IriFactory: constructor ──────────────────────────────────────────────────


class TestIriFactoryConstructor:
    """Verify IriFactory initialisation."""

    def test_default_base_iri(self) -> None:
        factory = IriFactory()
        assert factory._base == Namespaces().skgr

    def test_custom_base_iri(self) -> None:
        custom_base = "http://example.org/resource/"
        factory = IriFactory(base_iri=custom_base)
        assert factory._base == custom_base

    def test_custom_namespaces(self) -> None:
        ns = Namespaces()
        factory = IriFactory(namespaces=ns)
        assert factory._ns is ns


# ── IriFactory: paper ────────────────────────────────────────────────────────


class TestIriFactoryPaper:
    """ScholarlyWork IRI minting."""

    def test_returns_named_node(self) -> None:
        factory = IriFactory()
        result = factory.paper("a" * 64)
        assert isinstance(result, NamedNode)

    def test_correct_iri_pattern(self) -> None:
        factory = IriFactory()
        paper_id = "ab" * 32  # 64 chars
        result = factory.paper(paper_id)
        expected = f"{factory._base}paper_{paper_id}"
        assert result.value == expected

    def test_deterministic(self) -> None:
        factory = IriFactory()
        paper_id = "ab" * 32
        assert str(factory.paper(paper_id)) == str(factory.paper(paper_id))


# ── IriFactory: author ───────────────────────────────────────────────────────


class TestIriFactoryAuthor:
    """Person (author) IRI minting."""

    def test_preferred_pattern(self) -> None:
        factory = IriFactory()
        result = factory.author(
            author_id="12345", primary_source="openreview", name="John Smith"
        )
        assert isinstance(result, NamedNode)
        expected = f"{factory._base}author_openreview_12345"
        assert result.value == expected

    def test_fallback_uses_slug_and_hash(self) -> None:
        factory = IriFactory()
        result = factory.author(name="John Smith")
        assert isinstance(result, NamedNode)
        iri = result.value
        assert iri.startswith(f"{factory._base}author_")
        assert "john_smith" in iri
        # Hash should be present
        name_hash = short_hash("John Smith")
        assert iri.endswith(name_hash)
        assert len(iri) > len(f"{factory._base}author_john_smith_")

    def test_none_when_no_input(self) -> None:
        factory = IriFactory()
        assert factory.author() is None

    def test_none_when_empty_name(self) -> None:
        factory = IriFactory()
        assert factory.author(name="") is None

    def test_none_when_only_author_id_no_source(self) -> None:
        factory = IriFactory()
        # author_id without primary_source — no preferred pattern
        assert factory.author(author_id="12345") is None

    def test_deterministic(self) -> None:
        factory = IriFactory()
        iri_1 = str(factory.author(name="Alice Wonderland"))
        iri_2 = str(factory.author(name="Alice Wonderland"))
        assert iri_1 == iri_2

    def test_slug_collision_disambiguated_by_hash(self) -> None:
        """Two distinct names that share a slug produce different IRIs.

        "john-smith" and "john_smith" both slug to "john_smith".
        The hash suffix disambiguates them.
        """
        factory = IriFactory()
        result_1 = factory.author(name="john-smith")
        result_2 = factory.author(name="john_smith")
        assert result_1 is not None
        assert result_2 is not None
        iri_1 = result_1.value
        iri_2 = result_2.value
        # Both contain the same slug
        assert "author_john_smith_" in iri_1
        assert "author_john_smith_" in iri_2
        # But differ in the hash suffix
        assert iri_1 != iri_2


# ── IriFactory: organization ─────────────────────────────────────────────────


class TestIriFactoryOrganization:
    """Organization IRI minting."""

    def test_preferred_pattern_with_institution(self) -> None:
        factory = IriFactory()
        result = factory.organization(institution="Stanford University")
        assert isinstance(result, NamedNode)
        expected = f"{factory._base}org_stanford_university"
        assert result.value == expected

    def test_fallback_with_raw_string(self) -> None:
        factory = IriFactory()
        result = factory.organization(raw_string="Dept of CS, Stanford Univ")
        assert isinstance(result, NamedNode)
        iri = result.value
        assert iri.startswith(f"{factory._base}org_")
        assert "dept_of_cs_stanford_univ" in iri

    def test_none_when_no_input(self) -> None:
        factory = IriFactory()
        assert factory.organization() is None

    def test_none_when_empty_raw_string(self) -> None:
        factory = IriFactory()
        assert factory.organization(raw_string="") is None

    def test_deterministic(self) -> None:
        factory = IriFactory()
        iri_1 = str(factory.organization(institution="MIT"))
        iri_2 = str(factory.organization(institution="MIT"))
        assert iri_1 == iri_2

    def test_institution_preferred_over_raw(self) -> None:
        factory = IriFactory()
        result = factory.organization(
            institution="MIT", raw_string="Massachusetts Institute of Technology"
        )
        iri = result.value
        assert "mit" in iri
        assert "massachusetts" not in iri


# ── IriFactory: venue ────────────────────────────────────────────────────────


class TestIriFactoryVenue:
    """Conference (venue) IRI minting."""

    def test_correct_pattern(self) -> None:
        factory = IriFactory()
        result = factory.venue(name="NeurIPS", year=2024)
        assert isinstance(result, NamedNode)
        expected = f"{factory._base}venue_neurips_2024"
        assert result.value == expected

    def test_returns_none_when_name_missing(self) -> None:
        factory = IriFactory()
        assert factory.venue(name=None, year=2024) is None

    def test_returns_none_when_year_none(self) -> None:
        factory = IriFactory()
        assert factory.venue(name="NeurIPS", year=None) is None

    def test_returns_none_when_name_empty(self) -> None:
        factory = IriFactory()
        assert factory.venue(name="", year=2024) is None

    def test_deterministic(self) -> None:
        factory = IriFactory()
        assert factory.venue(name="ICLR", year=2023).value == (
            factory.venue(name="ICLR", year=2023).value
        )


# ── IriFactory: source_topic ─────────────────────────────────────────────────


class TestIriFactorySourceTopic:
    """SourceTopic IRI minting."""

    def test_arxiv_scheme(self) -> None:
        factory = IriFactory()
        result = factory.source_topic(scheme="arxiv", code="cs.AI")
        assert isinstance(result, NamedNode)
        expected = f"{factory._base}arxiv_cs_ai"
        assert result.value == expected

    def test_cso_scheme(self) -> None:
        factory = IriFactory()
        result = factory.source_topic(scheme="cso", code="Machine Learning")
        assert isinstance(result, NamedNode)
        expected = f"{factory._base}cso_machine_learning"
        assert result.value == expected

    def test_none_when_empty_code(self) -> None:
        factory = IriFactory()
        assert factory.source_topic(scheme="arxiv", code="") is None

    def test_none_when_none_code(self) -> None:
        factory = IriFactory()
        assert factory.source_topic(scheme="cso", code="") is None

    def test_deterministic(self) -> None:
        factory = IriFactory()
        assert factory.source_topic(scheme="arxiv", code="stat.ML").value == (
            factory.source_topic(scheme="arxiv", code="stat.ML").value
        )


# ── IriFactory: ml_entity ────────────────────────────────────────────────────


class TestIriFactoryMlEntity:
    """ML entity IRI minting."""

    def test_correct_pattern(self) -> None:
        factory = IriFactory()
        result = factory.ml_entity(
            entity_type="Task", normalized_name="Image Classification"
        )
        assert isinstance(result, NamedNode)
        iri = result.value
        assert iri.startswith(f"{factory._base}task_image_classification_")
        # Hash suffix present
        name_hash = short_hash("Image Classification")
        assert iri.endswith(name_hash)

    def test_model_entity(self) -> None:
        factory = IriFactory()
        result = factory.ml_entity(
            entity_type="Model", normalized_name="ResNet-50"
        )
        assert isinstance(result, NamedNode)
        iri = result.value
        assert "model_resnet_50" in iri

    def test_none_when_empty_name(self) -> None:
        factory = IriFactory()
        assert factory.ml_entity(entity_type="Task", normalized_name="") is None

    def test_deterministic(self) -> None:
        factory = IriFactory()
        assert factory.ml_entity(
            entity_type="Dataset", normalized_name="ImageNet"
        ).value == factory.ml_entity(
            entity_type="Dataset", normalized_name="ImageNet"
        ).value


# ── IriFactory: venue_track ──────────────────────────────────────────────────


class TestIriFactoryVenueTrack:
    """Venue track seed IRI minting."""

    def test_main_track_neurips(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory = IriFactory(namespaces=ns)
        result = factory.venue_track("Main", venue="neurips")
        expected = "https://example.org/resource/neurips/trackMain"
        assert result.value == expected

    def test_main_track_icml(self) -> None:
        ns = Namespaces(venue_resource_ns={"icml": "https://example.org/resource/icml/"})
        factory = IriFactory(namespaces=ns)
        result = factory.venue_track("Main", venue="icml")
        expected = "https://example.org/resource/icml/trackMain"
        assert result.value == expected

    def test_workshop_track(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory = IriFactory(namespaces=ns)
        result = factory.venue_track("Workshop", venue="neurips")
        expected = "https://example.org/resource/neurips/trackWorkshop"
        assert result.value == expected

    def test_replaces_spaces_in_label(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory = IriFactory(namespaces=ns)
        result = factory.venue_track("Datasets and Benchmarks", venue="neurips")
        expected = "https://example.org/resource/neurips/trackDatasetsandBenchmarks"
        assert result.value == expected

    def test_replaces_ampersand_in_label(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory = IriFactory(namespaces=ns)
        result = factory.venue_track("Machine Learning & Society", venue="neurips")
        expected = "https://example.org/resource/neurips/trackMachineLearningAndSociety"
        assert result.value == expected

    def test_returns_named_node(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory = IriFactory(namespaces=ns)
        result = factory.venue_track("Challenge", venue="neurips")
        assert isinstance(result, NamedNode)

    def test_raises_for_unknown_venue(self) -> None:
        factory = IriFactory()
        with pytest.raises(ValueError, match="not found in resource namespaces"):
            factory.venue_track("Main", venue="unknown")

    def test_deterministic(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory = IriFactory(namespaces=ns)
        iri_1 = factory.venue_track("Main", venue="neurips").value
        iri_2 = factory.venue_track("Main", venue="neurips").value
        assert iri_1 == iri_2


# ── IriFactory: venue_presentation ───────────────────────────────────────────


class TestIriFactoryVenuePresentation:
    """Venue presentation type seed IRI minting."""

    def test_oral_presentation(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory = IriFactory(namespaces=ns)
        result = factory.venue_presentation("Oral", venue="neurips")
        expected = "https://example.org/resource/neurips/presentationOral"
        assert result.value == expected

    def test_poster_presentation(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory = IriFactory(namespaces=ns)
        result = factory.venue_presentation("poster", venue="neurips")
        expected = "https://example.org/resource/neurips/presentationposter"
        assert result.value == expected

    def test_spotlight_presentation(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory = IriFactory(namespaces=ns)
        result = factory.venue_presentation("SPOTLIGHT", venue="neurips")
        expected = "https://example.org/resource/neurips/presentationSPOTLIGHT"
        assert result.value == expected

    def test_returns_named_node(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory = IriFactory(namespaces=ns)
        result = factory.venue_presentation("Oral", venue="neurips")
        assert isinstance(result, NamedNode)

    def test_raises_for_unknown_venue(self) -> None:
        factory = IriFactory()
        with pytest.raises(ValueError, match="not found in resource namespaces"):
            factory.venue_presentation("Oral", venue="unknown")

    def test_deterministic(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory = IriFactory(namespaces=ns)
        iri_1 = factory.venue_presentation("Oral", venue="neurips").value
        iri_2 = factory.venue_presentation("Oral", venue="neurips").value
        assert iri_1 == iri_2


# ── IriFactory: venue_resource_ns ────────────────────────────────────────────


class TestIriFactoryVenueResourceNs:
    """Venue resource base IRI retrieval."""

    def test_returns_ns_for_configured_venue(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory = IriFactory(namespaces=ns)
        result = factory.venue_resource_ns("neurips")
        assert result == "https://example.org/resource/neurips/"

    def test_raises_for_unknown_venue(self) -> None:
        factory = IriFactory()
        with pytest.raises(ValueError, match="not found in base_iri_by_venue config"):
            factory.venue_resource_ns("unknown")

    def test_error_message_lists_registered_venues(self) -> None:
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/", "icml": "https://example.org/resource/icml/"})
        factory = IriFactory(namespaces=ns)
        with pytest.raises(ValueError) as exc_info:
            factory.venue_resource_ns("unknown")
        msg = str(exc_info.value)
        assert "neurips" in msg
        assert "icml" in msg


# ── IriFactory: identifier_scheme ────────────────────────────────────────────


class TestIriFactoryIdentifierScheme:
    """IdentifierScheme IRI minting via scheme name lookup."""

    def test_doi_scheme(self) -> None:
        factory = IriFactory()
        result = factory.identifier_scheme("doi")
        expected = f"{factory._ns.skgr}doiScheme"
        assert result.value == expected

    def test_arxiv_scheme(self) -> None:
        factory = IriFactory()
        result = factory.identifier_scheme("arxiv")
        expected = f"{factory._ns.skgr}arxivScheme"
        assert result.value == expected

    def test_openreview_scheme(self) -> None:
        factory = IriFactory()
        result = factory.identifier_scheme("openreview")
        expected = f"{factory._ns.skgr}openReviewScheme"
        assert result.value == expected

    def test_venue_specific_scheme(self) -> None:
        ns = Namespaces(
            venue_resource_ns={"neurips": "https://example.org/resource/neurips/"}
        )
        factory = IriFactory(namespaces=ns)
        result = factory.identifier_scheme("neurips:customScheme")
        expected = "https://example.org/resource/neurips/customScheme"
        assert result.value == expected

    def test_raises_for_unknown_scheme(self) -> None:
        factory = IriFactory()
        with pytest.raises(ValueError, match="Unknown identifier scheme"):
            factory.identifier_scheme("unknown")

    def test_raises_for_unknown_venue(self) -> None:
        factory = IriFactory()
        with pytest.raises(ValueError, match="not found in resource namespaces"):
            factory.identifier_scheme("unknown:local")

    def test_deterministic(self) -> None:
        factory = IriFactory()
        assert factory.identifier_scheme("doi").value == (
            factory.identifier_scheme("doi").value
        )


# ── IriFactory: global properties ────────────────────────────────────────────


class TestIriFactoryGlobalProperties:
    """Cross-cutting properties of all IRI minting methods."""

    def test_all_public_methods_return_named_node_or_none(self) -> None:
        """Smoke test: all methods return correct types."""
        factory = IriFactory()

        assert isinstance(factory.paper("a" * 64), (NamedNode, type(None)))
        assert isinstance(
            factory.author(name="test"), (NamedNode, type(None))
        )
        assert isinstance(
            factory.organization(institution="test"), (NamedNode, type(None))
        )
        assert isinstance(
            factory.venue(name="test", year=2024), (NamedNode, type(None))
        )
        assert isinstance(
            factory.source_topic(scheme="arxiv", code="cs.AI"),
            (NamedNode, type(None)),
        )
        assert isinstance(
            factory.ml_entity(entity_type="Task", normalized_name="test"),
            (NamedNode, type(None)),
        )
        ns = Namespaces(venue_resource_ns={"neurips": "https://example.org/resource/neurips/"})
        factory_with_ns = IriFactory(namespaces=ns)
        assert isinstance(
            factory_with_ns.venue_track("Main", venue="neurips"),
            (NamedNode, type(None)),
        )
        assert isinstance(
            factory_with_ns.venue_presentation("Oral", venue="neurips"),
            (NamedNode, type(None)),
        )
        assert isinstance(
            factory_with_ns.venue_resource_ns("neurips"), str
        )
        assert isinstance(
            factory.identifier_scheme("doi"), (NamedNode, type(None))
        )

    def test_deterministic_cross_method(self) -> None:
        """Same IriFactory instance produces identical IRIs on repeated calls."""
        factory = IriFactory()

        assert str(factory.paper("ab" * 32)) == str(factory.paper("ab" * 32))
        assert str(factory.author(name="John Doe")) == str(
            factory.author(name="John Doe")
        )
        assert str(factory.organization(institution="MIT")) == str(
            factory.organization(institution="MIT")
        )
        assert str(factory.venue(name="NeurIPS", year=2024)) == str(
            factory.venue(name="NeurIPS", year=2024)
        )
        assert str(factory.source_topic(scheme="arxiv", code="cs.LG")) == str(
            factory.source_topic(scheme="arxiv", code="cs.LG")
        )
        assert str(
            factory.ml_entity(entity_type="Model", normalized_name="BERT")
        ) == str(
            factory.ml_entity(entity_type="Model", normalized_name="BERT")
        )
