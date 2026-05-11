"""Tests for rdf_converter namespace constants."""

import pytest
from pyoxigraph import NamedNode

from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import (
    IDENTIFIER_SCHEMES,
    ONTOLOGY_VERSIONS,
    Namespaces,
)


NEURIPS_RESOURCE_IRI = "https://duyhxm.github.io/skg-ontology/resource/neurips/"
NEURIPS_EXT_IRI = "https://duyhxm.github.io/skg-ontology/resource/neurips#"

NEURIPS_CONFIG = {
    "base_iri_by_venue": {
        "neurips": NEURIPS_RESOURCE_IRI,
    },
}


class TestNamespacesDefaults:
    """Tests for default Namespaces() instance (no venue config)."""

    def test_skg_prefix(self):
        ns = Namespaces()
        assert ns.skg == "https://duyhxm.github.io/skg-ontology/core#"

    def test_skgr_prefix(self):
        ns = Namespaces()
        assert ns.skgr == "https://duyhxm.github.io/skg-ontology/resource/core/"

    def test_standard_prefixes(self):
        ns = Namespaces()
        assert ns.dcterms == "http://purl.org/dc/terms/"
        assert ns.schema == "https://schema.org/"
        assert ns.foaf == "http://xmlns.com/foaf/0.1/"
        assert ns.skos == "http://www.w3.org/2004/02/skos/core#"
        assert ns.fabio == "http://purl.org/spar/fabio/"
        assert ns.rdf == "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        assert ns.xsd == "http://www.w3.org/2001/XMLSchema#"

    def test_venue_dicts_empty_by_default(self):
        ns = Namespaces()
        assert ns.venue_extension_ns == {}
        assert ns.venue_resource_ns == {}

    def test_resource_ns_returns_none_for_unknown_venue(self):
        ns = Namespaces()
        assert ns.resource_ns("neurips") is None
        assert ns.resource_ns("icml") is None

    def test_extension_ns_returns_none_for_unknown_venue(self):
        ns = Namespaces()
        assert ns.extension_ns("neurips") is None
        assert ns.extension_ns("icml") is None

    def test_resource_ns_is_case_insensitive(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        assert ns.resource_ns("NEURIPS") == ns.resource_ns("neurips")

    def test_extension_ns_is_case_insensitive(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        assert ns.extension_ns("NEURIPS") == ns.extension_ns("neurips")

    def test_prefixes_output_starts_with_at_prefix(self):
        ns = Namespaces()
        output = ns.prefixes()
        assert output.startswith("@prefix")

    def test_prefixes_ends_with_newline(self):
        ns = Namespaces()
        assert ns.prefixes().endswith("\n")

    def test_prefixes_core_prefixes_present(self):
        ns = Namespaces()
        output = ns.prefixes()
        expected_prefixes = [
            "skg",
            "dcterms",
            "schema",
            "foaf",
            "skos",
            "fabio",
            "rdf",
            "rdfs",
            "xsd",
            "skgr",
        ]
        for prefix in expected_prefixes:
            assert f"@prefix {prefix}:" in output, f"Missing prefix: {prefix}"

    def test_prefixes_no_venue_prefixes_without_config(self):
        ns = Namespaces()
        output = ns.prefixes()
        assert "@prefix skg-neurips:" not in output
        assert "@prefix skgr-neurips:" not in output


class TestNamespacesFromConfig:
    def test_from_config_populates_resource_ns(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        assert ns.venue_resource_ns == {
            "neurips": "https://duyhxm.github.io/skg-ontology/resource/neurips/",
        }

    def test_from_config_populates_extension_ns(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        assert ns.venue_extension_ns == {
            "neurips": NEURIPS_EXT_IRI,
        }

    def test_from_config_handles_multiple_venues(self):
        config = {
            "base_iri_by_venue": {
                "neurips": "https://example.org/resource/neurips/",
                "icml": "https://example.org/resource/icml/",
            },
        }
        ns = Namespaces.from_config(config)
        assert ns.resource_ns("neurips") == "https://example.org/resource/neurips/"
        assert ns.resource_ns("icml") == "https://example.org/resource/icml/"
        assert ns.extension_ns("neurips") == "https://example.org/resource/neurips#"
        assert ns.extension_ns("icml") == "https://example.org/resource/icml#"

    def test_from_config_empty_config(self):
        ns = Namespaces.from_config({})
        assert ns.venue_resource_ns == {}
        assert ns.venue_extension_ns == {}

    def test_from_config_missing_base_iri_by_venue(self):
        ns = Namespaces.from_config({"some_other_key": "value"})
        assert ns.venue_resource_ns == {}
        assert ns.venue_extension_ns == {}

    def test_from_config_handles_iri_without_trailing_slash(self):
        config = {
            "base_iri_by_venue": {
                "icml": "http://example.org/icml",
            },
        }
        ns = Namespaces.from_config(config)
        assert ns.resource_ns("icml") == "http://example.org/icml"
        assert ns.extension_ns("icml") == "http://example.org/icml#"


class TestNamespacesVenueLookups:
    """Tests for resource_ns() and extension_ns() with populated venues."""

    def test_resource_ns_neurips(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        expected = "https://duyhxm.github.io/skg-ontology/resource/neurips/"
        assert ns.resource_ns("neurips") == expected

    def test_extension_ns_neurips(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        assert ns.extension_ns("neurips") == NEURIPS_EXT_IRI

    def test_resource_ns_icml(self):
        ns = Namespaces.from_config(
            {"base_iri_by_venue": {"icml": "http://example.org/icml/"}},
        )
        assert ns.resource_ns("icml") == "http://example.org/icml/"

    def test_extension_ns_icml(self):
        ns = Namespaces.from_config(
            {"base_iri_by_venue": {"icml": "http://example.org/icml/"}},
        )
        assert ns.extension_ns("icml") == "http://example.org/icml#"


class TestNamespacesPrefixesWithVenues:
    """Tests for prefixes() output with populated venue dicts."""

    def test_prefixes_contains_skg_venue_when_configured(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        output = ns.prefixes()
        assert "@prefix skg-neurips:" in output

    def test_prefixes_contains_skgr_venue_when_configured(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        output = ns.prefixes()
        assert "@prefix skgr-neurips:" in output

    def test_prefixes_all_prefixes_present(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        output = ns.prefixes()
        expected_prefixes = [
            "skg",
            "skg-neurips",
            "dcterms",
            "schema",
            "foaf",
            "skos",
            "fabio",
            "rdf",
            "rdfs",
            "xsd",
            "skgr",
            "skgr-neurips",
        ]
        for prefix in expected_prefixes:
            assert f"@prefix {prefix}:" in output, f"Missing prefix: {prefix}"

    def test_prefixes_multiple_venues(self):
        config = {
            "base_iri_by_venue": {
                "neurips": "https://example.org/resource/neurips/",
                "icml": "https://example.org/resource/icml/",
            },
        }
        ns = Namespaces.from_config(config)
        output = ns.prefixes()
        assert "@prefix skg-neurips:" in output
        assert "@prefix skgr-neurips:" in output
        assert "@prefix skg-icml:" in output
        assert "@prefix skgr-icml:" in output


class TestNamespacesCurie:
    """Tests for curie() resolution."""

    def test_core_prefix(self):
        ns = Namespaces()
        result = ns.curie("skg", "hasTrack")
        assert result == NamedNode("https://duyhxm.github.io/skg-ontology/core#hasTrack")

    def test_unknown_prefix_returns_none(self):
        ns = Namespaces()
        assert ns.curie("unknown", "foo") is None

    def test_invalid_prefix_no_hyphen_returns_none(self):
        ns = Namespaces()
        assert ns.curie("skgneurips", "foo") is None

    def test_venue_extension_curie(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        result = ns.curie("skg-neurips", "hasTrack")
        assert result == NamedNode(f"{NEURIPS_EXT_IRI}hasTrack")

    def test_venue_resource_curie(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        result = ns.curie("skgr-neurips", "paper123")
        expected = "https://duyhxm.github.io/skg-ontology/resource/neurips/paper123"
        assert result == NamedNode(expected)

    def test_unknown_venue_curie_returns_none(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        assert ns.curie("skg-icml", "foo") is None
        assert ns.curie("skgr-icml", "foo") is None

    def test_unknown_tag_returns_none(self):
        ns = Namespaces.from_config(NEURIPS_CONFIG)
        assert ns.curie("foo-neurips", "bar") is None

    def test_multiple_venue_resolution(self):
        config = {
            "base_iri_by_venue": {
                "icml": "http://example.org/icml/",
                "neurips": "https://duyhxm.github.io/skg-ontology/resource/neurips/",
            },
        }
        ns = Namespaces.from_config(config)
        assert ns.curie("skg-icml", "hasTrack") == NamedNode("http://example.org/icml#hasTrack")
        assert ns.curie("skgr-icml", "paper") == NamedNode("http://example.org/icml/paper")
        assert ns.curie("skg-neurips", "hasTrack") == NamedNode(f"{NEURIPS_EXT_IRI}hasTrack")


class TestNamespacesDefaultCurieWithoutConfig:
    """curie() with default Namespaces() should return None for venue prefixes."""

    def test_curie_venue_prefix_returns_none_without_config(self):
        ns = Namespaces()
        assert ns.curie("skg-neurips", "hasTrack") is None
        assert ns.curie("skgr-neurips", "paper") is None


class TestOntologyVersions:
    def test_has_all_three_versions(self):
        assert set(ONTOLOGY_VERSIONS.keys()) == {
            "skg-core",
            "skg-neurips-extension",
            "skg-neurips-seed",
        }

    def test_all_versions_are_6_0_0(self):
        for version in ONTOLOGY_VERSIONS.values():
            assert version == "6.0.0"


class TestIdentifierSchemes:
    def test_has_all_schemes(self):
        assert set(IDENTIFIER_SCHEMES.keys()) == {"doi", "arxiv", "openreview"}

    def test_scheme_iris(self):
        assert IDENTIFIER_SCHEMES["doi"] == "skgr:doiScheme"
        assert IDENTIFIER_SCHEMES["arxiv"] == "skgr:arxivScheme"
        assert IDENTIFIER_SCHEMES["openreview"] == "skgr:openReviewScheme"
