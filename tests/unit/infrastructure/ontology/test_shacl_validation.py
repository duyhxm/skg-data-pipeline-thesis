from __future__ import annotations

from pathlib import Path
import re

import pytest
from pyoxigraph import RdfFormat, Store
from rdflib import Graph


PROJECT_ROOT = Path(__file__).resolve().parents[4]
ONTOLOGY_DIR = PROJECT_ROOT / "src/skg_pipeline/infrastructure/ontology"
FIXTURE_DIR = PROJECT_ROOT / "tests/fixtures/ontology/shacl"

CORE_SHAPES_PATH = ONTOLOGY_DIR / "skg-core.shacl.ttl"
EXT_SHAPES_PATH = ONTOLOGY_DIR / "skg-neurips-extension.shacl.ttl"


def _validate_with_pyshacl(
    data_path: Path,
    *,
    include_extension: bool = False,
    allow_warnings: bool = False,
) -> tuple[bool, Graph, str]:
    pyshacl = pytest.importorskip("pyshacl")
    validate = pyshacl.validate

    data_graph = Graph()
    data_graph.parse(data_path, format="turtle")

    shapes_graph = Graph()
    shapes_graph.parse(CORE_SHAPES_PATH, format="turtle")
    if include_extension:
        shapes_graph.parse(EXT_SHAPES_PATH, format="turtle")

    conforms, report_graph, report_text = validate(
        data_graph,
        shacl_graph=shapes_graph,
        inference="none",
        allow_warnings=allow_warnings,
        advanced=True,
    )
    return bool(conforms), report_graph, str(report_text)


def _query_violation_counts_with_pyoxigraph(data_path: Path) -> dict[str, int]:
    store = Store()
    store.load(data_path.read_bytes(), format=RdfFormat.TURTLE)

    checks = {
        # Identifier annotation must target <<ScholarlyWork hasIdentifier IdentifierScheme>>.
        "identifier_target_shape": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          << ?s ?p ?o >> skg:hasIdentifierValue ?v .
          FILTER (
            ?p != skg:hasIdentifier ||
            NOT EXISTS { ?s a skg:ScholarlyWork . } ||
            NOT EXISTS { ?o a skg:IdentifierScheme . }
          )
        }
        """,
        # Identifier annotation must have exactly one literal.
        "identifier_value_cardinality": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          {
            SELECT ?s ?p ?o (COUNT(?v) AS ?value_count)
            WHERE {
              << ?s ?p ?o >> skg:hasIdentifierValue ?v .
            }
            GROUP BY ?s ?p ?o
            HAVING (?value_count != 1)
          }
        }
        """,
        # Every hasIdentifier edge must have an identifier-value annotation.
        "identifier_missing_value": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          ?paper a skg:ScholarlyWork ;
                 skg:hasIdentifier ?scheme .
          FILTER NOT EXISTS {
            << ?paper skg:hasIdentifier ?scheme >> skg:hasIdentifierValue ?v .
          }
        }
        """,
        # Topic sourceSystem annotation must target <<ScholarlyWork hasSourceTopic SourceTopic>>.
        "topic_source_target_shape": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          << ?s ?p ?o >> skg:sourceSystem ?src .
          FILTER (
            ?p != skg:hasSourceTopic ||
            NOT EXISTS { ?s a skg:ScholarlyWork . } ||
            NOT EXISTS { ?o a skg:SourceTopic . }
          )
        }
        """,
        # Topic confidence annotation must target <<ScholarlyWork hasSourceTopic SourceTopic>>.
        "topic_confidence_target_shape": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          << ?s ?p ?o >> skg:confidenceScore ?score .
          FILTER (
            ?p != skg:hasSourceTopic ||
            NOT EXISTS { ?s a skg:ScholarlyWork . } ||
            NOT EXISTS { ?o a skg:SourceTopic . }
          )
        }
        """,
        # Topic annotation should include sourceSystem.
        "topic_missing_source_system": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          << ?s skg:hasSourceTopic ?o >> ?any_pred ?any_obj .
          FILTER NOT EXISTS {
            << ?s skg:hasSourceTopic ?o >> skg:sourceSystem ?src .
          }
        }
        """,
        # Confidence score must stay in [0,1].
        "topic_confidence_range": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          << ?s skg:hasSourceTopic ?o >> skg:confidenceScore ?score .
          FILTER (?score < 0.0 || ?score > 1.0)
        }
        """,
        # Confidence score must be xsd:decimal.
        "topic_confidence_datatype": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          << ?s skg:hasSourceTopic ?o >> skg:confidenceScore ?score .
          FILTER (datatype(?score) != xsd:decimal)
        }
        """,
        # Each paper can have at most one canonical identifier scheme.
        "canonical_max_one": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          {
            SELECT ?paper
            WHERE {
              ?paper a skg:ScholarlyWork ;
                     skg:hasCanonicalIdentifier ?canonical .
            }
            GROUP BY ?paper
            HAVING (COUNT(?canonical) > 1)
          }
        }
        """,
        # Canonical identifier must be one of hasIdentifier objects on the same paper.
        "canonical_member_of_identifier_set": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          ?paper a skg:ScholarlyWork ;
                 skg:hasCanonicalIdentifier ?canonical .
          FILTER NOT EXISTS {
            ?paper skg:hasIdentifier ?canonical .
          }
        }
        """,
        # hasAuthor must target Agent semantics in this profile.
        "has_author_target_agent": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          ?paper a skg:ScholarlyWork ;
                 skg:hasAuthor ?author .
          FILTER NOT EXISTS {
            ?author a ?agent_type .
            VALUES ?agent_type { skg:Agent skg:Person skg:Organization }
          }
        }
        """,
        # Author-affiliation annotation must target <<ScholarlyWork hasAuthor Agent>>.
        "author_affiliation_target_shape": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          << ?s ?p ?o >> skg:affiliatedWith ?org .
          FILTER (
            ?p != skg:hasAuthor ||
            NOT EXISTS { ?s a skg:ScholarlyWork . } ||
            NOT EXISTS {
              ?o a ?agent_type .
              VALUES ?agent_type { skg:Agent skg:Person skg:Organization }
            }
          )
        }
        """,
        # Author-affiliation annotation object must be Organization.
        "author_affiliation_object_organization": """
        PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
        SELECT (COUNT(*) AS ?count)
        WHERE {
          << ?s skg:hasAuthor ?o >> skg:affiliatedWith ?org .
          FILTER NOT EXISTS { ?org a skg:Organization . }
        }
        """,
    }

    counts: dict[str, int] = {}
    for check_name, query in checks.items():
        result = store.query(query)
        check_total = 0
        for row in result:
            literal_text = str(row["count"])
            matched = re.search(r'"(\d+)"', literal_text)
            if matched is None:
                raise ValueError(f"Unexpected COUNT() literal: {literal_text}")
            check_total += int(matched.group(1))
        counts[check_name] = check_total
    return counts


def test_shacl_files_are_parseable() -> None:
    graph = Graph()
    graph.parse(CORE_SHAPES_PATH, format="turtle")
    graph.parse(EXT_SHAPES_PATH, format="turtle")
    assert len(graph) > 0


def test_core_shapes_accept_valid_fixture() -> None:
    conforms, _, _ = _validate_with_pyshacl(FIXTURE_DIR / "core_conformant.ttl")
    assert conforms is True


def test_core_shapes_reject_missing_title() -> None:
    conforms, _, report_text = _validate_with_pyshacl(FIXTURE_DIR / "core_missing_title.ttl")
    assert conforms is False
    assert "dcterms:title" in report_text


def test_core_shapes_reject_invalid_issued_datatype() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_invalid_issued_datatype.ttl"
    )
    assert conforms is False
    assert "dcterms:issued" in report_text


def test_core_shapes_reject_invalid_abstract_datatype() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_invalid_abstract_datatype.ttl"
    )
    assert conforms is False
    assert "dcterms:abstract" in report_text


def test_core_shapes_reject_invalid_url_datatype() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_invalid_url_datatype.ttl"
    )
    assert conforms is False
    assert "schema:url" in report_text


def test_core_shapes_reject_invalid_content_url_datatype() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_invalid_content_url_datatype.ttl"
    )
    assert conforms is False
    assert "schema:contentUrl" in report_text


def test_core_shapes_reject_non_iri_author_value() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_invalid_has_author_nodekind.ttl"
    )
    assert conforms is False
    assert "skg:hasAuthor" in report_text


def test_core_shapes_reject_non_agent_author_target() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_invalid_has_author_target.ttl"
    )
    assert conforms is False
    assert "skg:hasAuthor" in report_text


def test_core_shapes_reject_person_missing_name() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_person_missing_name.ttl"
    )
    assert conforms is False
    assert "Person must include schema:name." in report_text


def test_core_shapes_reject_organization_missing_name() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_org_missing_name.ttl"
    )
    assert conforms is False
    assert "Organization must include schema:name." in report_text


def test_core_shapes_reject_invalid_org_country_datatype() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_org_invalid_address_country_datatype.ttl"
    )
    assert conforms is False
    assert "schema:addressCountry" in report_text


def test_core_shapes_reject_invalid_relation_target() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_invalid_relation.ttl"
    )
    assert conforms is False
    assert "skg:addresses" in report_text


def test_core_shapes_reject_invalid_proposes_family_target() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_invalid_proposes_target.ttl"
    )
    assert conforms is False
    assert "skg:proposes" in report_text


def test_core_shapes_reject_invalid_uses_family_target() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_invalid_uses_target.ttl"
    )
    assert conforms is False
    assert "skg:uses" in report_text


def test_core_shapes_reject_legacy_title_predicate() -> None:
    conforms, _, report_text = _validate_with_pyshacl(
        FIXTURE_DIR / "core_legacy_predicate.ttl"
    )
    assert conforms is False
    assert "dcterms:title" in report_text


def test_extension_shape_conformance() -> None:
    conforms, _, _ = _validate_with_pyshacl(
        FIXTURE_DIR / "extension_conformant.ttl",
        include_extension=True,
    )
    assert conforms is True


def test_extension_shape_warning_policy() -> None:
    non_conform, _, _ = _validate_with_pyshacl(
        FIXTURE_DIR / "extension_invalid.ttl",
        include_extension=True,
        allow_warnings=False,
    )
    assert non_conform is False

    conforms_when_allowed, _, _ = _validate_with_pyshacl(
        FIXTURE_DIR / "extension_invalid.ttl",
        include_extension=True,
        allow_warnings=True,
    )
    assert conforms_when_allowed is True


def test_rdfstar_policy_workaround_accepts_valid_fixture() -> None:
    # pySHACL (rdflib backend) does not consistently enforce RDF-star quoted
    # triple constraints in this suite, so RDF-star policy enforcement is covered
    # via pyoxigraph SPARQL checks below.
    violation_counts = _query_violation_counts_with_pyoxigraph(
        FIXTURE_DIR / "rdfstar_identifier_valid.ttls"
    )
    assert sum(violation_counts.values()) == 0


def test_rdfstar_policy_workaround_rejects_invalid_fixture() -> None:
    violation_counts = _query_violation_counts_with_pyoxigraph(
        FIXTURE_DIR / "rdfstar_identifier_invalid.ttls"
    )
    assert sum(violation_counts.values()) > 0


def test_rdfstar_policy_workaround_rejects_identifier_missing_value() -> None:
    violation_counts = _query_violation_counts_with_pyoxigraph(
        FIXTURE_DIR / "rdfstar_identifier_missing_value.ttls"
    )
    assert violation_counts["identifier_missing_value"] > 0


def test_rdfstar_policy_workaround_rejects_invalid_confidence_datatype() -> None:
    violation_counts = _query_violation_counts_with_pyoxigraph(
        FIXTURE_DIR / "rdfstar_confidence_invalid_datatype.ttls"
    )
    assert violation_counts["topic_confidence_datatype"] > 0


def test_rdfstar_policy_workaround_rejects_multiple_canonical_identifier() -> None:
    violation_counts = _query_violation_counts_with_pyoxigraph(
        FIXTURE_DIR / "rdfstar_canonical_multiple.ttls"
    )
    assert violation_counts["canonical_max_one"] > 0


def test_rdfstar_policy_workaround_rejects_canonical_not_in_identifier_set() -> None:
    violation_counts = _query_violation_counts_with_pyoxigraph(
        FIXTURE_DIR / "rdfstar_canonical_not_in_set.ttls"
    )
    assert violation_counts["canonical_member_of_identifier_set"] > 0


def test_rdfstar_policy_workaround_accepts_canonical_consistent_fixture() -> None:
    violation_counts = _query_violation_counts_with_pyoxigraph(
        FIXTURE_DIR / "rdfstar_canonical_valid.ttls"
    )
    assert violation_counts["canonical_max_one"] == 0
    assert violation_counts["canonical_member_of_identifier_set"] == 0


def test_rdfstar_policy_workaround_accepts_author_affiliation_valid_fixture() -> None:
    violation_counts = _query_violation_counts_with_pyoxigraph(
        FIXTURE_DIR / "rdfstar_author_affiliation_valid.ttls"
    )
    assert violation_counts["has_author_target_agent"] == 0
    assert violation_counts["author_affiliation_target_shape"] == 0
    assert violation_counts["author_affiliation_object_organization"] == 0


def test_rdfstar_policy_workaround_rejects_author_affiliation_invalid_fixture() -> None:
    violation_counts = _query_violation_counts_with_pyoxigraph(
        FIXTURE_DIR / "rdfstar_author_affiliation_invalid.ttls"
    )
    assert violation_counts["has_author_target_agent"] > 0
    assert violation_counts["author_affiliation_target_shape"] > 0
    assert violation_counts["author_affiliation_object_organization"] > 0
