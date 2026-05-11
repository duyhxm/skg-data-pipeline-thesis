"""Tests for predicate contracts and entity type mappings.

Includes a TTL parity test that validates the in-code domain/range map
against the authoritative skg-core.ttl ontology.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pyoxigraph import (
    NamedNode,
    RdfFormat,
    Store,
)

from skg_pipeline.modules.stage6_graph_export.rdf_converter.predicate_contracts import (
    ENTITY_TYPE_CLASS_MAP,
    METHOD_SUBTYPES,
    ML_ENTITY_UNION,
    PAPER_RELATION_PREDICATE_MAP,
    PREDICATE_DOMAIN_RANGE_MAP,
    PREDICATE_KEYWORD_MAP,
    SKOS_ENTITY_TYPES,
    SKOS_PREF_LABEL_TYPES,
    validate_triple,
)

# ── Helpers ────────────────────────────────────────────────────────────────────

NS_SKG = "https://duyhxm.github.io/skg-ontology/core#"

ENTITY_TYPE_TO_IRI: dict[str, str] = {
    "Model": NS_SKG + "Model",
    "Architecture": NS_SKG + "Architecture",
    "Task": NS_SKG + "Task",
    "Dataset": NS_SKG + "Dataset",
    "ModelDesignAndTrainingMethod": NS_SKG + "ModelDesignAndTrainingMethod",
    "DataProcessingMethod": NS_SKG + "DataProcessingMethod",
    "EvaluationMethod": NS_SKG + "EvaluationMethod",
    "LearningParadigm": NS_SKG + "LearningParadigm",
    "ScholarlyWork": NS_SKG + "ScholarlyWork",
    "Method": NS_SKG + "Method",
}


@pytest.fixture(scope="module")
def skg_store() -> Store:
    """Load skg-core.ttl into an in-memory pyoxigraph Store."""
    ttl_path = (
        Path(__file__).resolve().parents[5]
        / "src"
        / "skg_pipeline"
        / "infrastructure"
        / "ontology"
        / "skg-core.ttl"
    )
    store = Store()
    store.load(ttl_path.read_bytes(), RdfFormat.TURTLE)
    return store


def _predicate_iri(curie: str) -> NamedNode:
    """Convert a CURIE like ``'skg:solves'`` to a ``NamedNode``."""
    local = curie.split(":", 1)[1]
    return NamedNode(NS_SKG + local)


def _resolve_entity_short_name(iri: str) -> str:
    """Resolve a full IRI to a short entity name or return the IRI as-is."""
    for short, full_iri in ENTITY_TYPE_TO_IRI.items():
        if iri == full_iri:
            return short
    return iri


def _rdfs_domain_range(
    store: Store,
    curie: str,
) -> tuple[set[str], set[str]]:
    """Query skg-core ontology for rdfs:domain and rdfs:range of a predicate.

    Uses ``quads_for_pattern`` to extract domain/range triples. NamedNode
    objects are resolved to entity short names; blank nodes are reported
    as ``"<union>"``.

    Returns:
        ``(set of short-names of domain IRIs, set of short-names of range IRIs)``.
    """
    p_iri = _predicate_iri(curie)
    rdfs_domain = NamedNode("http://www.w3.org/2000/01/rdf-schema#domain")
    rdfs_range = NamedNode("http://www.w3.org/2000/01/rdf-schema#range")

    domains: set[str] = set()
    for quad in store.quads_for_pattern(subject=p_iri, predicate=rdfs_domain, object=None, graph_name=None):
        obj = quad.object
        if isinstance(obj, NamedNode):
            domains.add(_resolve_entity_short_name(obj.value))
        else:
            domains.add("<union>")

    ranges: set[str] = set()
    for quad in store.quads_for_pattern(subject=p_iri, predicate=rdfs_range, object=None, graph_name=None):
        obj = quad.object
        if isinstance(obj, NamedNode):
            ranges.add(_resolve_entity_short_name(obj.value))
        else:
            ranges.add("<union>")

    return domains, ranges


# ── TTL Parity Tests ───────────────────────────────────────────────────────────


class TestTtlParity:
    """Validate PREDICATE_DOMAIN_RANGE_MAP against skg-core.ttl."""

    def test_all_predicates_declared_as_object_property(self, skg_store: Store) -> None:
        """Every predicate in the map must be declared as owl:ObjectProperty."""
        owl_op = NamedNode("http://www.w3.org/2002/07/owl#ObjectProperty")
        rdf_type = NamedNode("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")

        for curie in PREDICATE_DOMAIN_RANGE_MAP:
            p_iri = _predicate_iri(curie)
            result = skg_store.query(
                f"ASK {{ <{p_iri.value}> a <{owl_op.value}> }}",
            )
            # QueryBoolean is truthy/falsy
            assert result, f"{curie} is not declared as owl:ObjectProperty in skg-core.ttl"

    def test_all_predicates_have_domain_and_range(self, skg_store: Store) -> None:
        """Every predicate in the map must have rdfs:domain and rdfs:range."""
        for curie in PREDICATE_DOMAIN_RANGE_MAP:
            domains, ranges = _rdfs_domain_range(skg_store, curie)
            assert len(domains) >= 1, f"{curie} has no rdfs:domain in ontology"
            assert len(ranges) >= 1, f"{curie} has no rdfs:range in ontology"

    def test_simple_predicate_domain_range_match(self, skg_store: Store) -> None:
        """For single-class domain/range predicates, verify IRI alignment.

        Predicates with unionOf range/domain are skipped (tested separately).
        """
        # Predicates whose domain AND range are both single named classes
        # (no unionOf, no METHOD_SUBTYPES)
        simple_checks: list[tuple[str, str, str]] = [
            ("skg:solves", "Model", "Task"),
            ("skg:isTrainedOn", "Model", "Dataset"),
            ("skg:isEvaluatedOn", "Model", "Dataset"),
            ("skg:isInstanceOf", "Model", "Architecture"),
            ("skg:applies", "Model", "ModelDesignAndTrainingMethod"),
            ("skg:incorporates", "Architecture", "ModelDesignAndTrainingMethod"),
            ("skg:supports", "Dataset", "Task"),
            ("skg:modelVariantOf", "Model", "Model"),
            ("skg:architectureVariantOf", "Architecture", "Architecture"),
            ("skg:isEvaluatedBy", "Model", "EvaluationMethod"),
        ]
        for curie, exp_domain, exp_range in simple_checks:
            domains, ranges = _rdfs_domain_range(skg_store, curie)
            assert exp_domain in domains, (
                f"{curie}: expected domain '{exp_domain}' in {domains}"
            )
            assert exp_range in ranges, (
                f"{curie}: expected range '{exp_range}' in {ranges}"
            )

    def test_proposes_has_union_range(self, skg_store: Store) -> None:
        """skg:proposes must have unionOf range per the ontology."""
        _, ranges = _rdfs_domain_range(skg_store, "skg:proposes")
        assert "<union>" in ranges, "skg:proposes should have unionOf range"

    def test_uses_has_union_range(self, skg_store: Store) -> None:
        """skg:uses must have unionOf range per the ontology."""
        _, ranges = _rdfs_domain_range(skg_store, "skg:uses")
        assert "<union>" in ranges, "skg:uses should have unionOf range"

    def test_designed_for_has_union_domain(self, skg_store: Store) -> None:
        """skg:designedFor must have unionOf domain per the ontology."""
        domains, _ = _rdfs_domain_range(skg_store, "skg:designedFor")
        assert "<union>" in domains, "skg:designedFor should have unionOf domain"

    def test_method_variant_of_maps_to_abstract_method(self, skg_store: Store) -> None:
        """skg:methodVariantOf ontology domain/range is skg:Method (abstract).

        Our map uses concrete METHOD_SUBTYPES (a design decision), but we
        verify the ontology role is the abstract parent.
        """
        domains, ranges = _rdfs_domain_range(skg_store, "skg:methodVariantOf")
        assert "Method" in domains or "<union>" in domains, (
            f"skg:methodVariantOf domain should include 'Method' or be union; got {domains}"
        )
        assert "Method" in ranges or "<union>" in ranges, (
            f"skg:methodVariantOf range should include 'Method' or be union; got {ranges}"
        )

    def test_mentions_range_is_scholarly_entity(self, skg_store: Store) -> None:
        """skg:mentions ontology range is skg:ScholarlyEntity (superclass).

        Our map uses concrete entity types; verify the ontology declares
        the superclass.
        """
        _, ranges = _rdfs_domain_range(skg_store, "skg:mentions")
        # skg:ScholarlyEntity is not in ENTITY_TYPE_TO_IRI
        assert any(
            "ScholarlyEntity" in r or "<union>" in r
            for r in ranges
        ), f"skg:mentions range should be ScholarlyEntity or union; got {ranges}"


# ── Domain/Range Map Tests ─────────────────────────────────────────────────────


class TestPredicateDomainRangeMap:
    def test_all_16_predicates_present(self) -> None:
        assert len(PREDICATE_DOMAIN_RANGE_MAP) == 16

    def test_skg_solves_domain_range(self) -> None:
        domain, range_ = PREDICATE_DOMAIN_RANGE_MAP["skg:solves"]
        assert "Model" in domain
        assert "Task" in range_

    def test_skg_mentions_includes_learning_paradigm(self) -> None:
        domain, range_ = PREDICATE_DOMAIN_RANGE_MAP["skg:mentions"]
        assert "LearningParadigm" in range_

    def test_method_variant_of_accepts_method_subtypes(self) -> None:
        domain, range_ = PREDICATE_DOMAIN_RANGE_MAP["skg:methodVariantOf"]
        for subtype in METHOD_SUBTYPES:
            assert subtype in domain
            assert subtype in range_

    def test_skg_proposes_accepts_all_ml_entities(self) -> None:
        domain, range_ = PREDICATE_DOMAIN_RANGE_MAP["skg:proposes"]
        for entity_type in ML_ENTITY_UNION:
            assert entity_type in range_, f"{entity_type} not in proposes range"
        for subtype in METHOD_SUBTYPES:
            assert subtype in range_, f"{subtype} not in proposes range"

    def test_skg_uses_excludes_task(self) -> None:
        domain, range_ = PREDICATE_DOMAIN_RANGE_MAP["skg:uses"]
        assert "Task" not in range_


# ── validate_triple Tests ─────────────────────────────────────────────────────


class TestValidateTriple:
    def test_valid_pair_returns_true(self) -> None:
        assert validate_triple("skg:solves", "Model", "Task") is True

    def test_invalid_subject_returns_false(self) -> None:
        assert validate_triple("skg:solves", "Dataset", "Task") is False

    def test_invalid_object_returns_false(self) -> None:
        assert validate_triple("skg:solves", "Model", "Dataset") is False

    def test_unknown_predicate_returns_false(self) -> None:
        assert validate_triple("skg:unknown", "Model", "Task") is False

    def test_scholarly_work_domain_valid(self) -> None:
        assert validate_triple("skg:proposes", "ScholarlyWork", "Model") is True
        assert validate_triple("skg:mentions", "ScholarlyWork", "LearningParadigm") is True

    def test_scholarly_work_domain_not_valid_for_model_predicates(self) -> None:
        assert validate_triple("skg:solves", "ScholarlyWork", "Task") is False

    def test_designed_for_accepts_multiple_domains(self) -> None:
        assert validate_triple("skg:designedFor", "Architecture", "Task") is True
        assert validate_triple("skg:designedFor", "LearningParadigm", "Task") is True
        assert validate_triple("skg:designedFor", "ModelDesignAndTrainingMethod", "Task") is True


# ── Predicate Keyword Map Tests ────────────────────────────────────────────────


class TestKeywordMap:
    def test_all_12_keywords_mapped(self) -> None:
        assert len(PREDICATE_KEYWORD_MAP) == 12

    def test_keyword_resolution(self) -> None:
        assert PREDICATE_KEYWORD_MAP["solves"] == "skg:solves"
        assert PREDICATE_KEYWORD_MAP["is_trained_on"] == "skg:isTrainedOn"
        assert PREDICATE_KEYWORD_MAP["is_evaluated_on"] == "skg:isEvaluatedOn"
        assert PREDICATE_KEYWORD_MAP["designed_for"] == "skg:designedFor"
        assert PREDICATE_KEYWORD_MAP["is_evaluated_by"] == "skg:isEvaluatedBy"


class TestPaperRelationMap:
    def test_all_4_relations_mapped(self) -> None:
        assert len(PAPER_RELATION_PREDICATE_MAP) == 4

    def test_relation_resolution(self) -> None:
        assert PAPER_RELATION_PREDICATE_MAP["proposes"] == "skg:proposes"
        assert PAPER_RELATION_PREDICATE_MAP["addresses"] == "skg:addresses"
        assert PAPER_RELATION_PREDICATE_MAP["mentions"] == "skg:mentions"
        assert PAPER_RELATION_PREDICATE_MAP["uses"] == "skg:uses"


# ── Entity Type Class Map Tests ────────────────────────────────────────────────


class TestEntityTypeClassMap:
    def test_all_8_types_present(self) -> None:
        assert len(ENTITY_TYPE_CLASS_MAP) == 8

    def test_model_has_multi_inheritance(self) -> None:
        classes = ENTITY_TYPE_CLASS_MAP["Model"]
        assert "skg:Model" in classes
        assert "skos:Concept" in classes

    def test_task_has_skos_concept(self) -> None:
        classes = ENTITY_TYPE_CLASS_MAP["Task"]
        assert "skg:Task" in classes
        assert "skos:Concept" in classes

    def test_dataset_has_fabio(self) -> None:
        classes = ENTITY_TYPE_CLASS_MAP["Dataset"]
        assert "fabio:Dataset" in classes

    def test_learning_paradigm_has_single_class(self) -> None:
        classes = ENTITY_TYPE_CLASS_MAP["LearningParadigm"]
        assert "skg:LearningParadigm" in classes
        assert "skos:Concept" in classes


# ── Entity Type Set Tests ──────────────────────────────────────────────────────


class TestEntityTypeSets:
    def test_ml_entity_union_size(self) -> None:
        assert len(ML_ENTITY_UNION) == 4

    def test_method_subtypes_size(self) -> None:
        assert len(METHOD_SUBTYPES) == 3

    def test_skos_entity_types_size(self) -> None:
        assert len(SKOS_ENTITY_TYPES) == 8

    def test_skos_pref_label_types_same_as_skos(self) -> None:
        assert SKOS_PREF_LABEL_TYPES is SKOS_ENTITY_TYPES

    def test_ml_entity_union_contains_core_types(self) -> None:
        assert "Model" in ML_ENTITY_UNION
        assert "Architecture" in ML_ENTITY_UNION
        assert "Task" in ML_ENTITY_UNION
        assert "Dataset" in ML_ENTITY_UNION

    def test_learning_paradigm_not_in_ml_union(self) -> None:
        assert "LearningParadigm" not in ML_ENTITY_UNION
