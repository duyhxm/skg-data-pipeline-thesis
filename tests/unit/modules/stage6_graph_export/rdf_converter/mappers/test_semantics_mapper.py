"""Tests for SemanticsMapper — CSO topics, ML entities, paper relations, pairwise relationships."""

from __future__ import annotations

from logging import Logger
from unittest.mock import MagicMock

from pyoxigraph import (
    NamedNode,
    Literal,
    Store,
    Triple,
)

from skg_pipeline.modules.stage6_graph_export.rdf_converter.iri_factory import (
    IriFactory,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base import (
    MapperContext,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.semantics_mapper import (
    SemanticsMapper,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import (
    Namespaces,
)

from skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder import (
    count_quads,
)


# ── Helpers ────────────────────────────────────────────────────────────────────


def _make_context(
    *,
    emit_warnings: bool = True,
) -> MapperContext:
    """Build a MapperContext with defaults suitable for testing."""
    ns = Namespaces()
    iri_factory = IriFactory(namespaces=ns)
    config = {
        "mappers": {
            "semantics": {
                "emit_predicate_invalid_warnings": emit_warnings,
            },
        },
    }
    logger = MagicMock(spec=Logger)
    return MapperContext(
        config=config,
        iri_factory=iri_factory,
        namespaces=ns,
        logger=logger,
        venue="test",
    )


PAPER_ID = "a" * 64  # 64-char hex paper_id

_SKG = "https://duyhxm.github.io/skg-ontology/core#"
_RDFS = "http://www.w3.org/2000/01/rdf-schema#"
_SKOS = "http://www.w3.org/2004/02/skos/core#"
_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_XSD = "http://www.w3.org/2001/XMLSchema#"
_FABIO = "http://purl.org/spar/fabio/"


def _named(iri_str: str) -> NamedNode:
    return NamedNode(iri_str)


def _has_triple(
    store: Store,
    subject: NamedNode | None = None,
    predicate: NamedNode | None = None,
    object_: NamedNode | Literal | None = None,
) -> bool:
    """Check if the store has at least one quad matching (s, p, o)."""
    for quad in store.quads_for_pattern(subject, predicate, object_, None):
        # When all three are specified, any match is good
        if subject is None or quad.subject == subject:
            if predicate is None or quad.predicate == predicate:
                if object_ is None or quad.object == object_:
                    return True
    return False


def _has_reified_annotation(
    store: Store,
    quoted_subject: NamedNode,
    quoted_predicate: NamedNode,
    quoted_object: NamedNode | Literal,
    annotation_predicate: NamedNode | None = None,
    annotation_object: NamedNode | Literal | None = None,
) -> bool:
    """Check the store for a reified annotation matching the given triple + optional annotation."""
    inner = Triple(quoted_subject, quoted_predicate, quoted_object)
    for quad in store.quads_for_pattern(None, None, None, None):
        if isinstance(quad.object, Triple) and quad.object == inner:
            if annotation_predicate is None and annotation_object is None:
                return True
            # Found the reification — now check for the specific annotation
            for ann_quad in store.quads_for_pattern(
                quad.subject, annotation_predicate, annotation_object, None,
            ):
                return True
    return False


# ── Test Suite ─────────────────────────────────────────────────────────────────


class TestCsoTopics:
    """CSO topic emission and RDF 1.2 reifier annotations."""

    def test_cso_topic_with_confidence(self) -> None:
        """CSO topic with confidence_score emits correct RDF 1.2 annotation."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "cso_topics": [
                    {
                        "topic": "deep learning",
                        "confidence_score": "0.95",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        assert result.quads_added >= 2  # rdfs:label + hasSourceTopic
        assert result.quoted_triples_added == 2  # sourceSystem + confidenceScore
        assert result.predicate_invalid_count == 0

        # Compute expected IRIs
        paper_iri = ctx.iri_factory.paper(PAPER_ID)
        topic_iri = ctx.iri_factory.source_topic(scheme="cso", code="deep learning")
        assert paper_iri is not None
        assert topic_iri is not None

        # Verify rdfs:label for topic
        rdfs_label = _named(f"{_RDFS}label")
        assert _has_triple(
            store, topic_iri, rdfs_label, Literal("deep learning", language="en"),
        )

        # Verify hasSourceTopic edge
        skg_has_source_topic = _named(f"{_SKG}hasSourceTopic")
        assert _has_triple(store, paper_iri, skg_has_source_topic, topic_iri)

        # Verify reified annotation
        assert _has_reified_annotation(
            store,
            paper_iri,
            skg_has_source_topic,
            topic_iri,
            _named(f"{_SKG}sourceSystem"),
            Literal("cso_enrichment"),
        )
        assert _has_reified_annotation(
            store,
            paper_iri,
            skg_has_source_topic,
            topic_iri,
            _named(f"{_SKG}confidenceScore"),
            Literal("0.95", datatype=_named(f"{_XSD}decimal")),
        )

    def test_cso_topic_label_in_label_field(self) -> None:
        """CSO topic label extracted from ``label`` field instead of ``topic``."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "cso_topics": [
                    {"label": "reinforcement learning", "confidence_score": "0.80"},
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        assert result.quads_added >= 2
        topic_iri = ctx.iri_factory.source_topic(
            scheme="cso", code="reinforcement learning"
        )
        assert topic_iri is not None
        rdfs_label = _named(f"{_RDFS}label")
        assert _has_triple(
            store,
            topic_iri,
            rdfs_label,
            Literal("reinforcement learning", language="en"),
        )

    def test_cso_topic_name_field(self) -> None:
        """CSO topic label extracted from ``name`` field."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "cso_topics": [
                    {"name": "transfer learning", "score": "0.70"},
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        assert result.quads_added >= 2
        topic_iri = ctx.iri_factory.source_topic(
            scheme="cso", code="transfer learning"
        )
        assert topic_iri is not None
        rdfs_label = _named(f"{_RDFS}label")
        assert _has_triple(
            store,
            topic_iri,
            rdfs_label,
            Literal("transfer learning", language="en"),
        )

    def test_multiple_cso_topics(self) -> None:
        """Multiple CSO topics all get processed correctly."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "cso_topics": [
                    {"topic": "deep learning", "confidence_score": "0.95"},
                    {"topic": "reinforcement learning", "confidence_score": "0.80"},
                    {"topic": "natural language processing", "confidence_score": "0.70"},
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # 3 topics × (1 label + 1 edge) = 6 quads
        # 3 topics × 2 annotations = 6 quoted triples
        assert result.quads_added == 6
        assert result.quoted_triples_added == 6
        assert result.predicate_invalid_count == 0


class TestMlEntities:
    """ML entity emission with v6 multi-inheritance."""

    def test_model_entity_multi_inheritance(self) -> None:
        """Model entity gets correct multi-inheritance + rdfs:label + skos:prefLabel."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # Model class assertions: 2 (skg:Model, skos:Concept)
        # + 1 rdfs:label + 1 skos:prefLabel = 4 quads
        assert result.quads_added == 4

        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="Model", normalized_name="BERT",
        )
        assert entity_iri is not None

        rdf_type = _named(f"{_RDF}type")
        rdfs_label = _named(f"{_RDFS}label")
        skos_pref_label = _named(f"{_SKOS}prefLabel")

        assert _has_triple(store, entity_iri, rdf_type, _named(f"{_SKG}Model"))
        assert _has_triple(store, entity_iri, rdf_type, _named(f"{_SKOS}Concept"))
        assert _has_triple(
            store, entity_iri, rdfs_label, Literal("BERT", language="en"),
        )
        assert _has_triple(
            store, entity_iri, skos_pref_label, Literal("BERT", language="en"),
        )

    def test_dataset_entity_has_fabio_class(self) -> None:
        """Dataset entity gets fabio:Dataset in addition to skg:Dataset and skos:Concept."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_type": "Dataset",
                        "normalized_name": "ImageNet",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # 3 class assertions + 1 rdfs:label + 1 skos:prefLabel = 5
        assert result.quads_added == 5

        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="Dataset", normalized_name="ImageNet",
        )
        assert entity_iri is not None
        rdf_type = _named(f"{_RDF}type")

        assert _has_triple(store, entity_iri, rdf_type, _named(f"{_SKG}Dataset"))
        assert _has_triple(store, entity_iri, rdf_type, _named(f"{_SKOS}Concept"))
        assert _has_triple(store, entity_iri, rdf_type, _named(f"{_FABIO}Dataset"))

    def test_learning_paradigm_no_fabio(self) -> None:
        """LearningParadigm entity gets only skg and skos classes."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_type": "LearningParadigm",
                        "normalized_name": "supervised learning",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # 2 class assertions + 1 rdfs:label + 1 skos:prefLabel = 4
        assert result.quads_added == 4

        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="LearningParadigm",
            normalized_name="supervised learning",
        )
        assert entity_iri is not None
        rdf_type = _named(f"{_RDF}type")

        assert _has_triple(
            store, entity_iri, rdf_type, _named(f"{_SKG}LearningParadigm"),
        )
        assert _has_triple(store, entity_iri, rdf_type, _named(f"{_SKOS}Concept"))

    def test_all_entity_types_have_skos_pref_label(self) -> None:
        """All 8 entity types get skos:prefLabel in addition to rdfs:label."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        entities = [
            {"entity_type": "Task", "normalized_name": "Classification"},
            {"entity_type": "Dataset", "normalized_name": "MNIST"},
            {"entity_type": "Architecture", "normalized_name": "Transformer"},
            {"entity_type": "Model", "normalized_name": "GPT-3"},
            {
                "entity_type": "ModelDesignAndTrainingMethod",
                "normalized_name": "Backpropagation",
            },
            {
                "entity_type": "DataProcessingMethod",
                "normalized_name": "Normalization",
            },
            {
                "entity_type": "EvaluationMethod",
                "normalized_name": "Cross-validation",
            },
            {"entity_type": "LearningParadigm", "normalized_name": "Self-supervised"},
        ]

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {"entities": entities},
        }

        result = mapper.map(paper_proj, store, ctx)

        # Each entity: N class assertions + 1 rdfs:label + 1 skos:prefLabel
        # Task, Architecture, Model, LearningParadigm: 2+1+1 = 4 each = 16
        # Dataset: 3+1+1 = 5
        # 3 method types: 2+1+1 = 4 each = 12
        # Total: 16 + 5 + 12 = 33
        assert result.quads_added == 33

        rdfs_label = _named(f"{_RDFS}label")
        skos_pref_label = _named(f"{_SKOS}prefLabel")

        for ent in entities:
            eiri = ctx.iri_factory.ml_entity(
                entity_type=ent["entity_type"],
                normalized_name=ent["normalized_name"],
            )
            assert eiri is not None
            assert _has_triple(
                store, eiri, rdfs_label,
                Literal(ent["normalized_name"], language="en"),
            ), f"Missing rdfs:label for {ent['entity_type']}"
            assert _has_triple(
                store, eiri, skos_pref_label,
                Literal(ent["normalized_name"], language="en"),
            ), f"Missing skos:prefLabel for {ent['entity_type']}"


class TestModelDesignAndTrainingMethod:
    """ModelDesignAndTrainingMethod specific behavior."""

    def test_entity_with_method_subtype(self) -> None:
        """ModelDesignAndTrainingMethod entity with method_subtype emits skg:methodSubtype."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_type": "ModelDesignAndTrainingMethod",
                        "normalized_name": "SGD",
                        "method_subtype": "optimization_algorithm",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # 2 class assertions + 1 rdfs:label + 1 skos:prefLabel + 1 methodSubtype = 5
        assert result.quads_added == 5

        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="ModelDesignAndTrainingMethod",
            normalized_name="SGD",
        )
        assert entity_iri is not None

        skg_method_subtype = _named(f"{_SKG}methodSubtype")
        assert _has_triple(
            store,
            entity_iri,
            skg_method_subtype,
            Literal("optimization_algorithm"),
        )

    def test_entity_with_subtype_field(self) -> None:
        """ModelDesignAndTrainingMethod entity with 'subtype' field (alternative key)."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_type": "ModelDesignAndTrainingMethod",
                        "normalized_name": "Adam",
                        "subtype": "adaptive_optimizer",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        assert result.quads_added == 5  # 2 class + 1 label + 1 prefLabel + 1 subtype

        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="ModelDesignAndTrainingMethod",
            normalized_name="Adam",
        )
        assert entity_iri is not None
        skg_method_subtype = _named(f"{_SKG}methodSubtype")
        assert _has_triple(
            store,
            entity_iri,
            skg_method_subtype,
            Literal("adaptive_optimizer"),
        )

    def test_entity_without_method_subtype(self) -> None:
        """ModelDesignAndTrainingMethod entity without subtype does not emit methodSubtype."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_type": "ModelDesignAndTrainingMethod",
                        "normalized_name": "Backpropagation",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # 2 class assertions + 1 rdfs:label + 1 skos:prefLabel = 4 (NO methodSubtype)
        assert result.quads_added == 4

        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="ModelDesignAndTrainingMethod",
            normalized_name="Backpropagation",
        )
        assert entity_iri is not None
        skg_method_subtype = _named(f"{_SKG}methodSubtype")
        # No triple with methodSubtype
        assert not _has_triple(store, entity_iri, skg_method_subtype, None)


class TestPaperRelations:
    """Paper-level relations (proposes, uses, addresses, mentions)."""

    def test_paper_relation_mentions(self) -> None:
        """paper_relation == 'mentions' emits skg:mentions edge."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "paper_relation": "mentions",
                "entities": [
                    {
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # 4 quads for entity (2 class + 1 label + 1 prefLabel)
        # + 1 quad for relation edge (mentions)
        assert result.quads_added == 5
        assert result.predicate_invalid_count == 0

        paper_iri = ctx.iri_factory.paper(PAPER_ID)
        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="Model", normalized_name="BERT",
        )
        assert paper_iri is not None
        assert entity_iri is not None

        skg_mentions = _named(f"{_SKG}mentions")
        assert _has_triple(store, paper_iri, skg_mentions, entity_iri)

    def test_paper_relation_proposes(self) -> None:
        """paper_relation == 'proposes' emits skg:proposes edge."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "paper_relation": "proposes",
                "entities": [
                    {
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                ],
            },
        }

        mapper.map(paper_proj, store, ctx)

        paper_iri = ctx.iri_factory.paper(PAPER_ID)
        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="Model", normalized_name="BERT",
        )
        assert paper_iri is not None
        assert entity_iri is not None

        skg_proposes = _named(f"{_SKG}proposes")
        assert _has_triple(store, paper_iri, skg_proposes, entity_iri)

    def test_paper_relation_uses(self) -> None:
        """paper_relation == 'uses' emits skg:uses edge (non-Task entities only)."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "paper_relation": "uses",
                "entities": [
                    {
                        "entity_type": "Dataset",
                        "normalized_name": "ImageNet",
                    },
                ],
            },
        }

        mapper.map(paper_proj, store, ctx)

        paper_iri = ctx.iri_factory.paper(PAPER_ID)
        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="Dataset", normalized_name="ImageNet",
        )
        assert paper_iri is not None
        assert entity_iri is not None

        skg_uses = _named(f"{_SKG}uses")
        assert _has_triple(store, paper_iri, skg_uses, entity_iri)

    def test_paper_relation_addresses(self) -> None:
        """paper_relation == 'addresses' emits skg:addresses edge (Task entity only)."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "paper_relation": "addresses",
                "entities": [
                    {
                        "entity_type": "Task",
                        "normalized_name": "Image Classification",
                    },
                ],
            },
        }

        mapper.map(paper_proj, store, ctx)

        paper_iri = ctx.iri_factory.paper(PAPER_ID)
        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="Task", normalized_name="Image Classification",
        )
        assert paper_iri is not None
        assert entity_iri is not None

        skg_addresses = _named(f"{_SKG}addresses")
        assert _has_triple(store, paper_iri, skg_addresses, entity_iri)

    def test_relation_entities_from_relation_entities_field(self) -> None:
        """paper-level relations use ``relation_entities`` when available."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        # relation_entities is a separate field from entities
        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "paper_relation": "mentions",
                "entities": [
                    {
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                ],
                "relation_entities": [
                    {
                        "entity_type": "LearningParadigm",
                        "normalized_name": "Self-supervised",
                    },
                ],
            },
        }

        mapper.map(paper_proj, store, ctx)

        paper_iri = ctx.iri_factory.paper(PAPER_ID)
        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="LearningParadigm",
            normalized_name="Self-supervised",
        )
        assert paper_iri is not None
        assert entity_iri is not None

        skg_mentions = _named(f"{_SKG}mentions")
        # The relation should use relation_entities (LearningParadigm), not entities (Model)
        assert _has_triple(store, paper_iri, skg_mentions, entity_iri)

    def test_paper_relation_null_no_emission(self) -> None:
        """paper_relation == 'null' results in no paper-level relation edges."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "paper_relation": "null",
                "entities": [
                    {
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                ],
            },
        }

        mapper.map(paper_proj, store, ctx)

        # Only entity quads, no relation edge
        paper_iri = ctx.iri_factory.paper(PAPER_ID)
        skg_mentions = _named(f"{_SKG}mentions")
        skg_proposes = _named(f"{_SKG}proposes")
        assert not _has_triple(store, paper_iri, skg_mentions, None)
        assert not _has_triple(store, paper_iri, skg_proposes, None)

    def test_unknown_relation_type(self) -> None:
        """Unknown paper_relation value results in no relation edges (no error)."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "paper_relation": "unknown_relation",
                "entities": [
                    {
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # Only entity quads (4), no relation edge, no predicate invalid count
        assert result.quads_added == 4
        assert result.predicate_invalid_count == 0


class TestPairwiseRelationships:
    """Pairwise entity relationships with domain/range validation."""

    def test_valid_pairwise_relation(self) -> None:
        """Valid pairwise relation emits triple after validation."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_id": "e1",
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                    {
                        "entity_id": "e2",
                        "entity_type": "Task",
                        "normalized_name": "Sentiment Analysis",
                    },
                ],
                "relationships": [
                    {
                        "predicate": "solves",
                        "subject_id": "e1",
                        "object_id": "e2",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # e1: 4 quads (2 class + 1 label + 1 prefLabel)
        # e2: 4 quads (2 class + 1 label + 1 prefLabel)
        # rel: 1 quad (solves)
        # Total: 9
        assert result.quads_added == 9
        assert result.predicate_invalid_count == 0

        subj_iri = ctx.iri_factory.ml_entity(
            entity_type="Model", normalized_name="BERT",
        )
        obj_iri = ctx.iri_factory.ml_entity(
            entity_type="Task", normalized_name="Sentiment Analysis",
        )
        assert subj_iri is not None
        assert obj_iri is not None

        skg_solves = _named(f"{_SKG}solves")
        assert _has_triple(store, subj_iri, skg_solves, obj_iri)

    def test_method_variant_of_accepts_method_subtypes(self) -> None:
        """skg:methodVariantOf between two ModelDesignAndTrainingMethod entities is valid."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_id": "m1",
                        "entity_type": "ModelDesignAndTrainingMethod",
                        "normalized_name": "SGD",
                    },
                    {
                        "entity_id": "m2",
                        "entity_type": "ModelDesignAndTrainingMethod",
                        "normalized_name": "Adam",
                    },
                ],
                "relationships": [
                    {
                        "predicate": "method_variant_of",
                        "subject_id": "m1",
                        "object_id": "m2",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        assert result.predicate_invalid_count == 0

        subj_iri = ctx.iri_factory.ml_entity(
            entity_type="ModelDesignAndTrainingMethod",
            normalized_name="SGD",
        )
        obj_iri = ctx.iri_factory.ml_entity(
            entity_type="ModelDesignAndTrainingMethod",
            normalized_name="Adam",
        )
        assert subj_iri is not None
        assert obj_iri is not None

        skg_method_variant_of = _named(f"{_SKG}methodVariantOf")
        assert _has_triple(store, subj_iri, skg_method_variant_of, obj_iri)

    def test_domain_mismatch_increments_count(self) -> None:
        """Domain mismatch increments predicate_invalid_count and logs warning."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context(emit_warnings=True)

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_id": "e1",
                        "entity_type": "Dataset",
                        "normalized_name": "ImageNet",
                    },
                    {
                        "entity_id": "e2",
                        "entity_type": "Task",
                        "normalized_name": "Classification",
                    },
                ],
                "relationships": [
                    {
                        "predicate": "solves",
                        "subject_id": "e1",
                        "object_id": "e2",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # solves expects Model -> Task, but we have Dataset -> Task
        assert result.predicate_invalid_count == 1

        # Warning should be logged
        ctx.logger.warning.assert_called_once()
        warning_args = ctx.logger.warning.call_args[0]
        warning_msg = warning_args[0]
        assert "Domain/range mismatch" in warning_msg
        # The predicate curie is passed as an arg to the format string
        assert "skg:solves" in warning_args
        assert "Dataset" in warning_args

    def test_domain_mismatch_suppresses_warning(self) -> None:
        """Domain mismatch does not log warning when emit_warnings is False."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context(emit_warnings=False)

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_id": "e1",
                        "entity_type": "Dataset",
                        "normalized_name": "ImageNet",
                    },
                    {
                        "entity_id": "e2",
                        "entity_type": "Task",
                        "normalized_name": "Classification",
                    },
                ],
                "relationships": [
                    {
                        "predicate": "solves",
                        "subject_id": "e1",
                        "object_id": "e2",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        assert result.predicate_invalid_count == 1
        ctx.logger.warning.assert_not_called()

    def test_paper_relation_domain_mismatch(self) -> None:
        """Paper-level relation with invalid range increments predicate_invalid_count."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context(emit_warnings=True)

        # skg:addresses requires Task as range, but we pass Dataset
        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "paper_relation": "addresses",
                "entities": [
                    {
                        "entity_type": "Dataset",
                        "normalized_name": "ImageNet",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        assert result.predicate_invalid_count == 1
        ctx.logger.warning.assert_called_once()

    def test_unknown_predicate_keyword(self) -> None:
        """Unknown predicate keyword logs warning and continues."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context(emit_warnings=True)

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_id": "e1",
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                    {
                        "entity_id": "e2",
                        "entity_type": "Task",
                        "normalized_name": "Classification",
                    },
                ],
                "relationships": [
                    {
                        "predicate": "unknown_predicate",
                        "subject_id": "e1",
                        "object_id": "e2",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # No predicate_invalid_count because the predicate is unknown
        # (not a domain/range issue, it's a resolution issue)
        assert result.predicate_invalid_count == 0
        ctx.logger.warning.assert_called_once()
        warning_args = ctx.logger.warning.call_args[0]
        assert "Unknown predicate keyword" in warning_args[0]


class TestEdgeCases:
    """Edge cases: missing data, empty fields, etc."""

    def test_empty_relationships_noop(self) -> None:
        """Empty ``relationships[]`` results in no pairwise triples."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_id": "e1",
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                ],
                "relationships": [],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # Only entity quads (4), no relationship quads
        assert result.quads_added == 4
        assert result.predicate_invalid_count == 0

    def test_missing_semantics_block_noop(self) -> None:
        """Missing ``semantics`` block results in no triples (no-op)."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {"paper_id": PAPER_ID}

        result = mapper.map(paper_proj, store, ctx)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0
        assert result.predicate_invalid_count == 0

    def test_empty_semantics_block_noop(self) -> None:
        """Empty ``semantics`` dict results in no triples (no-op)."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {},
        }

        result = mapper.map(paper_proj, store, ctx)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0
        assert result.predicate_invalid_count == 0

    def test_empty_paper_id_noop(self) -> None:
        """Empty ``paper_id`` results in no triples."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": "",
            "semantics": {
                "cso_topics": [{"topic": "deep learning"}],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0
        assert result.predicate_invalid_count == 0

    def test_entity_with_different_field_names(self) -> None:
        """Entity with 'type' and 'name' fields (alternative keys) works correctly."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "id": "e1",
                        "type": "Model",
                        "name": "BERT",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        assert result.quads_added == 4  # 2 class + 1 label + 1 prefLabel

        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="Model", normalized_name="BERT",
        )
        assert entity_iri is not None
        rdf_type = _named(f"{_RDF}type")
        assert _has_triple(store, entity_iri, rdf_type, _named(f"{_SKG}Model"))

    def test_entity_with_label_field(self) -> None:
        """Entity using 'label' instead of 'name' or 'normalized_name'."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_type": "Task",
                        "label": "Text Classification",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        assert result.quads_added == 4

        entity_iri = ctx.iri_factory.ml_entity(
            entity_type="Task", normalized_name="Text Classification",
        )
        assert entity_iri is not None
        rdfs_label = _named(f"{_RDFS}label")
        assert _has_triple(
            store,
            entity_iri,
            rdfs_label,
            Literal("Text Classification", language="en"),
        )

    def test_non_dict_entities_skipped(self) -> None:
        """Non-dict items in entities list are skipped without error."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    None,
                    "string_entity",
                    42,
                    {
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # Only the valid entity produces triples
        assert result.quads_added == 4

    def test_non_dict_relationships_skipped(self) -> None:
        """Non-dict items in relationships list are skipped without error."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_id": "e1",
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                    {
                        "entity_id": "e2",
                        "entity_type": "Task",
                        "normalized_name": "Classification",
                    },
                ],
                "relationships": [
                    None,
                    "string",
                    {
                        "predicate": "solves",
                        "subject_id": "e1",
                        "object_id": "e2",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # 2 entities × 4 = 8 + 1 relation = 9
        assert result.quads_added == 9

    def test_non_dict_cso_topics_skipped(self) -> None:
        """Non-dict items in cso_topics list are skipped without error."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "cso_topics": [
                    None,
                    "string",
                    {"topic": "deep learning", "confidence_score": "0.95"},
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # Only the valid topic produces triples: 2 quads + 2 quoted
        assert result.quads_added == 2
        assert result.quoted_triples_added == 2


class TestIdempotency:
    """Mapper is idempotent when called multiple times with same input."""

    def test_idempotent_call(self) -> None:
        """Calling mapper twice with same input produces same result counts."""
        mapper = SemanticsMapper()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "entities": [
                    {
                        "entity_id": "e1",
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                    {
                        "entity_id": "e2",
                        "entity_type": "Task",
                        "normalized_name": "Classification",
                    },
                ],
                "relationships": [
                    {
                        "predicate": "solves",
                        "subject_id": "e1",
                        "object_id": "e2",
                    },
                ],
            },
        }

        store1 = Store()
        r1 = mapper.map(paper_proj, store1, ctx)

        store2 = Store()
        r2 = mapper.map(paper_proj, store2, ctx)

        assert r1.quads_added == r2.quads_added == 9
        assert r1.predicate_invalid_count == r2.predicate_invalid_count == 0

        # Running again on the same store should produce the same quads
        # (pyoxigraph deduplicates)
        r3 = mapper.map(paper_proj, store1, ctx)
        assert r3.quads_added > 0  # Pyoxigraph still returns the quads but dedups
        # The store should have the same number of unique quads
        assert count_quads(store1) == count_quads(store2)


class TestIntegrationScenarios:
    """Combined scenarios testing multiple features together."""

    def test_full_semantics_pipeline(self) -> None:
        """Full semantics pipeline: CSO topics + entities + paper relation + relationships."""
        mapper = SemanticsMapper()
        store = Store()
        ctx = _make_context()

        paper_proj = {
            "paper_id": PAPER_ID,
            "semantics": {
                "cso_topics": [
                    {"topic": "deep learning", "confidence_score": "0.95"},
                ],
                "paper_relation": "mentions",
                "entities": [
                    {
                        "entity_id": "e1",
                        "entity_type": "Model",
                        "normalized_name": "BERT",
                    },
                    {
                        "entity_id": "e2",
                        "entity_type": "Task",
                        "normalized_name": "Sentiment Analysis",
                    },
                    {
                        "entity_id": "e3",
                        "entity_type": "Dataset",
                        "normalized_name": "SST-2",
                    },
                ],
                "relationships": [
                    {
                        "predicate": "solves",
                        "subject_id": "e1",
                        "object_id": "e2",
                    },
                    {
                        "predicate": "is_trained_on",
                        "subject_id": "e1",
                        "object_id": "e3",
                    },
                ],
            },
        }

        result = mapper.map(paper_proj, store, ctx)

        # CSO: 2 quads (label + hasSourceTopic) + 2 quoted
        # Entities: 3 × (2/3 class + 1 label + 1 prefLabel)
        #   Model: 2+1+1 = 4
        #   Task: 2+1+1 = 4
        #   Dataset: 3+1+1 = 5
        #   Total entities: 13
        # Paper relation 'mentions': iterates ALL entities (Model + Task + Dataset = 3 quads)
        #   because relation_entities is not set -> falls back to entities[]
        # Pairwise: 2 quads (solves + is_trained_on)
        # Total quads: 2 + 13 + 3 + 2 = 20
        assert result.quads_added == 20
        assert result.quoted_triples_added == 2
        assert result.predicate_invalid_count == 0

        # Verify store has at least as many quads as counted
        # (add_annotations adds 1 reification quad per CSO topic in addition
        #  to the annotation quads counted in quoted_triples_added)
        assert count_quads(store) >= result.quads_added + result.quoted_triples_added
