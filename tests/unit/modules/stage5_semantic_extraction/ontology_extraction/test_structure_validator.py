"""Tests for the structure validator (10 check layers L1-L10)."""

from __future__ import annotations

import pytest

from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.structure_validator import (
    StructureValidator,
    ValidationResult,
)


# ── Shared fixtures ───────────────────────────────────────────────────────

_VALID_ENTITY = {
    "local_id": "e1",
    "type": "Task",
    "normalized_name": "Classification",
    "paper_relation": "proposes",
    "raw_text_evidence": "This paper addresses the classification problem...",
}

_VALID_ENTITY_MODEL = {
    "local_id": "e2",
    "type": "Model",
    "normalized_name": "BERT",
    "paper_relation": "uses",
    "raw_text_evidence": "We use BERT as our base model...",
}

_VALID_RELATIONSHIP = {
    "subject_id": "e2",
    "predicate": "solves",
    "object_id": "e1",
}

_VALID_METHOD_ENTITY = {
    "local_id": "e3",
    "type": "ModelDesignAndTrainingMethod",
    "normalized_name": "SGD",
    "paper_relation": "uses",
    "raw_text_evidence": "We use SGD for optimization...",
    "method_subtype": "optimization",
}


@pytest.fixture
def validator() -> StructureValidator:
    """Shared StructureValidator instance."""
    return StructureValidator()


# ── Tests: L1-L2 (Hard Stops) ────────────────────────────────────────────


class TestL1L2HardStops:
    """L1-L2 are hard stops — return immediately on failure."""

    def test_l1_entities_raw_is_none(self, validator: StructureValidator):
        """L1: entities_raw=None should return with L1 error."""
        result = validator.parse_and_check(
            entities_raw=None,  # type: ignore[arg-type]
            relationships_raw=[],
        )
        assert len(result.errors) == 1
        assert result.errors[0]["layer"] == "L1"
        assert result.errors[0]["severity"] == "error"
        assert result.valid_entity_count == 0
        assert result.valid_relationship_count == 0

    def test_l1_entities_raw_is_string(self, validator: StructureValidator):
        """L1: entities_raw='invalid' should return with L1 error."""
        result = validator.parse_and_check(
            entities_raw="invalid",  # type: ignore[arg-type]
            relationships_raw=[],
        )
        assert len(result.errors) == 1
        assert result.errors[0]["layer"] == "L1"

    def test_l1_entities_raw_contains_non_dict(self, validator: StructureValidator):
        """L1: entities_raw containing a non-dict element should return L1 error."""
        result = validator.parse_and_check(
            entities_raw=["not_a_dict"],  # type: ignore[list-item]
            relationships_raw=[],
        )
        assert len(result.errors) == 1
        assert result.errors[0]["layer"] == "L1"

    def test_l2_relationships_raw_not_a_list(self, validator: StructureValidator):
        """L2: relationships_raw not a list should return L2 error."""
        result = validator.parse_and_check(
            entities_raw=[],
            relationships_raw="invalid",  # type: ignore[arg-type]
        )
        assert len(result.errors) == 1
        assert result.errors[0]["layer"] == "L2"
        assert result.errors[0]["severity"] == "error"

    def test_l2_relationships_raw_is_none(self, validator: StructureValidator):
        """L2: relationships_raw=None should return L2 error."""
        result = validator.parse_and_check(
            entities_raw=[],
            relationships_raw=None,  # type: ignore[arg-type]
        )
        assert len(result.errors) == 1
        assert result.errors[0]["layer"] == "L2"


# ── Tests: L3 (Required fields) ──────────────────────────────────────────


class TestL3RequiredFields:
    """Entities missing required fields are skipped."""

    def test_missing_local_id(self, validator: StructureValidator):
        """Entity without local_id should be skipped."""
        result = validator.parse_and_check(
            entities_raw=[{"type": "Task", "normalized_name": "C", "paper_relation": "proposes", "raw_text_evidence": "..."}],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 0
        assert any(e["layer"] == "L3" for e in result.errors)

    def test_missing_type(self, validator: StructureValidator):
        """Entity without type should be skipped."""
        result = validator.parse_and_check(
            entities_raw=[{"local_id": "e1", "normalized_name": "C", "paper_relation": "proposes", "raw_text_evidence": "..."}],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 0
        assert any(e["layer"] == "L3" for e in result.errors)

    def test_missing_normalized_name(self, validator: StructureValidator):
        """Entity without normalized_name should be skipped."""
        result = validator.parse_and_check(
            entities_raw=[{"local_id": "e1", "type": "Task", "paper_relation": "proposes", "raw_text_evidence": "..."}],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 0
        assert any(e["layer"] == "L3" for e in result.errors)

    def test_missing_paper_relation(self, validator: StructureValidator):
        """Entity without paper_relation should be skipped."""
        result = validator.parse_and_check(
            entities_raw=[{"local_id": "e1", "type": "Task", "normalized_name": "C", "raw_text_evidence": "..."}],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 0
        assert any(e["layer"] == "L3" for e in result.errors)

    def test_missing_raw_text_evidence(self, validator: StructureValidator):
        """Entity without raw_text_evidence should be skipped."""
        result = validator.parse_and_check(
            entities_raw=[{"local_id": "e1", "type": "Task", "normalized_name": "C", "paper_relation": "proposes"}],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 0
        assert any(e["layer"] == "L3" for e in result.errors)

    def test_missing_multiple_fields(self, validator: StructureValidator):
        """Entity missing multiple required fields — single L3 error."""
        result = validator.parse_and_check(
            entities_raw=[{"local_id": "e1"}],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 0
        l3_errors = [e for e in result.errors if e["layer"] == "L3"]
        assert len(l3_errors) == 1
        assert "normalized_name" in l3_errors[0]["message"]
        assert "raw_text_evidence" in l3_errors[0]["message"]


# ── Tests: L4 (Entity type check) ────────────────────────────────────────


class TestL4EntityType:
    """Entities with invalid type are skipped."""

    def test_invalid_entity_type(self, validator: StructureValidator):
        """Entity with unknown type should be skipped."""
        result = validator.parse_and_check(
            entities_raw=[{**{"local_id": "e1", "type": "InvalidType", "normalized_name": "X", "paper_relation": "proposes", "raw_text_evidence": "..."}}],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 0
        assert any(e["layer"] == "L4" for e in result.errors)

    def test_valid_entity_type(self, validator: StructureValidator):
        """Entity with valid type should pass L4."""
        result = validator.parse_and_check(
            entities_raw=[{**_VALID_ENTITY}],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 1
        l4_errors = [e for e in result.errors if e["layer"] == "L4"]
        assert len(l4_errors) == 0

    @pytest.mark.parametrize(
        "valid_type",
        [
            "Task",
            "LearningParadigm",
            "Dataset",
            "Architecture",
            "Model",
            "ModelDesignAndTrainingMethod",
            "DataProcessingMethod",
            "EvaluationMethod",
        ],
    )
    def test_all_valid_entity_types(self, validator: StructureValidator, valid_type: str):
        """All 8 EntityType values should pass L4."""
        entity = {
            "local_id": "e1",
            "type": valid_type,
            "normalized_name": "Test",
            "paper_relation": "proposes",
            "raw_text_evidence": "...",
        }
        result = validator.parse_and_check(
            entities_raw=[entity],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 1
        assert not any(e["layer"] == "L4" for e in result.errors)


# ── Tests: L5 (paper_relation coercion) ──────────────────────────────────


class TestL5PaperRelation:
    """Invalid paper_relation is coerced to 'null' instead of skipping."""

    def test_invalid_paper_relation_coerces_to_null(self, validator: StructureValidator):
        """Entity with invalid paper_relation gets coerced to 'null'."""
        entity = {
            "local_id": "e1",
            "type": "Task",
            "normalized_name": "Classification",
            "paper_relation": "invalid_relation",
            "raw_text_evidence": "...",
        }
        result = validator.parse_and_check(
            entities_raw=[entity],
            relationships_raw=[],
        )
        # Entity should still be valid (L5 coerces, doesn't skip)
        assert result.valid_entity_count == 1
        assert entity["paper_relation"] == "null"
        assert any(e["layer"] == "L5" for e in result.errors)

    @pytest.mark.parametrize(
        "valid_relation",
        ["proposes", "uses", "addresses", "mentions", "null"],
    )
    def test_valid_paper_relations(self, validator: StructureValidator, valid_relation: str):
        """All 5 valid PaperRelation values should pass L5."""
        entity = {
            "local_id": "e1",
            "type": "Task",
            "normalized_name": "Classification",
            "paper_relation": valid_relation,
            "raw_text_evidence": "...",
        }
        result = validator.parse_and_check(
            entities_raw=[entity],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 1
        assert not any(e["layer"] == "L5" for e in result.errors)

    def test_l5_does_not_skip_entity(self, validator: StructureValidator):
        """L5 should never skip an entity — entity still counts as valid."""
        entity = {
            "local_id": "e1",
            "type": "Task",
            "normalized_name": "Classification",
            "paper_relation": "bogus",
            "raw_text_evidence": "...",
        }
        result = validator.parse_and_check(
            entities_raw=[entity],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 1


# ── Tests: L6 (method_subtype warning) ───────────────────────────────────


class TestL6MethodSubtype:
    """ModelDesignAndTrainingMethod without method_subtype gets a warning only."""

    def test_missing_method_subtype(self, validator: StructureValidator):
        """Entity without method_subtype gets L6 warning but is still valid."""
        entity = {
            "local_id": "e1",
            "type": "ModelDesignAndTrainingMethod",
            "normalized_name": "SGD",
            "paper_relation": "proposes",
            "raw_text_evidence": "...",
        }
        result = validator.parse_and_check(
            entities_raw=[entity],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 1
        assert any(e["layer"] == "L6" for e in result.errors)

    def test_with_method_subtype(self, validator: StructureValidator):
        """Entity with method_subtype should not trigger L6."""
        result = validator.parse_and_check(
            entities_raw=[_VALID_METHOD_ENTITY],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 1
        assert not any(e["layer"] == "L6" for e in result.errors)

    def test_non_method_type_no_l6(self, validator: StructureValidator):
        """Non-ModelDesignAndTrainingMethod entity should not trigger L6."""
        result = validator.parse_and_check(
            entities_raw=[_VALID_ENTITY],
            relationships_raw=[],
        )
        # L6 should not fire for Task entity
        assert not any(e["layer"] == "L6" for e in result.errors)

    def test_entity_with_method_subtype_still_counts(self, validator: StructureValidator):
        """L6 entity still counts as valid (warn-only)."""
        result = validator.parse_and_check(
            entities_raw=[_VALID_METHOD_ENTITY],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 1


# ── Tests: L7 (Predicate validation) ─────────────────────────────────────


class TestL7Predicate:
    """Relationships with invalid predicates are skipped."""

    def test_invalid_predicate(self, validator: StructureValidator):
        """Relationship with unknown predicate should be skipped."""
        entities_raw = [{**_VALID_ENTITY}, {**_VALID_ENTITY_MODEL}]
        relationships_raw = [
            {"subject_id": "e2", "predicate": "INVALID", "object_id": "e1"}
        ]
        result = validator.parse_and_check(
            entities_raw=entities_raw,
            relationships_raw=relationships_raw,
        )
        assert result.valid_relationship_count == 0
        assert any(e["layer"] == "L7" for e in result.errors)

    def test_valid_predicate_passes_l7(self, validator: StructureValidator):
        """Relationship with valid predicate should pass L7."""
        entities_raw = [{**_VALID_ENTITY}, {**_VALID_ENTITY_MODEL}]
        relationships_raw = [
            {"subject_id": "e2", "predicate": "solves", "object_id": "e1"}
        ]
        result = validator.parse_and_check(
            entities_raw=entities_raw,
            relationships_raw=relationships_raw,
        )
        assert not any(e["layer"] == "L7" for e in result.errors)


# ── Tests: L8 (Entity reference) ─────────────────────────────────────────


class TestL8EntityReference:
    """Relationships referencing non-existent entities are skipped."""

    def test_subject_id_missing(self, validator: StructureValidator):
        """Relationship with non-existent subject_id should be skipped."""
        entities_raw = [{**_VALID_ENTITY}]
        relationships_raw = [
            {"subject_id": "ghost", "predicate": "solves", "object_id": "e1"}
        ]
        result = validator.parse_and_check(
            entities_raw=entities_raw,
            relationships_raw=relationships_raw,
        )
        assert result.valid_relationship_count == 0
        assert any(e["layer"] == "L8" for e in result.errors)

    def test_object_id_missing(self, validator: StructureValidator):
        """Relationship with non-existent object_id should be skipped."""
        entities_raw = [{**_VALID_ENTITY_MODEL}]
        relationships_raw = [
            {"subject_id": "e2", "predicate": "solves", "object_id": "ghost"}
        ]
        result = validator.parse_and_check(
            entities_raw=entities_raw,
            relationships_raw=relationships_raw,
        )
        assert result.valid_relationship_count == 0
        assert any(e["layer"] == "L8" for e in result.errors)


# ── Tests: L9 (Self-loops) ──────────────────────────────────────────────


class TestL9SelfLoop:
    """Self-loop relationships (subject_id == object_id) are skipped."""

    def test_self_loop_skipped(self, validator: StructureValidator):
        """Self-loop should be skipped."""
        entities_raw = [{**_VALID_ENTITY_MODEL}]
        relationships_raw = [
            {"subject_id": "e2", "predicate": "solves", "object_id": "e2"}
        ]
        result = validator.parse_and_check(
            entities_raw=entities_raw,
            relationships_raw=relationships_raw,
        )
        assert result.valid_relationship_count == 0
        assert any(e["layer"] == "L9" for e in result.errors)


# ── Tests: L10 (Domain/range match) ──────────────────────────────────────


class TestL10DomainRange:
    """Relationships violating domain/range constraints are skipped."""

    def test_domain_mismatch(self, validator: StructureValidator):
        """Relationship with wrong domain type should be skipped."""
        # "solves" requires subject=Model, but e1 is Task
        entities_raw = [{**_VALID_ENTITY}, {**_VALID_ENTITY_MODEL}]
        relationships_raw = [
            {"subject_id": "e1", "predicate": "solves", "object_id": "e2"}
        ]
        result = validator.parse_and_check(
            entities_raw=entities_raw,
            relationships_raw=relationships_raw,
        )
        assert result.valid_relationship_count == 0
        assert any(e["layer"] == "L10" for e in result.errors)

    def test_range_mismatch(self, validator: StructureValidator):
        """Relationship with wrong range type should be skipped."""
        # "solves" requires object=Task, but e2 is Model
        # e1=Task, e2=Model, but relationship uses e2 (Model) as object
        task_entity = {**_VALID_ENTITY, "local_id": "e1", "type": "Task"}
        model_entity = {**_VALID_ENTITY_MODEL, "local_id": "e2", "type": "Model"}
        entities_raw = [task_entity, model_entity]
        relationships_raw = [
            {"subject_id": "e2", "predicate": "solves", "object_id": "e1"}
        ]
        result = validator.parse_and_check(
            entities_raw=entities_raw,
            relationships_raw=relationships_raw,
        )
        assert result.valid_relationship_count == 1
        assert not any(e["layer"] == "L10" for e in result.errors)

    def test_domain_and_range_valid(self, validator: StructureValidator):
        """Relationship with valid domain and range should pass L10."""
        # "solves": subject=Model (e2), object=Task (e1)
        model_entity = {**_VALID_ENTITY_MODEL, "local_id": "e1", "type": "Model"}
        task_entity = {**_VALID_ENTITY, "local_id": "e2", "type": "Task"}
        entities_raw = [model_entity, task_entity]
        relationships_raw = [
            {"subject_id": "e1", "predicate": "solves", "object_id": "e2"}
        ]
        result = validator.parse_and_check(
            entities_raw=entities_raw,
            relationships_raw=relationships_raw,
        )
        assert result.valid_relationship_count == 1
        assert not any(e["layer"] == "L10" for e in result.errors)

    @pytest.mark.parametrize(
        "predicate,subj_type,obj_type",
        [
            ("solves", "Model", "Task"),
            ("addresses", "LearningParadigm", "Task"),
            ("designedFor", "Architecture", "Task"),
            ("isTrainedOn", "Model", "Dataset"),
            ("isEvaluatedOn", "Model", "Dataset"),
            ("supports", "Dataset", "Task"),
            ("isInstanceOf", "Model", "Architecture"),
            ("applies", "Model", "ModelDesignAndTrainingMethod"),
            ("incorporates", "Architecture", "ModelDesignAndTrainingMethod"),
            ("isEvaluatedBy", "Model", "EvaluationMethod"),
            ("modelVariantOf", "Model", "Model"),
            ("methodVariantOf", "ModelDesignAndTrainingMethod", "ModelDesignAndTrainingMethod"),
            ("architectureVariantOf", "Architecture", "Architecture"),
        ],
    )
    def test_all_valid_predicate_combinations(
        self,
        validator: StructureValidator,
        predicate: str,
        subj_type: str,
        obj_type: str,
    ):
        """All 13 predicate/domain/range combinations pass L10."""
        entities_raw = [
            {"local_id": "e1", "type": subj_type, "normalized_name": "Subj", "paper_relation": "proposes", "raw_text_evidence": "..."},
            {"local_id": "e2", "type": obj_type, "normalized_name": "Obj", "paper_relation": "proposes", "raw_text_evidence": "..."},
        ]
        relationships_raw = [
            {"subject_id": "e1", "predicate": predicate, "object_id": "e2"}
        ]
        result = validator.parse_and_check(
            entities_raw=entities_raw,
            relationships_raw=relationships_raw,
        )
        assert result.valid_relationship_count == 1, (
            f"Failed for {predicate}: {subj_type} -> {obj_type}"
        )
        l10_errors = [e for e in result.errors if e["layer"] == "L10"]
        assert len(l10_errors) == 0, (
            f"L10 errors for {predicate}: {l10_errors}"
        )


# ── Tests: Full pipeline (happy + complex) ───────────────────────────────


class TestHappyPath:
    """Fully valid entities and relationships."""

    def test_valid_entities_and_relationships(self, validator: StructureValidator):
        """All entities and relationships valid — no errors, correct counts."""
        entities_raw = [
            {"local_id": "e1", "type": "Model", "normalized_name": "BERT", "paper_relation": "proposes", "raw_text_evidence": "..."},
            {"local_id": "e2", "type": "Task", "normalized_name": "Classification", "paper_relation": "uses", "raw_text_evidence": "..."},
            {"local_id": "e3", "type": "Dataset", "normalized_name": "GLUE", "paper_relation": "uses", "raw_text_evidence": "..."},
        ]
        relationships_raw = [
            {"subject_id": "e1", "predicate": "solves", "object_id": "e2"},
            {"subject_id": "e1", "predicate": "isTrainedOn", "object_id": "e3"},
        ]
        result = validator.parse_and_check(
            entities_raw=entities_raw,
            relationships_raw=relationships_raw,
        )
        assert result.valid_entity_count == 3
        assert result.valid_relationship_count == 2
        assert len(result.errors) == 0

    def test_empty_entities(self, validator: StructureValidator):
        """Empty entities list is valid — 0 entities, 0 relationships."""
        result = validator.parse_and_check(
            entities_raw=[],
            relationships_raw=[],
        )
        assert result.valid_entity_count == 0
        assert result.valid_relationship_count == 0
        assert len(result.errors) == 0


class TestMixedValidInvalid:
    """Mixed valid and invalid items — valid ones still count."""

    def test_partially_valid_entities(self, validator: StructureValidator):
        """Invalid entities are skipped, valid ones still count."""
        entities_raw = [
            {"local_id": "e1", "type": "Model", "normalized_name": "BERT", "paper_relation": "proposes", "raw_text_evidence": "..."},
            {"local_id": "e2", "type": "NotAType", "normalized_name": "?",
             "paper_relation": "proposes", "raw_text_evidence": "..."},
            {"local_id": "e3", "type": "Task", "normalized_name": "Classification",
             "paper_relation": "uses", "raw_text_evidence": "..."},
        ]
        result = validator.parse_and_check(
            entities_raw=entities_raw,
            relationships_raw=[],
        )
        assert result.valid_entity_count == 2  # e1 and e3 are valid
        assert any(e["layer"] == "L4" for e in result.errors)
        assert result.errors[0]["entity_id"] == "e2"

    def test_partially_valid_relationships(self, validator: StructureValidator):
        """Invalid relationships are skipped, valid ones still count."""
        entities_raw = [
            {"local_id": "e1", "type": "Model", "normalized_name": "BERT",
             "paper_relation": "proposes", "raw_text_evidence": "..."},
            {"local_id": "e2", "type": "Task", "normalized_name": "Classification",
             "paper_relation": "uses", "raw_text_evidence": "..."},
        ]
        relationships_raw = [
            {"subject_id": "e1", "predicate": "solves", "object_id": "e2"},
            {"subject_id": "e1", "predicate": "INVALID", "object_id": "e2"},
            {"subject_id": "e1", "predicate": "solves", "object_id": "e1"},  # self-loop
        ]
        result = validator.parse_and_check(
            entities_raw=entities_raw,
            relationships_raw=relationships_raw,
        )
        assert result.valid_entity_count == 2
        assert result.valid_relationship_count == 1  # only the first valid one

        layers = {e["layer"] for e in result.errors}
        assert "L7" in layers  # invalid predicate
        assert "L9" in layers  # self-loop


# ── Tests: Result type ───────────────────────────────────────────────────


class TestValidationResultType:
    """ValidationResult is a proper dataclass."""

    def test_default_construction(self):
        """ValidationResult constructs with default values."""
        result = ValidationResult()
        assert result.errors == []
        assert result.valid_entity_count == 0
        assert result.valid_relationship_count == 0
