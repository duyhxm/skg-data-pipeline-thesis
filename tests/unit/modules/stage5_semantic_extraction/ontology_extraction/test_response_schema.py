"""Tests for ontology extraction response schema models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from skg_pipeline.contracts.models.enums import ConfidenceLevel
from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.response_schema import (
    AuditError,
    AuditScores,
    CorrectedKG,
    OntologyAuditResponse,
    OntologyExtractionAudit,
    OntologyExtractionRawRef,
    OntologyExtractionResponse,
)


class TestOntologyExtractionAudit:
    """Tests for OntologyExtractionAudit model."""

    def test_happy_path(self):
        """Constructs successfully with valid confidence level."""
        audit = OntologyExtractionAudit(
            overall_confidence=ConfidenceLevel.HIGH,
            connectivity_note="All entities well-connected.",
        )
        assert audit.overall_confidence == ConfidenceLevel.HIGH
        assert audit.connectivity_note == "All entities well-connected."

    def test_rejects_extra_field(self):
        """extra='forbid' — rejects unknown fields."""
        with pytest.raises(ValidationError):
            OntologyExtractionAudit(
                overall_confidence=ConfidenceLevel.LOW,
                connectivity_note="ok",
                extra_field="bad",
            )


class TestOntologyExtractionResponse:
    """Tests for OntologyExtractionResponse model."""

    def test_happy_path(self):
        """Constructs successfully with audit, entities, and relationships."""
        resp = OntologyExtractionResponse(
            reasoning_trace="Identifying entities...",
            audit=OntologyExtractionAudit(
                overall_confidence=ConfidenceLevel.HIGH, connectivity_note="good",
            ),
            entities=[{"local_id": "e1", "type": "Task", "normalized_name": "Classification"}],
            relationships=[{"subject_id": "e1", "predicate": "solves", "object_id": "e2"}],
        )
        assert resp.reasoning_trace == "Identifying entities..."
        assert resp.audit.overall_confidence == ConfidenceLevel.HIGH
        assert len(resp.entities) == 1
        assert len(resp.relationships) == 1

    def test_empty_lists(self):
        """Entities and relationships can be empty."""
        resp = OntologyExtractionResponse(
            reasoning_trace="No entities found.",
            audit=OntologyExtractionAudit(
                overall_confidence=ConfidenceLevel.LOW, connectivity_note="empty",
            ),
            entities=[],
            relationships=[],
        )
        assert resp.entities == []
        assert resp.relationships == []

    def test_rejects_extra_field(self):
        """extra='forbid' — rejects unknown fields."""
        with pytest.raises(ValidationError):
            OntologyExtractionResponse(
                reasoning_trace="test",
                audit=OntologyExtractionAudit(
                    overall_confidence=ConfidenceLevel.HIGH, connectivity_note="ok",
                ),
                entities=[],
                relationships=[],
                unknown_field="bad",
            )


class TestAuditScores:
    """Tests for AuditScores model."""

    def test_happy_path(self):
        """Constructs with valid scores within range."""
        scores = AuditScores(schema_compliance=8, grounding_fidelity=7, semantic_accuracy=9)
        assert scores.schema_compliance == 8
        assert scores.grounding_fidelity == 7
        assert scores.semantic_accuracy == 9

    def test_rejects_schema_compliance_out_of_range(self):
        """schema_compliance must be 0–10."""
        with pytest.raises(ValidationError):
            AuditScores(schema_compliance=11, grounding_fidelity=5, semantic_accuracy=5)

    def test_rejects_grounding_fidelity_out_of_range(self):
        """grounding_fidelity must be 0–10."""
        with pytest.raises(ValidationError):
            AuditScores(schema_compliance=5, grounding_fidelity=-1, semantic_accuracy=5)

    def test_rejects_semantic_accuracy_out_of_range(self):
        """semantic_accuracy must be 0–10."""
        with pytest.raises(ValidationError):
            AuditScores(schema_compliance=5, grounding_fidelity=5, semantic_accuracy=15)

    def test_rejects_extra_field(self):
        """extra='forbid' — rejects unknown fields."""
        with pytest.raises(ValidationError):
            AuditScores(
                schema_compliance=5, grounding_fidelity=5, semantic_accuracy=5,
                extra_score=99,
            )


class TestAuditError:
    """Tests for AuditError model."""

    def test_happy_path(self):
        """Constructs successfully with all fields."""
        error = AuditError(
            target_id="e1",
            violation_type="missing_field",
            description="Entity missing normalized_name",
            fix_suggestion="Add normalized_name field",
        )
        assert error.target_id == "e1"
        assert error.violation_type == "missing_field"

    def test_rejects_extra_field(self):
        """extra='forbid' — rejects unknown fields."""
        with pytest.raises(ValidationError):
            AuditError(
                target_id="e1",
                violation_type="missing_field",
                description="desc",
                fix_suggestion="fix",
                severity="critical",
            )


class TestCorrectedKG:
    """Tests for CorrectedKG model."""

    def test_happy_path(self):
        """Constructs with entities and relationships."""
        kg = CorrectedKG(
            entities=[{"local_id": "e1", "type": "Model", "normalized_name": "BERT"}],
            relationships=[{"subject_id": "e1", "predicate": "solves", "object_id": "e2"}],
        )
        assert len(kg.entities) == 1
        assert len(kg.relationships) == 1

    def test_empty_kg(self):
        """Can construct with empty lists."""
        kg = CorrectedKG(entities=[], relationships=[])
        assert kg.entities == []
        assert kg.relationships == []

    def test_rejects_extra_field(self):
        """extra='forbid' — rejects unknown fields."""
        with pytest.raises(ValidationError):
            CorrectedKG(
                entities=[], relationships=[], metadata={"version": 1},
            )


class TestOntologyAuditResponse:
    """Tests for OntologyAuditResponse model."""

    def test_happy_path(self):
        """Constructs successfully with PASS verdict."""
        audit = OntologyAuditResponse(
            audit_trace="Verified all entities.",
            scores=AuditScores(schema_compliance=9, grounding_fidelity=8, semantic_accuracy=10),
            critical_errors=[],
            overall_verdict="PASS",
            confidence=ConfidenceLevel.HIGH,
            corrected_kg=CorrectedKG(entities=[], relationships=[]),
        )
        assert audit.overall_verdict == "PASS"
        assert audit.confidence == ConfidenceLevel.HIGH
        assert audit.corrected_kg.entities == []

    def test_review_needed_verdict(self):
        """REVIEW_NEEDED is a valid verdict."""
        audit = OntologyAuditResponse(
            audit_trace="Found minor issues.",
            scores=AuditScores(schema_compliance=6, grounding_fidelity=5, semantic_accuracy=7),
            critical_errors=[
                AuditError(
                    target_id="e1",
                    violation_type="missing_field",
                    description="Missing normalized_name",
                    fix_suggestion="Add normalized_name",
                ),
            ],
            overall_verdict="REVIEW_NEEDED",
            confidence=ConfidenceLevel.MEDIUM,
            corrected_kg=CorrectedKG(entities=[], relationships=[]),
        )
        assert audit.overall_verdict == "REVIEW_NEEDED"
        assert len(audit.critical_errors) == 1

    def test_fail_verdict(self):
        """FAIL is a valid verdict."""
        audit = OntologyAuditResponse(
            audit_trace="Critical errors found.",
            scores=AuditScores(schema_compliance=2, grounding_fidelity=3, semantic_accuracy=1),
            critical_errors=[
                AuditError(
                    target_id="e1",
                    violation_type="type_mismatch",
                    description="Entity type not in ontology",
                    fix_suggestion="Fix entity type",
                ),
            ],
            overall_verdict="FAIL",
            confidence=ConfidenceLevel.LOW,
            corrected_kg=CorrectedKG(entities=[], relationships=[]),
        )
        assert audit.overall_verdict == "FAIL"

    @pytest.mark.parametrize("invalid_verdict", ["PASSED", "FAILED", "invalid", "pass", ""])
    def test_rejects_invalid_verdict(self, invalid_verdict: str):
        """Only PASS, REVIEW_NEEDED, FAIL are valid verdicts."""
        with pytest.raises(ValidationError):
            OntologyAuditResponse(
                audit_trace="test",
                scores=AuditScores(schema_compliance=5, grounding_fidelity=5, semantic_accuracy=5),
                critical_errors=[],
                overall_verdict=invalid_verdict,
                confidence=ConfidenceLevel.HIGH,
                corrected_kg=CorrectedKG(entities=[], relationships=[]),
            )

    def test_missing_corrected_kg_raises(self):
        """Missing corrected_kg key raises ValidationError."""
        with pytest.raises(ValidationError):
            OntologyAuditResponse(
                audit_trace="test",
                scores=AuditScores(schema_compliance=5, grounding_fidelity=5, semantic_accuracy=5),
                critical_errors=[],
                overall_verdict="PASS",
                confidence=ConfidenceLevel.HIGH,
            )

    def test_rejects_extra_field(self):
        """extra='forbid' — rejects unknown fields."""
        with pytest.raises(ValidationError):
            OntologyAuditResponse(
                audit_trace="test",
                scores=AuditScores(schema_compliance=5, grounding_fidelity=5, semantic_accuracy=5),
                critical_errors=[],
                overall_verdict="PASS",
                confidence=ConfidenceLevel.HIGH,
                corrected_kg=CorrectedKG(entities=[], relationships=[]),
                extra_info="not allowed",
            )


class TestOntologyExtractionRawRef:
    """Tests for OntologyExtractionRawRef model."""

    def test_happy_path_with_extract_only(self):
        """Only extract_raw_id set."""
        ref = OntologyExtractionRawRef(extract_raw_id="abc123")
        assert ref.extract_raw_id == "abc123"
        assert ref.audit_raw_id is None

    def test_happy_path_with_both(self):
        """Both fields set."""
        ref = OntologyExtractionRawRef(
            extract_raw_id="abc123",
            audit_raw_id=["def456", "ghi789"],
        )
        assert ref.extract_raw_id == "abc123"
        assert ref.audit_raw_id == ["def456", "ghi789"]

    def test_defaults_to_none(self):
        """Default values are None."""
        ref = OntologyExtractionRawRef()
        assert ref.extract_raw_id is None
        assert ref.audit_raw_id is None

    def test_rejects_extra_field(self):
        """extra='forbid' — rejects unknown fields."""
        with pytest.raises(ValidationError):
            OntologyExtractionRawRef(
                extract_raw_id="abc123",
                unexpected_field="bad",
            )
