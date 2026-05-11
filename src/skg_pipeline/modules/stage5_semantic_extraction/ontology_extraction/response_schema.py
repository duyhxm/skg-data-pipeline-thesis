"""Pydantic response models for ontology extraction LLM calls.

Defines the schemas for:
- ``OntologyExtractionResponse``: LLM extraction output (used with Guided Decoding)
- ``OntologyAuditResponse``: LLM audit output (used with Guided Decoding)
- Supporting models: ``CorrectedKG``, ``AuditScores``, ``AuditError``, ``OntologyExtractionRawRef``
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from skg_pipeline.contracts.models.enums import ConfidenceLevel


class OntologyExtractionAudit(BaseModel):
    """Self-audit metadata within the extraction response."""

    model_config = ConfigDict(extra="forbid")

    overall_confidence: ConfidenceLevel
    connectivity_note: str


class OntologyExtractionResponse(BaseModel):
    """Schema for the LLM extraction response.

    Guided Decoding schema for Step 1 (llm_extract).
    """

    model_config = ConfigDict(extra="forbid")

    reasoning_trace: str = Field(
        ..., description="Chain-of-thought reasoning before extraction"
    )
    audit: OntologyExtractionAudit
    entities: list[dict[str, Any]]
    relationships: list[dict[str, Any]]


class AuditScores(BaseModel):
    """Quality scores from the audit LLM."""

    model_config = ConfigDict(extra="forbid")

    schema_compliance: int = Field(..., ge=0, le=10)
    grounding_fidelity: int = Field(..., ge=0, le=10)
    semantic_accuracy: int = Field(..., ge=0, le=10)


class AuditError(BaseModel):
    """A single issue found by the audit LLM."""

    model_config = ConfigDict(extra="forbid")

    target_id: str
    violation_type: str
    description: str
    fix_suggestion: str


class CorrectedKG(BaseModel):
    """Corrected knowledge graph output from the audit LLM."""

    model_config = ConfigDict(extra="forbid")

    entities: list[dict[str, Any]]
    relationships: list[dict[str, Any]]


class OntologyAuditResponse(BaseModel):
    """Schema for the LLM audit response.

    Guided Decoding schema for Step 2 (llm_audit).
    """

    model_config = ConfigDict(extra="forbid")

    audit_trace: str
    scores: AuditScores
    critical_errors: list[AuditError]
    overall_verdict: Literal["PASS", "REVIEW_NEEDED", "FAIL"]
    confidence: ConfidenceLevel
    corrected_kg: CorrectedKG


class OntologyExtractionRawRef(BaseModel):
    """Raw LLM response provenance reference model.

    Note: The actual stored format in
    ``semantics.raw_references.ontology_extraction`` is a flat list of
    string IDs (not this model). This schema is reserved for potential
    future structured storage or Guided Decoding use.
    """

    model_config = ConfigDict(extra="forbid")

    extract_raw_id: str | None = None
    audit_raw_id: list[str] | None = None
