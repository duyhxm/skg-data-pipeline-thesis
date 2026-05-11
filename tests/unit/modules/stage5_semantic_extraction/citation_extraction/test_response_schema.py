"""Unit tests for CitationExtractionResponse model."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.response_schema import (
    CitationExtractionResponse,
)


class TestCitationExtractionResponse:
    """Tests for CitationExtractionResponse envelope model."""

    def test_empty_construct(self) -> None:
        """CitationExtractionResponse() -> extracted_references=[]."""
        response = CitationExtractionResponse()
        assert response.extracted_references == []

    def test_empty_list(self) -> None:
        """CitationExtractionResponse(extracted_references=[]) -> empty."""
        response = CitationExtractionResponse(extracted_references=[])
        assert response.extracted_references == []

    def test_with_valid_references(self) -> None:
        """Valid ExtractedReference items pass validation."""
        response = CitationExtractionResponse(
            extracted_references=[
                {
                    "audit_info": {
                        "raw_text": "[1] Some reference.",
                        "confidence": "High",
                    },
                    "paper_info": {
                        "authors": ["Doe", "Smith"],
                        "has_et_al": False,
                    },
                    "venue": {"name": "NeurIPS"},
                    "identifiers": {"doi": "10.1234/test"},
                },
            ],
        )
        assert len(response.extracted_references) == 1
        ref = response.extracted_references[0]
        assert ref.audit_info.confidence == "High"
        assert ref.paper_info.authors == ["Doe", "Smith"]
        assert ref.venue.name == "NeurIPS"
        assert ref.identifiers.doi == "10.1234/test"

    def test_rejects_unknown_fields(self) -> None:
        """extra="forbid" raises ValidationError on unknown fields."""
        with pytest.raises(ValidationError):
            CitationExtractionResponse(
                extracted_references=[],
                unknown_field="should_fail",
            )

    def test_schema_has_required_structure(self) -> None:
        """model_json_schema() has correct structure."""
        schema = CitationExtractionResponse.model_json_schema()
        assert schema["type"] == "object"
        assert "extracted_references" in schema["properties"]
        assert "$defs" in schema
        assert "ExtractedReference" in schema["$defs"]
        assert "AuditInfo" in schema["$defs"]
        assert "PaperInfo" in schema["$defs"]

    def test_schema_additional_properties_false(self) -> None:
        """extra="forbid" -> additionalProperties: false in schema."""
        schema = CitationExtractionResponse.model_json_schema()
        assert schema.get("additionalProperties") is False

    def test_model_dump_roundtrip(self) -> None:
        """model_dump(mode='json') produces serializable output."""
        response = CitationExtractionResponse(extracted_references=[])
        dumped = response.model_dump(mode="json")
        assert dumped == {"extracted_references": []}

    def test_rejects_invalid_confidence_level(self) -> None:
        """Invalid confidence enum value raises ValidationError."""
        with pytest.raises(ValidationError):
            CitationExtractionResponse(
                extracted_references=[
                    {
                        "audit_info": {
                            "raw_text": "[1] Some ref.",
                            "confidence": "INVALID",
                        },
                        "paper_info": {
                            "authors": ["Doe"],
                            "has_et_al": False,
                        },
                    },
                ],
            )

    def test_rejects_missing_required_nested_fields(self) -> None:
        """Missing required nested fields raise ValidationError."""
        with pytest.raises(ValidationError):
            CitationExtractionResponse(
                extracted_references=[
                    {
                        "audit_info": {
                            "raw_text": "[1] Some ref.",
                            "confidence": "High",
                        },
                        "paper_info": {
                            # Missing required 'has_et_al'
                            "authors": ["Doe"],
                        },
                    },
                ],
            )
