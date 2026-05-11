from __future__ import annotations

import json

import pytest
from pydantic import ValidationError as PydanticValidationError

from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.parser import (
    OutputParser,
)


def _valid_extracted_references() -> list[dict]:
    return [
        {
            "reference_id": "550e8400-e29b-41d4-a716-446655440000",
            "audit_info": {
                "raw_text": "Doe, J. et al. (2023). Deep Learning for NLP. NeurIPS.",
                "confidence": "High",
                "reference_marker": "[1]",
                "audit_notes": None,
            },
            "paper_info": {
                "title": "Deep Learning for NLP",
                "authors": ["Doe, J."],
                "has_et_al": True,
                "year": 2023,
                "entry_type": "inproceedings",
            },
            "venue": {"name": "NeurIPS"},
            "identifiers": {
                "doi": "10.1234/neurips.2023.001",
                "arxiv_id": None,
                "url": None,
            },
        }
    ]


def _valid_json_output() -> str:
    return json.dumps(
        {"extracted_references": _valid_extracted_references()}
    )


class TestOutputParser:
    def test_parses_valid_json_with_fences(self) -> None:
        inner = _valid_json_output()
        raw = f"```json\n{inner}\n```"

        result = OutputParser.parse_and_validate(raw)

        assert len(result) == 1
        assert result[0]["audit_info"]["confidence"] == "High"
        assert result[0]["paper_info"]["title"] == "Deep Learning for NLP"

    def test_parses_bare_json_object(self) -> None:
        raw = _valid_json_output()

        result = OutputParser.parse_and_validate(raw)

        assert len(result) == 1
        assert result[0]["paper_info"]["year"] == 2023

    def test_parses_bare_json_array(self) -> None:
        raw = json.dumps(_valid_extracted_references())

        result = OutputParser.parse_and_validate(raw)

        assert len(result) == 1
        assert result[0]["venue"]["name"] == "NeurIPS"

    def test_raises_on_malformed_json(self) -> None:
        raw = "not json at all"

        with pytest.raises(ValueError, match="No valid JSON"):
            OutputParser.parse_and_validate(raw)

    def test_raises_on_missing_required_fields(self) -> None:
        raw = json.dumps(
            {
                "extracted_references": [
                    {
                        "reference_id": "bad-ref",
                    }
                ]
            }
        )

        with pytest.raises(PydanticValidationError):
            OutputParser.parse_and_validate(raw)

    def test_handles_empty_references_list(self) -> None:
        raw = json.dumps({"extracted_references": []})

        result = OutputParser.parse_and_validate(raw)

        assert result == []

    def test_handles_invalid_reference_type_in_list(self) -> None:
        raw = json.dumps({"extracted_references": ["not_a_dict"]})

        with pytest.raises(PydanticValidationError):
            OutputParser.parse_and_validate(raw)

    def test_parses_envelope_format_directly(self) -> None:
        """Verify that {'extracted_references': [...]} envelope validates correctly."""
        raw = _valid_json_output()

        result = OutputParser.parse_and_validate(raw)

        assert len(result) == 1
        assert result[0]["audit_info"]["confidence"] == "High"
        assert result[0]["paper_info"]["title"] == "Deep Learning for NLP"
        assert result[0]["identifiers"]["doi"] == "10.1234/neurips.2023.001"

    def test_handles_non_list_non_dict_top_level(self) -> None:
        raw = "42"

        with pytest.raises(ValueError, match="No valid JSON"):
            OutputParser.parse_and_validate(raw)
