from __future__ import annotations

import json
from copy import deepcopy

from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_validator import (
    ResponseValidator,
    ValidationError,
)


def _valid_payload() -> dict[str, object]:
    return {
        "audit": {"confidence": "High", "audit_notes": "clean"},
        "affiliations": {
            "1": {
                "raw_string": "Department of Computer Science, Example University, USA",
                "parsed": {
                    "institution": "Example University",
                    "department": "Department of Computer Science",
                    "laboratory": None,
                    "city": None,
                    "country": "USA",
                    "state_region": None,
                },
            }
        },
        "authors": [
            {
                "name": "Jane Doe",
                "email": "jane@example.edu",
                "affiliation_id_refs": ["1"],
            }
        ],
    }


def _validate(payload: dict[str, object]) -> tuple[object, list[ValidationError]]:
    validator = ResponseValidator()
    return validator.validate(json.dumps(payload))


def test_layer1_fail_fast_on_invalid_json() -> None:
    validator = ResponseValidator()

    parsed, errors = validator.validate('{"audit": ')

    assert parsed is None
    assert len(errors) == 1
    assert errors[0].code == "SYNTAX_ERROR"
    assert errors[0].path == "$"


def test_layer1_top_level_keys_fail_fast() -> None:
    validator = ResponseValidator()

    parsed, errors = validator.validate(json.dumps({"audit": {}, "affiliations": {}}))

    assert parsed is None
    assert [error.code for error in errors] == ["SCHEMA_VIOLATION"]
    assert errors[0].path == "$"


def test_layer2_enum_and_type_errors() -> None:
    payload = _valid_payload()
    payload["audit"] = {"confidence": "Medium-High", "audit_notes": 123}

    parsed, errors = _validate(payload)
    codes = {error.code for error in errors}

    assert parsed is None
    assert "ENUM_ERROR" in codes
    assert "TYPE_ERROR" in codes


def test_layer2_rejects_invalid_email_and_extra_nested_field() -> None:
    payload = _valid_payload()
    payload["authors"][0]["email"] = "not-an-email"  # type: ignore[index]
    payload["affiliations"]["1"]["parsed"]["zipcode"] = "00000"  # type: ignore[index]

    parsed, errors = _validate(payload)
    indexed = {(error.code, error.path) for error in errors}

    assert parsed is None
    assert ("FORMAT_ERROR", "authors[0].email") in indexed
    assert ("SCHEMA_VIOLATION", "affiliations.1.parsed.zipcode") in indexed


def test_layer3_detects_non_sequential_affiliation_keys() -> None:
    payload = _valid_payload()
    payload["affiliations"] = {
        "1": deepcopy(payload["affiliations"]["1"]),  # type: ignore[index]
        "3": deepcopy(payload["affiliations"]["1"]),  # type: ignore[index]
    }

    parsed, errors = _validate(payload)

    assert parsed is None
    assert any(error.code == "KEY_ERROR" for error in errors)


def test_layer3_detects_reference_integrity_errors() -> None:
    payload = _valid_payload()
    payload["authors"][0]["affiliation_id_refs"] = ["2"]  # type: ignore[index]

    parsed, errors = _validate(payload)

    assert parsed is None
    assert any(
        error.code == "REFERENCE_ERROR" and error.path == "authors[0].affiliation_id_refs"
        for error in errors
    )


def test_layer3_enforces_empty_state_rule() -> None:
    payload = _valid_payload()
    payload["authors"] = []
    payload["audit"]["confidence"] = "High"  # type: ignore[index]

    parsed, errors = _validate(payload)

    assert parsed is None
    assert any(error.code == "STATE_ERROR" and error.path == "audit.confidence" for error in errors)


def test_layer4_emits_semantic_warnings_without_blocking_parse() -> None:
    payload = _valid_payload()
    payload["affiliations"]["1"]["raw_string"] = "too short"  # type: ignore[index]
    payload["affiliations"]["1"]["parsed"]["institution"] = None  # type: ignore[index]
    payload["affiliations"]["1"]["parsed"]["country"] = None  # type: ignore[index]

    parsed, errors = _validate(payload)
    warning_codes = [error.code for error in errors if error.severity == "warning"]

    assert parsed is not None
    assert "SEMANTIC_WARNING" in warning_codes
    assert "FORMAT_WARNING" in warning_codes


def test_format_errors_for_retry_critical_only_and_deduplicated() -> None:
    validator = ResponseValidator()
    errors = [
        ValidationError(
            code="ENUM_ERROR",
            path="audit.confidence",
            message="Invalid enum",
            severity="critical",
        ),
        ValidationError(
            code="ENUM_ERROR",
            path="audit.confidence",
            message="Invalid enum duplicated",
            severity="critical",
        ),
        ValidationError(
            code="SEMANTIC_WARNING",
            path="affiliations.1.parsed",
            message="Missing core fields",
            severity="warning",
        ),
    ]

    retry_text = validator.format_errors_for_retry(errors)

    assert retry_text == "- ENUM_ERROR at audit.confidence: Invalid enum"
