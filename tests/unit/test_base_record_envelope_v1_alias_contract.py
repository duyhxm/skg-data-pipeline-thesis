from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

_BASE_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "skg_pipeline"
    / "contracts"
    / "schemas"
    / "base"
    / "record-envelope.v1.schema.json"
)

_MANDATORY_ALIAS_PAIRS: list[tuple[str, str]] = [
    ("record_type", "entity_type"),
    ("provenance", "source_trace"),
    ("quality_status", "review_status"),
]

_OPTIONAL_ALIAS_SAMPLES: list[tuple[str, str, Any]] = [
    (
        "dedup_decision",
        "duplicate_resolution",
        {
            "action": "merge",
            "reason_code": "title_similarity",
            "confidence_score": 0.96,
            "evidence_refs": ["evidence://quality_control/group-001"],
        },
    ),
    ("duplicate_group_id", "duplicate_set_id", "dup-group-001"),
]


def _load_base_schema() -> dict[str, Any]:
    return json.loads(_BASE_SCHEMA_PATH.read_text(encoding="utf-8"))


def _validate_base_record_envelope(instance: dict[str, Any]) -> None:
    Draft202012Validator(_load_base_schema()).validate(instance)


def _build_legacy_record_envelope() -> dict[str, Any]:
    return {
        "schema_version": "v1",
        "record_type": "paper",
        "canonical_id": "paper:openreview:abc123",
        "provenance": {
            "source_name": "openreview",
            "source_record_id": "abc123",
            "source_url": "https://openreview.net/forum?id=abc123",
            "pipeline_run_id": "run-2026-04-14-001",
            "ingested_by": "ingest",
            "notes": ["base alias contract test"],
        },
        "confidence": 0.98,
        "quality_status": "validated",
        "timestamps": {
            "created_at": "2026-04-14T00:00:00Z",
            "updated_at": "2026-04-14T00:00:00Z",
            "validated_at": "2026-04-14T00:01:00Z",
            "processed_at": "2026-04-14T00:01:00Z",
        },
    }


def test_base_record_envelope_accepts_legacy_alias_payload() -> None:
    _validate_base_record_envelope(_build_legacy_record_envelope())


@pytest.mark.parametrize("legacy_key,new_key", _MANDATORY_ALIAS_PAIRS)
def test_base_record_envelope_accepts_student_friendly_mandatory_aliases(
    legacy_key: str,
    new_key: str,
) -> None:
    payload = _build_legacy_record_envelope()
    payload[new_key] = payload.pop(legacy_key)

    _validate_base_record_envelope(payload)


@pytest.mark.parametrize("legacy_key,new_key", _MANDATORY_ALIAS_PAIRS)
def test_base_record_envelope_rejects_missing_mandatory_alias_pair(
    legacy_key: str,
    new_key: str,
) -> None:
    payload = _build_legacy_record_envelope()
    payload.pop(legacy_key)
    payload.pop(new_key, None)

    with pytest.raises(ValidationError):
        _validate_base_record_envelope(payload)


@pytest.mark.parametrize("legacy_key,new_key", _MANDATORY_ALIAS_PAIRS)
def test_base_record_envelope_rejects_conflicting_mandatory_alias_pair(
    legacy_key: str,
    new_key: str,
) -> None:
    payload = _build_legacy_record_envelope()
    payload[new_key] = copy.deepcopy(payload[legacy_key])

    with pytest.raises(ValidationError):
        _validate_base_record_envelope(payload)


@pytest.mark.parametrize(
    "legacy_key,new_key,sample_value",
    _OPTIONAL_ALIAS_SAMPLES,
)
def test_base_record_envelope_accepts_optional_alias_modes(
    legacy_key: str,
    new_key: str,
    sample_value: Any,
) -> None:
    base_payload = _build_legacy_record_envelope()

    # Neither optional alias key is present.
    _validate_base_record_envelope(base_payload)

    legacy_payload = copy.deepcopy(base_payload)
    legacy_payload[legacy_key] = copy.deepcopy(sample_value)
    _validate_base_record_envelope(legacy_payload)

    student_payload = copy.deepcopy(base_payload)
    student_payload[new_key] = copy.deepcopy(sample_value)
    _validate_base_record_envelope(student_payload)


@pytest.mark.parametrize(
    "legacy_key,new_key,sample_value",
    _OPTIONAL_ALIAS_SAMPLES,
)
def test_base_record_envelope_rejects_conflicting_optional_alias_pair(
    legacy_key: str,
    new_key: str,
    sample_value: Any,
) -> None:
    payload = _build_legacy_record_envelope()
    payload[legacy_key] = copy.deepcopy(sample_value)
    payload[new_key] = copy.deepcopy(sample_value)

    with pytest.raises(ValidationError):
        _validate_base_record_envelope(payload)


def test_base_record_envelope_marks_legacy_aliases_as_deprecated() -> None:
    schema = _load_base_schema()
    properties = schema.get("properties", {})

    for legacy_key in [
        "record_type",
        "provenance",
        "quality_status",
        "dedup_decision",
        "duplicate_group_id",
    ]:
        descriptor = properties.get(legacy_key, {})
        assert descriptor.get("deprecated") is True
        description = descriptor.get("description")
        assert isinstance(description, str)
        assert "Deprecated legacy alias" in description
