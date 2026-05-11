from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

_SCHEMA_ROOT = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "skg_pipeline"
    / "contracts"
    / "schemas"
)
_QUALITY_CONTROL_INPUT_V2_SCHEMA_PATH = (
    _SCHEMA_ROOT / "stage_io" / "active" / "quality_control" / "quality_control.input.v2.schema.json"
)
_QUALITY_CONTROL_OUTPUT_V2_SCHEMA_PATH = (
    _SCHEMA_ROOT / "stage_io" / "active" / "quality_control" / "quality_control.output.v2.schema.json"
)


@lru_cache(maxsize=1)
def _load_schema_registry(schema_root: Path) -> Registry:
    resources: list[tuple[str, Resource[dict[str, Any]]]] = []
    for schema_file in schema_root.rglob("*.schema.json"):
        payload = json.loads(schema_file.read_text(encoding="utf-8"))
        payload["$id"] = schema_file.resolve().as_uri()
        resources.append(
            (
                schema_file.resolve().as_uri(),
                Resource(contents=payload, specification=DRAFT202012),
            )
        )
    return Registry().with_resources(resources)


def _validate_instance(schema_path: Path, instance: dict[str, Any]) -> None:
    schema_registry = _load_schema_registry(_SCHEMA_ROOT.resolve())
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["$id"] = schema_path.resolve().as_uri()
    Draft202012Validator(schema, registry=schema_registry).validate(instance)


def _build_run_context() -> dict[str, Any]:
    return {
        "pipeline_run_id": "run-2026-04-14-001",
        "config_hash": "cfg-sha256-12345",
        "git_sha": "abc1234",
        "input_snapshot_id": "snapshot-2026-04-14",
        "strict_mode": False,
    }


def _build_domain_paper() -> dict[str, Any]:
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
            "notes": ["quality_control.v2 contract test payload"],
        },
        "confidence": 0.99,
        "quality_status": "validated",
        "timestamps": {
            "created_at": "2026-04-14T10:00:00Z",
            "updated_at": "2026-04-14T10:00:00Z",
            "validated_at": "2026-04-14T10:01:00Z",
            "processed_at": "2026-04-14T10:01:00Z",
        },
        "duplicate_group_id": None,
        "dedup_decision": None,
        "title": "Generalized quality-control contract sample",
        "abstract": "Representative paper payload for v2 stage-IO validation.",
        "year": 2026,
        "venue": {
            "name": "NeurIPS",
            "track": "Conference",
            "venue_type": "conference",
        },
        "authors": [
            {
                "author_id": "author:alice",
                "name": "Alice Nguyen",
                "profile_id": "~Alice_Nguyen1",
                "affiliation_ids": ["aff:open-university-lab"],
            }
        ],
        "keywords": ["quality-control", "schema-first"],
        "links": {},
        "submission_status": "accepted",
    }


def _build_input_payload_with_new_keys() -> dict[str, Any]:
    return {
        "run_context": _build_run_context(),
        "records": [_build_domain_paper()],
        "check_plan": [
            {
                "check_id": "duplicate-risk-default",
                "check_type": "duplicate_risk",
                "enabled": True,
                "parameters": {"strategy": "pairwise-similarity"},
            }
        ],
        "quality_candidates": [
            {
                "candidate_group_id": "qc-group-001",
                "record_ids": ["paper:openreview:abc123"],
                "check_id": "duplicate-risk-default",
                "trigger_reason": "title_abstract_similarity",
            }
        ],
        "decision_thresholds": {
            "duplicate_risk": 0.95,
            "low_confidence_extraction": 0.8,
        },
        "policy_profile_id": "quality-policy:default-v2",
    }


def _build_input_payload_with_run_info_alias() -> dict[str, Any]:
    payload = _build_input_payload_with_new_keys()
    payload["run_info"] = payload.pop("run_context")
    return payload


def _build_input_payload_with_legacy_aliases() -> dict[str, Any]:
    return {
        "run_context": _build_run_context(),
        "records": [_build_domain_paper()],
        "conflict_candidates": [
            {
                "group_id": "group-001",
                "record_ids": [
                    "paper:openreview:abc123",
                    "paper:openreview:abc123-duplicate",
                ],
                "candidate_reason": "title_abstract_similarity",
            }
        ],
        "thresholds": {
            "merge_threshold": 0.95,
            "review_threshold": 0.8,
        },
    }


def _build_output_payload_with_new_keys() -> dict[str, Any]:
    return {
        "run_context": _build_run_context(),
        "records": [_build_domain_paper()],
        "quality_findings": [
            {
                "finding_id": "finding-001",
                "check_type": "duplicate_risk",
                "severity": "warning",
                "record_refs": ["paper:openreview:abc123"],
                "confidence": 0.93,
                "reason_code": "title_abstract_similarity",
                "decision_source": "policy_rule",
                "evidence_refs": ["evidence://quality/finding-001"],
            }
        ],
        "action_recommendations": [
            {
                "recommendation_id": "rec-001",
                "finding_ids": ["finding-001"],
                "action": "review_required",
                "priority": "medium",
                "confidence": 0.93,
                "decision_source": "policy_rule",
            }
        ],
        "quality_summary": {
            "total_findings": 1,
            "total_recommendations": 1,
            "review_required_count": 1,
            "findings_by_type": {
                "duplicate_risk": 1,
            },
            "findings_by_severity": {
                "warning": 1,
            },
            "recommendations_by_action": {
                "review_required": 1,
            },
        },
        "review_queue_refs": [
            "review://quality/run-2026-04-14-001/item-001",
        ],
    }


def _build_output_payload_with_run_info_alias() -> dict[str, Any]:
    payload = _build_output_payload_with_new_keys()
    payload["run_info"] = payload.pop("run_context")
    return payload


def _build_output_payload_with_legacy_summary_alias() -> dict[str, Any]:
    return {
        "run_context": _build_run_context(),
        "records": [_build_domain_paper()],
        "resolution_summary": {
            "total_groups": 1,
            "merged_groups": 0,
            "discarded_groups": 0,
            "review_required_groups": 1,
        },
    }


def test_quality_control_v2_schema_files_exist_and_parse() -> None:
    schema_paths = [
        _QUALITY_CONTROL_INPUT_V2_SCHEMA_PATH,
        _QUALITY_CONTROL_OUTPUT_V2_SCHEMA_PATH,
    ]
    for schema_path in schema_paths:
        assert schema_path.exists(), f"Missing schema file: {schema_path}"
        payload = json.loads(schema_path.read_text(encoding="utf-8"))
        assert isinstance(payload, dict)


def test_quality_control_input_v2_accepts_payload_with_new_keys() -> None:
    payload = _build_input_payload_with_new_keys()
    _validate_instance(_QUALITY_CONTROL_INPUT_V2_SCHEMA_PATH, payload)


def test_quality_control_input_v2_accepts_payload_with_run_info_alias() -> None:
    payload = _build_input_payload_with_run_info_alias()
    _validate_instance(_QUALITY_CONTROL_INPUT_V2_SCHEMA_PATH, payload)


def test_quality_control_input_v2_accepts_payload_with_legacy_aliases() -> None:
    payload = _build_input_payload_with_legacy_aliases()
    _validate_instance(_QUALITY_CONTROL_INPUT_V2_SCHEMA_PATH, payload)


def test_quality_control_input_v2_rejects_payload_with_conflicting_alias_pairs() -> (
    None
):
    payload = _build_input_payload_with_new_keys()
    payload["conflict_candidates"] = [
        {
            "group_id": "group-001",
            "record_ids": [
                "paper:openreview:abc123",
                "paper:openreview:abc123-duplicate",
            ],
            "candidate_reason": "title_abstract_similarity",
        }
    ]
    payload["thresholds"] = {
        "merge_threshold": 0.95,
        "review_threshold": 0.8,
    }

    with pytest.raises(ValidationError):
        _validate_instance(_QUALITY_CONTROL_INPUT_V2_SCHEMA_PATH, payload)


def test_quality_control_input_v2_rejects_both_run_context_aliases() -> None:
    payload = _build_input_payload_with_run_info_alias()
    payload["run_context"] = copy.deepcopy(payload["run_info"])

    with pytest.raises(ValidationError):
        _validate_instance(_QUALITY_CONTROL_INPUT_V2_SCHEMA_PATH, payload)


def test_quality_control_output_v2_accepts_payload_with_new_keys() -> None:
    payload = _build_output_payload_with_new_keys()
    _validate_instance(_QUALITY_CONTROL_OUTPUT_V2_SCHEMA_PATH, payload)


def test_quality_control_output_v2_accepts_payload_with_run_info_alias() -> None:
    payload = _build_output_payload_with_run_info_alias()
    _validate_instance(_QUALITY_CONTROL_OUTPUT_V2_SCHEMA_PATH, payload)


def test_quality_control_output_v2_accepts_payload_with_legacy_summary_alias() -> None:
    payload = _build_output_payload_with_legacy_summary_alias()
    _validate_instance(_QUALITY_CONTROL_OUTPUT_V2_SCHEMA_PATH, payload)


def test_quality_control_output_v2_rejects_both_summary_aliases() -> None:
    payload = _build_output_payload_with_new_keys()
    payload["resolution_summary"] = {
        "total_groups": 1,
        "merged_groups": 0,
        "discarded_groups": 0,
        "review_required_groups": 1,
    }

    with pytest.raises(ValidationError):
        _validate_instance(_QUALITY_CONTROL_OUTPUT_V2_SCHEMA_PATH, payload)


def test_quality_control_output_v2_rejects_both_run_context_aliases() -> None:
    payload = _build_output_payload_with_run_info_alias()
    payload["run_context"] = copy.deepcopy(payload["run_info"])

    with pytest.raises(ValidationError):
        _validate_instance(_QUALITY_CONTROL_OUTPUT_V2_SCHEMA_PATH, payload)


def test_quality_control_output_v2_rejects_missing_summary_representation() -> None:
    payload = copy.deepcopy(_build_output_payload_with_new_keys())
    payload.pop("quality_summary")

    with pytest.raises(ValidationError):
        _validate_instance(_QUALITY_CONTROL_OUTPUT_V2_SCHEMA_PATH, payload)
