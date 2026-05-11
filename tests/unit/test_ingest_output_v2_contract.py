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
_INGEST_OUTPUT_V2_SCHEMA_PATH = (
    _SCHEMA_ROOT / "stage_io" / "active" / "ingest" / "ingest.output.v2.schema.json"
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


def _validate_ingest_output_v2(instance: dict[str, Any]) -> None:
    schema_registry = _load_schema_registry(_SCHEMA_ROOT.resolve())
    schema = json.loads(_INGEST_OUTPUT_V2_SCHEMA_PATH.read_text(encoding="utf-8"))
    schema["$id"] = _INGEST_OUTPUT_V2_SCHEMA_PATH.resolve().as_uri()
    Draft202012Validator(schema, registry=schema_registry).validate(instance)


def _build_openreview_profile_record() -> dict[str, Any]:
    return {
        "schema_version": "v1",
        "record_type": "paper",
        "canonical_id": "paper:openreview:abc123",
        "provenance": {
            "source_name": "openreview",
            "source_record_id": "abc123",
            "source_url": "https://openreview.net/forum?id=abc123",
            "pipeline_run_id": "run-2026-04-09-001",
            "ingested_by": "ingest",
            "notes": ["v2 contract red-phase payload"],
        },
        "confidence": 0.99,
        "quality_status": "validated",
        "timestamps": {
            "created_at": "2026-04-09T10:00:00Z",
            "updated_at": "2026-04-09T10:00:00Z",
            "validated_at": "2026-04-09T10:01:00Z",
            "processed_at": "2026-04-09T10:01:00Z",
        },
        "duplicate_group_id": None,
        "dedup_decision": None,
        "title": "Schema-First ArXiv Queue Contract Test",
        "abstract": "Representative OpenReview payload for ingest output v2 tests.",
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
        "keywords": ["schema-first", "arxiv"],
        "links": {},
        "submission_status": "accepted",
        "decision_text": "Accept",
    }


def _build_legacy_ingest_output_payload() -> dict[str, Any]:
    return {
        "run_context": {
            "pipeline_run_id": "run-2026-04-09-001",
            "config_hash": "cfg-sha256-12345",
            "git_sha": "abc1234",
            "input_snapshot_id": "snapshot-2026-04-09",
            "strict_mode": False,
        },
        "records": [_build_openreview_profile_record()],
        "module_execution_manifest": [
            {
                "module_name": "metadata_collect",
                "status": "completed",
                "processed_count": 1,
                "error_count": 0,
            }
        ],
    }


def _build_student_friendly_ingest_output_payload() -> dict[str, Any]:
    payload = _build_legacy_ingest_output_payload()
    payload["run_info"] = payload.pop("run_context")
    payload["module_run_summary"] = payload.pop("module_execution_manifest")
    payload["file_summary"] = {
        "pdf_artifacts": [],
        "markdown_artifacts": [],
    }
    return payload


def _build_arxiv_review_item(review_status: str = "pending") -> dict[str, Any]:
    return {
        "review_item_id": "arxiv_review:run-2026-04-09-001:abc123:ambiguous_match",
        "pipeline_run_id": "run-2026-04-09-001",
        "source_record_id": "abc123",
        "trigger_reason": "ambiguous_match",
        "match_status": "ambiguous",
        "match_score": 0.72,
        "candidate_snapshot": {
            "top_candidates": [
                {
                    "arxiv_id": "2501.01234",
                    "score": 0.72,
                }
            ]
        },
        "raw_response_ref": "raw://arxiv/abc123",
        "review_status": review_status,
        "created_at": "2026-04-09T10:02:00Z",
    }


def test_ingest_output_v2_schema_file_exists_and_is_valid_json() -> None:
    assert _INGEST_OUTPUT_V2_SCHEMA_PATH.exists(), (
        "Missing schema file: " f"{_INGEST_OUTPUT_V2_SCHEMA_PATH}"
    )

    data = json.loads(_INGEST_OUTPUT_V2_SCHEMA_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)


def test_ingest_output_v2_accepts_legacy_payload_without_arxiv_review_queue() -> None:
    payload = _build_legacy_ingest_output_payload()
    _validate_ingest_output_v2(payload)


def test_ingest_output_v2_accepts_payload_with_student_friendly_aliases() -> None:
    payload = _build_student_friendly_ingest_output_payload()
    _validate_ingest_output_v2(payload)


def test_ingest_output_v2_accepts_payload_with_arxiv_review_queue_item() -> None:
    payload = _build_legacy_ingest_output_payload()
    payload["arxiv_review_queue"] = [_build_arxiv_review_item(review_status="pending")]

    _validate_ingest_output_v2(payload)


def test_ingest_output_v2_rejects_payload_with_conflicting_alias_pairs() -> None:
    payload = _build_student_friendly_ingest_output_payload()
    payload["run_context"] = copy.deepcopy(payload["run_info"])
    payload["module_execution_manifest"] = copy.deepcopy(payload["module_run_summary"])
    payload["artifact_manifest"] = copy.deepcopy(payload["file_summary"])

    with pytest.raises(ValidationError):
        _validate_ingest_output_v2(payload)


def test_ingest_output_v2_rejects_invalid_review_status() -> None:
    payload = _build_legacy_ingest_output_payload()
    invalid_item = copy.deepcopy(_build_arxiv_review_item(review_status="pending"))
    invalid_item["review_status"] = "queued"
    payload["arxiv_review_queue"] = [invalid_item]

    with pytest.raises(ValidationError):
        _validate_ingest_output_v2(payload)
