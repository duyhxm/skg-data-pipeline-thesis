from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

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

_DOMAIN_SCHEMA_PATHS = {
    "ml_relation": _SCHEMA_ROOT / "domain" / "ml_relation.v1.schema.json",
    "task": _SCHEMA_ROOT / "domain" / "task.v1.schema.json",
    "dataset": _SCHEMA_ROOT / "domain" / "dataset.v1.schema.json",
    "method": _SCHEMA_ROOT / "domain" / "method.v1.schema.json",
    "architecture": _SCHEMA_ROOT / "domain" / "architecture.v1.schema.json",
    "model": _SCHEMA_ROOT / "domain" / "model.v1.schema.json",
}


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


def _validate_schema_instance(schema_key: str, instance: dict[str, Any]) -> None:
    schema_path = _DOMAIN_SCHEMA_PATHS[schema_key]
    registry = _load_schema_registry(_SCHEMA_ROOT.resolve())
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["$id"] = schema_path.resolve().as_uri()
    Draft202012Validator(schema, registry=registry).validate(instance)


def _base_envelope(record_type: str, canonical_id: str) -> dict[str, Any]:
    return {
        "schema_version": "v1",
        "record_type": record_type,
        "canonical_id": canonical_id,
        "provenance": {
            "source_name": "openreview",
            "source_record_id": "abc123",
        },
        "confidence": 0.95,
        "quality_status": "validated",
        "timestamps": {
            "created_at": "2026-04-14T10:00:00Z",
            "updated_at": "2026-04-14T10:00:00Z",
        },
    }


def _source_mention() -> dict[str, Any]:
    return {
        "paper_id": "paper:openreview:abc123",
        "mention_text": "example mention",
        "section": "abstract",
    }


def _taxonomy_ref() -> dict[str, Any]:
    return {
        "source_name": "arxiv",
        "topic_code": "cs.CL",
        "topic_label": "Computation and Language",
    }


def _build_ml_relation_payload() -> dict[str, Any]:
    payload = _base_envelope("ml_relation", "relation:paper-proposes-model:001")
    payload.update(
        {
            "relation_id": "relation:paper-proposes-model:001",
            "subject_ref": {
                "entity_type": "paper",
                "canonical_id": "paper:openreview:abc123",
            },
            "predicate": "proposes",
            "object_ref": {
                "entity_type": "model",
                "canonical_id": "model:bert-base",
            },
            "assertion_context": {
                "asserted_by_module": "entity_extraction",
                "evidence_refs": ["evidence://entity-extraction/abc123"],
                "confidence_score": 0.92,
            },
            "submission_status": "accepted",
            "graph_export": {
                "eligible": True,
                "blocked_reason": None,
            },
            "annotation_payload": {
                "source_system": "openreview",
            },
        }
    )
    return payload


def _build_task_payload() -> dict[str, Any]:
    payload = _base_envelope("task", "task:sequence-labeling")
    payload.update(
        {
            "task_id": "task:sequence-labeling",
            "name": "Sequence Labeling",
            "aliases": ["Token Classification"],
            "source_mentions": [_source_mention()],
            "taxonomy_refs": [_taxonomy_ref()],
            "review_state": "accepted",
        }
    )
    return payload


def _build_dataset_payload() -> dict[str, Any]:
    payload = _base_envelope("dataset", "dataset:conll2003")
    payload.update(
        {
            "dataset_id": "dataset:conll2003",
            "name": "CoNLL-2003",
            "aliases": ["CoNLL 2003"],
            "supported_task_ids": ["task:sequence-labeling"],
            "review_state": "accepted",
            "source_mentions": [_source_mention()],
        }
    )
    return payload


def _build_method_payload() -> dict[str, Any]:
    payload = _base_envelope("method", "method:dropout")
    payload.update(
        {
            "method_id": "method:dropout",
            "name": "Dropout",
            "method_type": "model_design_and_training",
            "aliases": ["dropout regularization"],
            "review_state": "accepted",
            "source_mentions": [_source_mention()],
        }
    )
    return payload


def _build_architecture_payload() -> dict[str, Any]:
    payload = _base_envelope("architecture", "architecture:transformer")
    payload.update(
        {
            "architecture_id": "architecture:transformer",
            "name": "Transformer",
            "aliases": ["self-attention architecture"],
            "review_state": "accepted",
            "source_mentions": [_source_mention()],
        }
    )
    return payload


def _build_model_payload() -> dict[str, Any]:
    payload = _base_envelope("model", "model:bert-base")
    payload.update(
        {
            "model_id": "model:bert-base",
            "name": "BERT-base",
            "aliases": ["BERT"],
            "solves_task_ids": ["task:sequence-labeling"],
            "trained_on_dataset_ids": ["dataset:conll2003"],
            "evaluated_on_dataset_ids": ["dataset:conll2003"],
            "applies_method_ids": ["method:dropout"],
            "review_state": "accepted",
            "source_mentions": [_source_mention()],
        }
    )
    return payload


AliasRule = tuple[str, str, str, str, Callable[[], dict[str, Any]]]

_ALIAS_RULES: list[AliasRule] = [
    (
        "ml_relation.assertion_context-relation_context",
        "ml_relation",
        "assertion_context",
        "relation_context",
        _build_ml_relation_payload,
    ),
    (
        "task.source_mentions-text_mentions",
        "task",
        "source_mentions",
        "text_mentions",
        _build_task_payload,
    ),
    (
        "task.taxonomy_refs-topic_references",
        "task",
        "taxonomy_refs",
        "topic_references",
        _build_task_payload,
    ),
    (
        "dataset.source_mentions-text_mentions",
        "dataset",
        "source_mentions",
        "text_mentions",
        _build_dataset_payload,
    ),
    (
        "method.source_mentions-text_mentions",
        "method",
        "source_mentions",
        "text_mentions",
        _build_method_payload,
    ),
    (
        "architecture.source_mentions-text_mentions",
        "architecture",
        "source_mentions",
        "text_mentions",
        _build_architecture_payload,
    ),
    (
        "model.source_mentions-text_mentions",
        "model",
        "source_mentions",
        "text_mentions",
        _build_model_payload,
    ),
]


@pytest.mark.parametrize(
    "_rule_id,schema_key,legacy_key,_new_key,builder",
    _ALIAS_RULES,
    ids=[rule[0] for rule in _ALIAS_RULES],
)
def test_domain_alias_pairs_accept_legacy_mode(
    _rule_id: str,
    schema_key: str,
    legacy_key: str,
    _new_key: str,
    builder: Callable[[], dict[str, Any]],
) -> None:
    payload = builder()
    assert legacy_key in payload

    _validate_schema_instance(schema_key, payload)


@pytest.mark.parametrize(
    "_rule_id,schema_key,legacy_key,new_key,builder",
    _ALIAS_RULES,
    ids=[rule[0] for rule in _ALIAS_RULES],
)
def test_domain_alias_pairs_accept_student_friendly_mode(
    _rule_id: str,
    schema_key: str,
    legacy_key: str,
    new_key: str,
    builder: Callable[[], dict[str, Any]],
) -> None:
    payload = builder()
    payload[new_key] = payload.pop(legacy_key)

    _validate_schema_instance(schema_key, payload)


@pytest.mark.parametrize(
    "_rule_id,schema_key,legacy_key,new_key,builder",
    _ALIAS_RULES,
    ids=[rule[0] for rule in _ALIAS_RULES],
)
def test_domain_alias_pairs_reject_dual_key_conflicts(
    _rule_id: str,
    schema_key: str,
    legacy_key: str,
    new_key: str,
    builder: Callable[[], dict[str, Any]],
) -> None:
    payload = builder()
    payload[new_key] = copy.deepcopy(payload[legacy_key])

    with pytest.raises(ValidationError):
        _validate_schema_instance(schema_key, payload)


@pytest.mark.parametrize(
    "_rule_id,schema_key,legacy_key,new_key,builder",
    _ALIAS_RULES,
    ids=[rule[0] for rule in _ALIAS_RULES],
)
def test_domain_alias_pairs_reject_missing_mandatory_pair(
    _rule_id: str,
    schema_key: str,
    legacy_key: str,
    new_key: str,
    builder: Callable[[], dict[str, Any]],
) -> None:
    payload = builder()
    payload.pop(legacy_key, None)
    payload.pop(new_key, None)

    with pytest.raises(ValidationError):
        _validate_schema_instance(schema_key, payload)
