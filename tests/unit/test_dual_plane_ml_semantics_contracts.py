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

_DOMAIN_SCHEMA_PATHS = {
    "task": _SCHEMA_ROOT / "domain" / "task.v1.schema.json",
    "dataset": _SCHEMA_ROOT / "domain" / "dataset.v1.schema.json",
    "method": _SCHEMA_ROOT / "domain" / "method.v1.schema.json",
    "architecture": _SCHEMA_ROOT / "domain" / "architecture.v1.schema.json",
    "model": _SCHEMA_ROOT / "domain" / "model.v1.schema.json",
    "source_topic": _SCHEMA_ROOT / "domain" / "source_topic.v1.schema.json",
    "work_identifier": _SCHEMA_ROOT / "domain" / "work_identifier.v1.schema.json",
    "ml_relation": _SCHEMA_ROOT / "domain" / "ml_relation.v1.schema.json",
    "graph_projection": _SCHEMA_ROOT / "domain" / "graph_projection.v1.schema.json",
}

_STAGE_SCHEMA_PATHS = {
    "enrich_output_v2": _SCHEMA_ROOT / "stage_io" / "active" / "enrich" / "enrich.output.v2.schema.json",
    "finalize_input_v2": _SCHEMA_ROOT / "stage_io" / "active" / "finalize" / "finalize.input.v2.schema.json",
    "finalize_output_v2": _SCHEMA_ROOT / "stage_io" / "active" / "finalize" / "finalize.output.v2.schema.json",
    "rdf_export_input_v2": _SCHEMA_ROOT
    / "stage_io"
    / "active"
    / "rdf_export"
    / "rdf_export.input.v2.schema.json",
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


def _validate_schema_instance(schema_path: Path, instance: dict[str, Any]) -> None:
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
            "source_url": "https://openreview.net/forum?id=abc123",
            "pipeline_run_id": "run-2026-04-13-001",
            "ingested_by": "enrich",
            "notes": ["dual-plane contract test"],
        },
        "confidence": 0.95,
        "quality_status": "validated",
        "timestamps": {
            "created_at": "2026-04-13T10:00:00Z",
            "updated_at": "2026-04-13T10:00:00Z",
            "validated_at": "2026-04-13T10:01:00Z",
            "processed_at": "2026-04-13T10:01:00Z",
        },
        "duplicate_group_id": None,
        "dedup_decision": None,
    }


def _build_task_record() -> dict[str, Any]:
    payload = _base_envelope("task", "task:sequence-labeling")
    payload.update(
        {
            "task_id": "task:sequence-labeling",
            "name": "Sequence Labeling",
            "normalized_name": "sequence labeling",
            "description": "Assign a label per token in a sequence.",
            "task_family": "nlp",
            "aliases": ["Token Classification"],
            "source_mentions": [
                {
                    "paper_id": "paper:openreview:abc123",
                    "mention_text": "sequence labeling",
                    "section": "abstract",
                    "span_start": 0,
                    "span_end": 16,
                }
            ],
            "taxonomy_refs": [
                {
                    "source_name": "arxiv",
                    "topic_code": "cs.CL",
                    "topic_label": "Computation and Language",
                }
            ],
            "review_state": "accepted",
            "status_reason": None,
        }
    )
    return payload


def _build_dataset_record() -> dict[str, Any]:
    payload = _base_envelope("dataset", "dataset:conll2003")
    payload.update(
        {
            "dataset_id": "dataset:conll2003",
            "name": "CoNLL-2003",
            "normalized_name": "conll-2003",
            "description": "NER benchmark dataset.",
            "homepage_url": "https://www.clips.uantwerpen.be/conll2003/ner/",
            "license": None,
            "aliases": ["CoNLL 2003"],
            "supported_task_ids": ["task:sequence-labeling"],
            "review_state": "accepted",
            "source_mentions": [
                {
                    "paper_id": "paper:openreview:abc123",
                    "mention_text": "CoNLL-2003",
                    "section": "experiments",
                }
            ],
        }
    )
    return payload


def _build_method_record() -> dict[str, Any]:
    payload = _base_envelope("method", "method:dropout")
    payload.update(
        {
            "method_id": "method:dropout",
            "name": "Dropout",
            "normalized_name": "dropout",
            "method_type": "model_design_and_training",
            "description": "Regularization technique.",
            "aliases": ["dropout regularization"],
            "parent_method_id": None,
            "variant_of_method_id": None,
            "review_state": "accepted",
            "source_mentions": [
                {
                    "paper_id": "paper:openreview:abc123",
                    "mention_text": "dropout",
                    "section": "method",
                }
            ],
        }
    )
    return payload


def _build_architecture_record() -> dict[str, Any]:
    payload = _base_envelope("architecture", "architecture:transformer")
    payload.update(
        {
            "architecture_id": "architecture:transformer",
            "name": "Transformer",
            "normalized_name": "transformer",
            "description": "Attention-based architecture.",
            "aliases": ["self-attention architecture"],
            "variant_of_architecture_id": None,
            "review_state": "accepted",
            "source_mentions": [
                {
                    "paper_id": "paper:openreview:abc123",
                    "mention_text": "Transformer",
                    "section": "method",
                }
            ],
        }
    )
    return payload


def _build_model_record() -> dict[str, Any]:
    payload = _base_envelope("model", "model:bert-base")
    payload.update(
        {
            "model_id": "model:bert-base",
            "name": "BERT-base",
            "normalized_name": "bert-base",
            "description": "Pretrained BERT base model.",
            "aliases": ["BERT"],
            "instance_of_architecture_id": "architecture:transformer",
            "variant_of_model_id": None,
            "solves_task_ids": ["task:sequence-labeling"],
            "trained_on_dataset_ids": ["dataset:conll2003"],
            "evaluated_on_dataset_ids": ["dataset:conll2003"],
            "applies_method_ids": ["method:dropout"],
            "release_year": 2018,
            "review_state": "accepted",
            "source_mentions": [
                {
                    "paper_id": "paper:openreview:abc123",
                    "mention_text": "BERT-base",
                    "section": "experiments",
                }
            ],
        }
    )
    return payload


def _build_source_topic_record() -> dict[str, Any]:
    payload = _base_envelope("source_topic", "topic:arxiv:cs.CL")
    payload.update(
        {
            "topic_id": "topic:arxiv:cs.CL",
            "source_system": "arxiv_api",
            "topic_code": "cs.CL",
            "label": "Computation and Language",
            "description": None,
            "parent_topic_code": None,
        }
    )
    return payload


def _build_work_identifier_record() -> dict[str, Any]:
    payload = _base_envelope("work_identifier", "identifier:scheme:doi")
    payload.update(
        {
            "identifier_id": "identifier:scheme:doi",
            "scheme_name": "doi",
            "display_name": "DOI scheme",
            "namespace_uri": "https://doi.org/",
            "normalization_rule": "lowercase+trim",
        }
    )
    return payload


def _build_relation_record() -> dict[str, Any]:
    payload = _base_envelope("ml_relation", "relation:paper-proposes-model:001")
    payload.update(
        {
            "relation_id": "relation:paper-proposes-model:001",
            "subject_ref": {
                "entity_type": "paper",
                "canonical_id": "paper:openreview:abc123",
                "display_name": "Sample Paper",
            },
            "predicate": "proposes",
            "object_ref": {
                "entity_type": "model",
                "canonical_id": "model:bert-base",
                "display_name": "BERT-base",
            },
            "assertion_context": {
                "asserted_by_module": "entity_extraction",
                "extraction_strategy": "llm-ensemble-v1",
                "evidence_refs": ["evidence://entity-extraction/abc123"],
                "source_system": "openreview",
                "confidence_score": 0.92,
                "rationale": "Model mention and novelty cue detected.",
                "observed_at": "2026-04-13T10:05:00Z",
            },
            "submission_status": "accepted",
            "graph_export": {
                "eligible": True,
                "blocked_reason": None,
                "last_evaluated_at": "2026-04-13T10:06:00Z",
            },
            "annotation_payload": {
                "source_system": "openreview",
                "confidence_score": 0.92,
                "identifier_value": None,
                "topic_source_system": None,
                "topic_confidence_score": None,
            },
            "temporal": {
                "asserted_at": "2026-04-13T10:05:00Z",
                "valid_from": None,
                "valid_to": None,
            },
        }
    )
    return payload


def _build_graph_projection() -> dict[str, Any]:
    return {
        "projection_version": "v1",
        "generated_at": "2026-04-13T10:07:00Z",
        "generator": {
            "pipeline_run_id": "run-2026-04-13-001",
            "stage": "enrich",
            "config_hash": "cfg-sha256-12345",
            "strict_mode": False,
        },
        "nodes": [
            {
                "node_id": "paper:openreview:abc123",
                "class_iri": "https://w3id.org/scholkg/ontology/ScholarlyWork",
                "label": "Sample Paper",
                "literal_facts": [
                    {
                        "predicate_iri": "https://w3id.org/scholkg/ontology/titleText",
                        "value": "Sample Paper",
                        "datatype_iri": "http://www.w3.org/2001/XMLSchema#string",
                        "language": None,
                    }
                ],
                "source_record_refs": ["paper:openreview:abc123"],
            },
            {
                "node_id": "model:bert-base",
                "class_iri": "https://w3id.org/scholkg/ontology/Model",
                "label": "BERT-base",
                "literal_facts": [],
                "source_record_refs": ["model:bert-base"],
            },
        ],
        "edges": [
            {
                "edge_id": "edge:paper-proposes-model:001",
                "subject_id": "paper:openreview:abc123",
                "predicate_iri": "https://w3id.org/scholkg/ontology/proposes",
                "object_id": "model:bert-base",
                "annotations": {
                    "source_system": "openreview",
                    "confidence_score": 0.92,
                    "identifier_value": None,
                    "evidence_refs": ["evidence://entity-extraction/abc123"],
                },
            }
        ],
        "stats": {
            "node_count": 2,
            "edge_count": 1,
            "eligible_relation_count": 1,
            "blocked_relation_count": 0,
        },
    }


def _build_paper_record() -> dict[str, Any]:
    payload = _base_envelope("paper", "paper:openreview:abc123")
    payload.update(
        {
            "title": "Sample Paper",
            "abstract": "A sample paper for dual-plane contract tests.",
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
            "keywords": ["knowledge-graph", "contracts"],
            "links": {
                "source_url": "https://openreview.net/forum?id=abc123",
                "pdf_url": None,
                "code_url": None,
                "supplementary_url": None,
            },
            "submission_status": "accepted",
        }
    )
    return payload


def _build_semantic_bundle() -> dict[str, Any]:
    return {
        "ml_entities": {
            "tasks": [_build_task_record()],
            "datasets": [_build_dataset_record()],
            "methods": [_build_method_record()],
            "architectures": [_build_architecture_record()],
            "models": [_build_model_record()],
            "source_topics": [_build_source_topic_record()],
            "work_identifiers": [_build_work_identifier_record()],
        },
        "ml_relations": [_build_relation_record()],
        "graph_projection": _build_graph_projection(),
    }


def _build_student_friendly_knowledge_pack() -> dict[str, Any]:
    semantic_bundle = _build_semantic_bundle()
    return {
        "entity_records": copy.deepcopy(semantic_bundle["ml_entities"]),
        "relation_records": copy.deepcopy(semantic_bundle["ml_relations"]),
        "graph_view": copy.deepcopy(semantic_bundle["graph_projection"]),
    }


def _build_enrich_output_v2_payload() -> dict[str, Any]:
    return {
        "run_context": {
            "pipeline_run_id": "run-2026-04-13-001",
            "config_hash": "cfg-sha256-12345",
            "git_sha": "abc1234",
            "input_snapshot_id": "snapshot-2026-04-13",
            "strict_mode": False,
        },
        "records": [_build_paper_record()],
        "module_execution_manifest": [
            {
                "module_name": "entity_extraction",
                "status": "completed",
                "processed_count": 1,
                "error_count": 0,
                "evidence_refs": ["evidence://entity-extraction/run-2026-04-13-001"],
            }
        ],
        "semantic_bundle": _build_semantic_bundle(),
    }


def _build_enrich_output_v2_payload_with_student_friendly_aliases() -> dict[str, Any]:
    payload = _build_enrich_output_v2_payload()
    payload["run_info"] = payload.pop("run_context")
    payload["module_run_summary"] = payload.pop("module_execution_manifest")
    payload.pop("semantic_bundle")
    payload["knowledge_pack"] = _build_student_friendly_knowledge_pack()
    return payload


def _build_finalize_input_v2_payload() -> dict[str, Any]:
    return {
        "run_context": {
            "pipeline_run_id": "run-2026-04-13-001",
            "config_hash": "cfg-sha256-12345",
            "git_sha": "abc1234",
            "input_snapshot_id": "snapshot-2026-04-13",
            "strict_mode": False,
        },
        "records": [_build_paper_record()],
        "promotion_metadata": {
            "promotion_gate": "PASS",
            "run_id": "run-2026-04-13-001",
            "approved_by": "quality-engineer",
            "approved_at": "2026-04-13T10:15:00Z",
            "quality_report_ref": "evidence://quality/report",
        },
        "semantic_bundle": _build_semantic_bundle(),
    }


def _build_finalize_input_v2_payload_with_student_friendly_aliases() -> dict[str, Any]:
    payload = _build_finalize_input_v2_payload()
    payload["run_info"] = payload.pop("run_context")
    payload["release_approval"] = payload.pop("promotion_metadata")
    payload.pop("semantic_bundle")
    payload["knowledge_pack"] = _build_student_friendly_knowledge_pack()
    return payload


def _build_finalize_output_v2_payload() -> dict[str, Any]:
    return {
        "run_context": {
            "pipeline_run_id": "run-2026-04-13-001",
            "config_hash": "cfg-sha256-12345",
            "git_sha": "abc1234",
            "input_snapshot_id": "snapshot-2026-04-13",
            "strict_mode": False,
        },
        "records": [_build_paper_record()],
        "registry_manifest_summary": {
            "manifest_id": "manifest-2026-04-13-001",
            "run_id": "run-2026-04-13-001",
            "record_count": 1,
            "manifest_path": "data/08_registry/manifest-2026-04-13-001.json",
            "checksum_algorithm": "sha256",
            "records_checksum": "abcdef123456",
            "generated_at": "2026-04-13T10:20:00Z",
        },
        "semantic_bundle": _build_semantic_bundle(),
    }


def _build_finalize_output_v2_payload_with_student_friendly_aliases() -> dict[str, Any]:
    payload = _build_finalize_output_v2_payload()
    payload["run_info"] = payload.pop("run_context")
    payload["release_manifest_summary"] = payload.pop("registry_manifest_summary")
    payload.pop("semantic_bundle")
    payload["knowledge_pack"] = _build_student_friendly_knowledge_pack()
    return payload


def _build_rdf_export_input_v2_payload() -> dict[str, Any]:
    return {
        "run_context": {
            "pipeline_run_id": "run-2026-04-13-001",
            "config_hash": "cfg-sha256-12345",
            "git_sha": "abc1234",
            "input_snapshot_id": "snapshot-2026-04-13",
            "strict_mode": False,
        },
        "graph_projection": _build_graph_projection(),
        "export_config": {
            "profile": "dual",
            "base_uri": "https://w3id.org/scholkg/resource/",
            "include_provenance": True,
            "strict_ontology_validation": True,
        },
        "operation_trace": {
            "semantic_bundle_ref": "mongo://records/semantic_bundle/001",
            "eligible_relation_count": 1,
            "blocked_relation_count": 0,
        },
    }


def _build_rdf_export_input_v2_payload_with_student_friendly_aliases() -> (
    dict[str, Any]
):
    payload = _build_rdf_export_input_v2_payload()
    payload["run_info"] = payload.pop("run_context")
    payload["graph_view"] = payload.pop("graph_projection")
    return payload


def test_new_dual_plane_schema_files_exist_and_are_valid_json() -> None:
    for schema_path in list(_DOMAIN_SCHEMA_PATHS.values()) + list(
        _STAGE_SCHEMA_PATHS.values()
    ):
        assert schema_path.exists(), f"Missing schema file: {schema_path}"
        payload = json.loads(schema_path.read_text(encoding="utf-8"))
        assert isinstance(payload, dict)


def test_domain_ml_entity_and_relation_payloads_validate() -> None:
    _validate_schema_instance(_DOMAIN_SCHEMA_PATHS["task"], _build_task_record())
    _validate_schema_instance(_DOMAIN_SCHEMA_PATHS["dataset"], _build_dataset_record())
    _validate_schema_instance(_DOMAIN_SCHEMA_PATHS["method"], _build_method_record())
    _validate_schema_instance(
        _DOMAIN_SCHEMA_PATHS["architecture"], _build_architecture_record()
    )
    _validate_schema_instance(_DOMAIN_SCHEMA_PATHS["model"], _build_model_record())
    _validate_schema_instance(
        _DOMAIN_SCHEMA_PATHS["source_topic"], _build_source_topic_record()
    )
    _validate_schema_instance(
        _DOMAIN_SCHEMA_PATHS["work_identifier"], _build_work_identifier_record()
    )
    _validate_schema_instance(
        _DOMAIN_SCHEMA_PATHS["ml_relation"], _build_relation_record()
    )


def test_graph_projection_payload_validates() -> None:
    _validate_schema_instance(
        _DOMAIN_SCHEMA_PATHS["graph_projection"], _build_graph_projection()
    )


def test_enrich_finalize_and_rdf_export_v2_payloads_validate() -> None:
    _validate_schema_instance(
        _STAGE_SCHEMA_PATHS["enrich_output_v2"], _build_enrich_output_v2_payload()
    )
    _validate_schema_instance(
        _STAGE_SCHEMA_PATHS["finalize_input_v2"], _build_finalize_input_v2_payload()
    )
    _validate_schema_instance(
        _STAGE_SCHEMA_PATHS["finalize_output_v2"], _build_finalize_output_v2_payload()
    )
    _validate_schema_instance(
        _STAGE_SCHEMA_PATHS["rdf_export_input_v2"], _build_rdf_export_input_v2_payload()
    )


def test_v2_boundaries_accept_payloads_with_student_friendly_aliases() -> None:
    _validate_schema_instance(
        _STAGE_SCHEMA_PATHS["enrich_output_v2"],
        _build_enrich_output_v2_payload_with_student_friendly_aliases(),
    )
    _validate_schema_instance(
        _STAGE_SCHEMA_PATHS["finalize_input_v2"],
        _build_finalize_input_v2_payload_with_student_friendly_aliases(),
    )
    _validate_schema_instance(
        _STAGE_SCHEMA_PATHS["finalize_output_v2"],
        _build_finalize_output_v2_payload_with_student_friendly_aliases(),
    )
    _validate_schema_instance(
        _STAGE_SCHEMA_PATHS["rdf_export_input_v2"],
        _build_rdf_export_input_v2_payload_with_student_friendly_aliases(),
    )


def test_enrich_output_v2_rejects_payload_with_conflicting_alias_pairs() -> None:
    payload = _build_enrich_output_v2_payload_with_student_friendly_aliases()
    payload["run_context"] = copy.deepcopy(payload["run_info"])
    payload["module_execution_manifest"] = copy.deepcopy(payload["module_run_summary"])
    payload["semantic_bundle"] = copy.deepcopy(_build_semantic_bundle())

    with pytest.raises(ValidationError):
        _validate_schema_instance(_STAGE_SCHEMA_PATHS["enrich_output_v2"], payload)


def test_enrich_output_v2_rejects_nested_knowledge_pack_alias_conflicts() -> None:
    payload = _build_enrich_output_v2_payload_with_student_friendly_aliases()
    payload["knowledge_pack"]["ml_entities"] = copy.deepcopy(
        payload["knowledge_pack"]["entity_records"]
    )
    payload["knowledge_pack"]["ml_relations"] = copy.deepcopy(
        payload["knowledge_pack"]["relation_records"]
    )
    payload["knowledge_pack"]["graph_projection"] = copy.deepcopy(
        payload["knowledge_pack"]["graph_view"]
    )

    with pytest.raises(ValidationError):
        _validate_schema_instance(_STAGE_SCHEMA_PATHS["enrich_output_v2"], payload)


def test_finalize_input_v2_rejects_payload_with_conflicting_alias_pairs() -> None:
    payload = _build_finalize_input_v2_payload_with_student_friendly_aliases()
    payload["run_context"] = copy.deepcopy(payload["run_info"])
    payload["promotion_metadata"] = copy.deepcopy(payload["release_approval"])
    payload["semantic_bundle"] = copy.deepcopy(_build_semantic_bundle())

    with pytest.raises(ValidationError):
        _validate_schema_instance(_STAGE_SCHEMA_PATHS["finalize_input_v2"], payload)


def test_finalize_output_v2_rejects_payload_with_conflicting_alias_pairs() -> None:
    payload = _build_finalize_output_v2_payload_with_student_friendly_aliases()
    payload["run_context"] = copy.deepcopy(payload["run_info"])
    payload["registry_manifest_summary"] = copy.deepcopy(
        payload["release_manifest_summary"]
    )
    payload["semantic_bundle"] = copy.deepcopy(_build_semantic_bundle())

    with pytest.raises(ValidationError):
        _validate_schema_instance(_STAGE_SCHEMA_PATHS["finalize_output_v2"], payload)


def test_rdf_export_input_v2_rejects_payload_with_conflicting_alias_pairs() -> None:
    payload = _build_rdf_export_input_v2_payload_with_student_friendly_aliases()
    payload["run_context"] = copy.deepcopy(payload["run_info"])
    payload["graph_projection"] = copy.deepcopy(payload["graph_view"])

    with pytest.raises(ValidationError):
        _validate_schema_instance(_STAGE_SCHEMA_PATHS["rdf_export_input_v2"], payload)


def test_ml_relation_rejects_invalid_predicate() -> None:
    payload = _build_relation_record()
    payload["predicate"] = "invalidPredicate"

    with pytest.raises(ValidationError):
        _validate_schema_instance(_DOMAIN_SCHEMA_PATHS["ml_relation"], payload)


def test_enrich_output_v2_rejects_invalid_module_name() -> None:
    payload = _build_enrich_output_v2_payload()
    payload["module_execution_manifest"][0]["module_name"] = "pdf_to_markdown"

    with pytest.raises(ValidationError):
        _validate_schema_instance(_STAGE_SCHEMA_PATHS["enrich_output_v2"], payload)


def test_graph_projection_edge_annotations_support_identifier_value() -> None:
    payload = _build_graph_projection()
    payload["edges"][0]["annotations"]["identifier_value"] = "10.1000/xyz"

    _validate_schema_instance(_DOMAIN_SCHEMA_PATHS["graph_projection"], payload)


def test_graph_projection_requires_nodes_array_non_empty() -> None:
    payload = _build_graph_projection()
    payload["nodes"] = []

    with pytest.raises(ValidationError):
        _validate_schema_instance(_DOMAIN_SCHEMA_PATHS["graph_projection"], payload)


def test_finalize_input_v2_allows_absent_semantic_bundle_for_gradual_rollout() -> None:
    payload = _build_finalize_input_v2_payload()
    payload_without_bundle = copy.deepcopy(payload)
    payload_without_bundle.pop("semantic_bundle")

    _validate_schema_instance(
        _STAGE_SCHEMA_PATHS["finalize_input_v2"], payload_without_bundle
    )
