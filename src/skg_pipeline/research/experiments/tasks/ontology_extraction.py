"""Ontology extraction experiment task wiring and evaluator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.response_schema import (
    OntologyExtractionResponse,
)
from skg_pipeline.research.experiments.core.evaluator import ExperimentEvaluator, MetricResult
from skg_pipeline.research.experiments.core.runner import PipelineStep, TaskExecutionPipeline
from skg_pipeline.research.experiments.prompts._ontology import _OntologyPromptWrapper


class _OntologyFallbackValidator:
    """Simple fallback validator for ontology benchmark.

    Checks that the output is valid JSON and contains ``entities`` and ``relationships`` lists.
    """

    def validate(self, content: str) -> tuple[dict | None, list[dict]]:
        """Parse JSON and check for entities and relationships lists."""
        import json

        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            return None, [{"type": "invalid_json", "msg": str(exc), "loc": []}]
        if not isinstance(payload, dict):
            return None, [{"type": "invalid_object", "msg": "Root must be a JSON object", "loc": []}]
        entities = payload.get("entities")
        relationships = payload.get("relationships")
        errors = []
        if not isinstance(entities, list):
            errors.append({"type": "missing_field", "msg": "Output must contain 'entities' list", "loc": ["entities"]})
        if not isinstance(relationships, list):
            errors.append(
                {"type": "missing_field", "msg": "Output must contain 'relationships' list", "loc": ["relationships"]}
            )
        if errors:
            return None, errors
        return payload, []

    def format_errors_for_retry(self, errors: list[dict]) -> str:
        """Format errors for fix prompt injection."""
        return "; ".join(f"{e.get('type', 'error')}@{e.get('loc', [])}" for e in errors)


@dataclass(frozen=True)
class OntologyExperimentTaskConfig:
    """Task-level wiring for ontology extraction experiments."""

    task_name: str = "ontology-extraction"
    prompt_class: type[Any] = _OntologyPromptWrapper
    response_schema: type[BaseModel] = OntologyExtractionResponse
    validator_class: type[Any] = _OntologyFallbackValidator
    evaluator_cls: type["OntologyEvaluator"] = None  # type: ignore[assignment]

    def build_evaluator(self) -> "OntologyEvaluator":
        return (self.evaluator_cls or OntologyEvaluator)()

    def build_pipeline(self, config: dict[str, Any]) -> TaskExecutionPipeline:
        del config
        return TaskExecutionPipeline(steps=[PipelineStep(name="extract", step_type="llm_call")])


class OntologyEvaluator(ExperimentEvaluator):
    """Compute ontology-extraction benchmark metrics required by spec."""

    def evaluate(
        self,
        *,
        predictions: list[dict[str, Any]],
        samples: list[dict[str, Any]],
    ) -> list[MetricResult]:
        gt_by_id = {_sample_id(item): item for item in samples}
        pred_by_id = {_sample_id(item): item for item in predictions}
        sample_ids = sorted(gt_by_id.keys())

        entity_tp = 0
        entity_fp = 0
        entity_fn = 0
        relation_tp = 0
        relation_fp = 0
        relation_fn = 0
        schema_compliant_count = 0
        retry_attempts = 0
        retry_successes = 0
        relation_total = 0
        relation_domain_range_violations = 0

        for sample_id in sample_ids:
            gt_sample = gt_by_id[sample_id]
            pred_sample = pred_by_id.get(sample_id, {})

            gt_payload = _payload(gt_sample)
            pred_payload = _payload(pred_sample)

            gt_entities = _entity_key_set(gt_payload)
            pred_entities = _entity_key_set(pred_payload)
            entity_tp += len(gt_entities & pred_entities)
            entity_fp += len(pred_entities - gt_entities)
            entity_fn += len(gt_entities - pred_entities)

            gt_relations = _relation_key_set(gt_payload)
            pred_relations = _relation_key_set(pred_payload)
            relation_tp += len(gt_relations & pred_relations)
            relation_fp += len(pred_relations - gt_relations)
            relation_fn += len(gt_relations - pred_relations)

            relation_total += len(_relationships(pred_payload))
            relation_domain_range_violations += sum(
                1 for relation in _relationships(pred_payload) if _is_domain_range_violation(relation)
            )

            schema_compliant = _is_schema_compliant(pred_sample)
            if schema_compliant:
                schema_compliant_count += 1

            attempted, succeeded = _retry_status(pred_sample, schema_compliant=schema_compliant)
            if attempted:
                retry_attempts += 1
                if succeeded:
                    retry_successes += 1

        entity_precision = _safe_divide(entity_tp, entity_tp + entity_fp)
        entity_recall = _safe_divide(entity_tp, entity_tp + entity_fn)
        relation_precision = _safe_divide(relation_tp, relation_tp + relation_fp)
        relation_recall = _safe_divide(relation_tp, relation_tp + relation_fn)
        total_samples = len(sample_ids)

        return [
            MetricResult(
                name="entity_precision",
                value=entity_precision,
                details={"tp": entity_tp, "fp": entity_fp, "fn": entity_fn},
            ),
            MetricResult(
                name="entity_recall",
                value=entity_recall,
                details={"tp": entity_tp, "fp": entity_fp, "fn": entity_fn},
            ),
            MetricResult(
                name="entity_f1",
                value=_f1(entity_precision, entity_recall),
                details={"tp": entity_tp, "fp": entity_fp, "fn": entity_fn},
            ),
            MetricResult(
                name="relation_precision",
                value=relation_precision,
                details={"tp": relation_tp, "fp": relation_fp, "fn": relation_fn},
            ),
            MetricResult(
                name="relation_recall",
                value=relation_recall,
                details={"tp": relation_tp, "fp": relation_fp, "fn": relation_fn},
            ),
            MetricResult(
                name="relation_f1",
                value=_f1(relation_precision, relation_recall),
                details={"tp": relation_tp, "fp": relation_fp, "fn": relation_fn},
            ),
            MetricResult(
                name="schema_compliance_rate",
                value=_safe_divide(schema_compliant_count, total_samples),
                details={"numerator": schema_compliant_count, "denominator": total_samples},
            ),
            MetricResult(
                name="retry_success_rate",
                value=_safe_divide(retry_successes, retry_attempts),
                details={"numerator": retry_successes, "denominator": retry_attempts},
            ),
            MetricResult(
                name="domain_range_violation_rate",
                value=_safe_divide(relation_domain_range_violations, relation_total),
                details={
                    "numerator": relation_domain_range_violations,
                    "denominator": relation_total,
                },
            ),
        ]


def _sample_id(sample: Mapping[str, Any]) -> str:
    for key in ("sample_id", "id", "paper_id"):
        value = sample.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError("Each sample must include one of: sample_id, id, paper_id.")


def _payload(sample: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("prediction", "response", "output", "ground_truth", "target"):
        value = sample.get(key)
        if isinstance(value, Mapping):
            return value
    return sample


def _entities(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    value = payload.get("entities")
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _relationships(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    value = payload.get("relationships")
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _entity_key(entity: Mapping[str, Any]) -> tuple[str, str]:
    """Extract entity identifier from production ``OntologyExtractionResponse`` format.

    Both extraction and audit steps use ``normalized_name`` as the canonical
    entity name field (per ``ontology_extraction/response_schema.py``).
    """
    entity_name = _normalize(entity.get("normalized_name", ""))
    entity_type = _normalize(entity.get("type", ""))
    return (entity_name, entity_type)


def _entity_key_set(payload: Mapping[str, Any]) -> set[tuple[str, str]]:
    return {key for key in (_entity_key(item) for item in _entities(payload)) if any(key)}


def _relation_key_set(payload: Mapping[str, Any]) -> set[tuple[str, str, str]]:
    entities = _entities(payload)
    by_id: dict[str, str] = {}
    for entity in entities:
        entity_id = entity.get("id")
        if entity_id is None:
            continue
        name = _normalize(entity.get("name") or entity.get("label") or entity.get("text"))
        if name:
            by_id[str(entity_id)] = name

    keys: set[tuple[str, str, str]] = set()
    for relation in _relationships(payload):
        subject = _resolve_relation_endpoint(
            relation,
            direct_name_key="subject_name",
            direct_obj_key="subject",
            id_key="subject_id",
            entity_name_by_id=by_id,
        )
        predicate = _normalize(relation.get("predicate") or relation.get("relation"))
        obj = _resolve_relation_endpoint(
            relation,
            direct_name_key="object_name",
            direct_obj_key="object",
            id_key="object_id",
            entity_name_by_id=by_id,
        )
        key = (subject, predicate, obj)
        if any(key):
            keys.add(key)
    return keys


def _resolve_relation_endpoint(
    relation: Mapping[str, Any],
    *,
    direct_name_key: str,
    direct_obj_key: str,
    id_key: str,
    entity_name_by_id: Mapping[str, str],
) -> str:
    direct_name = relation.get(direct_name_key)
    if isinstance(direct_name, str) and direct_name.strip():
        return _normalize(direct_name)
    embedded = relation.get(direct_obj_key)
    if isinstance(embedded, Mapping):
        return _normalize(embedded.get("name") or embedded.get("label") or embedded.get("text"))
    ref_id = relation.get(id_key)
    if ref_id is not None:
        return _normalize(entity_name_by_id.get(str(ref_id)))
    return ""


def _is_schema_compliant(sample: Mapping[str, Any]) -> bool:
    for key in ("schema_compliant", "is_schema_compliant", "validation_passed"):
        value = sample.get(key)
        if isinstance(value, bool):
            return value
    validation = sample.get("validation")
    if isinstance(validation, Mapping):
        for key in ("passed", "schema_compliant"):
            value = validation.get(key)
            if isinstance(value, bool):
                return value

    payload = _payload(sample)
    entities = payload.get("entities")
    relationships = payload.get("relationships")
    return isinstance(entities, list) and isinstance(relationships, list)


def _retry_status(sample: Mapping[str, Any], *, schema_compliant: bool) -> tuple[bool, bool]:
    retry_meta = sample.get("retry")
    if isinstance(retry_meta, Mapping):
        attempted = _coerce_bool(retry_meta.get("attempted"))
        succeeded = _coerce_bool(retry_meta.get("succeeded"))
        if attempted is not None:
            # Conservative fallback: if success is not explicitly tracked,
            # treat schema-compliant output as a successful retry.
            return attempted, schema_compliant if succeeded is None else succeeded

    retry_count = sample.get("retry_count")
    if isinstance(retry_count, int):
        return retry_count > 0, retry_count > 0 and schema_compliant
    return False, False


def _is_domain_range_violation(relation: Mapping[str, Any]) -> bool:
    # Conservative extraction: respect explicit validation flags if present.
    if relation.get("violates_domain_range") is True:
        return True
    if relation.get("domain_range_valid") is False:
        return True
    validation = relation.get("validation")
    if isinstance(validation, Mapping):
        if validation.get("violates_domain_range") is True:
            return True
        if validation.get("domain_range_valid") is False:
            return True
    return False


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _normalize(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().lower().split())


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _f1(precision: float, recall: float) -> float:
    return _safe_divide(2 * precision * recall, precision + recall)


OntologyExperimentTaskConfig.evaluator_cls = OntologyEvaluator
