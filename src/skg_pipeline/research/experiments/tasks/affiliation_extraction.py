"""Affiliation extraction experiment task wiring and evaluator."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from rapidfuzz import fuzz

from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_schema import (
    AffiliationExtractionResponse,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_validator import (
    ResponseValidator,
)
from skg_pipeline.research.experiments.core.evaluator import ExperimentEvaluator, MetricResult
from skg_pipeline.research.experiments.core.runner import PipelineStep, TaskExecutionPipeline
from skg_pipeline.research.experiments.prompts._affiliation import _AffiliationPromptWrapper

_PARSED_FIELDS = (
    "institution",
    "department",
    "laboratory",
    "city",
    "country",
    "state_region",
)
_FUZZY_INSTITUTION_THRESHOLD = 85.0


@dataclass(frozen=True)
class AffiliationExperimentTaskConfig:
    """Task-level wiring for affiliation extraction experiments."""

    task_name: str = "affiliation-extraction"
    prompt_class: type[Any] = _AffiliationPromptWrapper
    response_schema: type[AffiliationExtractionResponse] = AffiliationExtractionResponse
    validator_class: type[Any] = ResponseValidator
    evaluator_cls: type["AffiliationEvaluator"] = None  # type: ignore[assignment]

    def build_evaluator(self) -> "AffiliationEvaluator":
        return (self.evaluator_cls or AffiliationEvaluator)()

    def build_pipeline(self, config: dict[str, Any]) -> TaskExecutionPipeline:
        enable_fix = int(config.get("max_retries", 1)) > 0
        enable_audit = bool(config.get("enable_audit", True))
        return TaskExecutionPipeline(
            steps=[
                PipelineStep(name="extract", step_type="llm_call"),
                PipelineStep(name="validate", step_type="validation"),
                PipelineStep(name="fix", step_type="repair", when=lambda _ctx: enable_fix),
                PipelineStep(name="audit", step_type="postprocess", when=lambda _ctx: enable_audit),
            ]
        )


class AffiliationEvaluator(ExperimentEvaluator):
    """Compute affiliation-extraction experiment metrics."""

    def evaluate(
        self,
        *,
        predictions: list[dict[str, Any]],
        samples: list[dict[str, Any]],
    ) -> list[MetricResult]:
        gt_by_id = {_sample_id(item): item for item in samples}
        pred_by_id = {_sample_id(item): item for item in predictions}

        sample_ids = sorted(gt_by_id.keys())
        affiliation_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        author_pairs: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []

        valid_count = 0
        retry_total = 0
        retry_fixed = 0

        for sample_id in sample_ids:
            gt_sample = gt_by_id[sample_id]
            pred_sample = pred_by_id.get(sample_id, {})

            gt_affiliations = _extract_affiliations(gt_sample)
            pred_affiliations = _extract_affiliations(pred_sample)
            # Match GT affiliations to predictions by sequential order
            # (GT uses "aff_001" but LLM outputs "1", "2", ...)
            gt_keys = sorted(gt_affiliations.keys())
            pred_keys = sorted(
                pred_affiliations.keys(),
                key=lambda x: int(x) if isinstance(x, str) and x.isdigit() else str(x),
            )
            for gt_key, pred_key in zip(gt_keys, pred_keys):
                affiliation_pairs.append((pred_affiliations.get(pred_key, {}), gt_affiliations[gt_key]))
            # Extra GT affiliations with no pred match → compare against empty
            for gt_key in gt_keys[len(pred_keys):]:
                affiliation_pairs.append(({}, gt_affiliations[gt_key]))

            # Translate GT affiliation IDs to prediction IDs for link matching
            # (GT uses "aff_001" but LLM outputs "1", "2", ...)
            id_map = dict(zip(gt_keys, pred_keys))
            gt_authors = _extract_authors(gt_sample)
            if id_map:
                translated_gt = []
                for author in gt_authors:
                    author = dict(author)  # mutable copy
                    refs = author.get("affiliation_id_refs", [])
                    author["affiliation_id_refs"] = [id_map.get(ref, ref) for ref in refs]
                    translated_gt.append(author)
                gt_authors = translated_gt

            author_pairs.append((_extract_authors(pred_sample), gt_authors))

            if _is_schema_compliant(pred_sample):
                valid_count += 1

            had_retry, retry_succeeded = _retry_status(pred_sample)
            if had_retry:
                retry_total += 1
                if retry_succeeded:
                    retry_fixed += 1

        institution_correct = 0
        country_correct = 0
        fuzzy_correct = 0
        fuzzy_total = 0

        for pred_aff, gt_aff in affiliation_pairs:
            pred_parsed = _parsed_fields(pred_aff)
            gt_parsed = _parsed_fields(gt_aff)

            pred_inst = _normalize(pred_parsed.get("institution"))
            gt_inst = _normalize(gt_parsed.get("institution"))
            if pred_inst == gt_inst:
                institution_correct += 1
            if gt_inst:
                fuzzy_total += 1
                if fuzz.token_sort_ratio(pred_inst, gt_inst) >= _FUZZY_INSTITUTION_THRESHOLD:
                    fuzzy_correct += 1

            pred_country = _normalize(pred_parsed.get("country"))
            gt_country = _normalize(gt_parsed.get("country"))
            if pred_country == gt_country:
                country_correct += 1

        total_affiliations = len(affiliation_pairs)
        link_correct, total_links = self._author_affiliation_accuracy(author_pairs)
        macro_f1, field_details = self._field_macro_f1(affiliation_pairs)

        # AF3: extraction_success_rate
        successful_extractions = 0
        for sample_id in sample_ids:
            pred_sample = pred_by_id.get(sample_id, {})
            pred_payload = _payload(pred_sample)
            authors = pred_payload.get("authors", [])
            affiliations = pred_payload.get("affiliations", {})
            if (isinstance(authors, list) and len(authors) > 0) or (
                isinstance(affiliations, dict) and len(affiliations) > 0
            ):
                successful_extractions += 1

        extraction_success_rate = _safe_divide(successful_extractions, len(sample_ids))

        return [
            MetricResult(
                name="institution_exact_match",
                value=_safe_divide(institution_correct, total_affiliations),
                details={"numerator": institution_correct, "denominator": total_affiliations},
            ),
            MetricResult(
                name="country_exact_match",
                value=_safe_divide(country_correct, total_affiliations),
                details={"numerator": country_correct, "denominator": total_affiliations},
            ),
            MetricResult(
                name="field_level_macro_f1",
                value=macro_f1,
                details=field_details,
            ),
            MetricResult(
                name="fuzzy_institution_match",
                value=_safe_divide(fuzzy_correct, fuzzy_total),
                details={
                    "numerator": fuzzy_correct,
                    "denominator": fuzzy_total,
                    "threshold": _FUZZY_INSTITUTION_THRESHOLD / 100.0,
                },
            ),
            MetricResult(
                name="author_affiliation_link_accuracy",
                value=_safe_divide(link_correct, total_links),
                details={"numerator": link_correct, "denominator": total_links},
            ),
            MetricResult(
                name="schema_compliance_rate",
                value=_safe_divide(valid_count, len(sample_ids)),
                details={"numerator": valid_count, "denominator": len(sample_ids)},
            ),
            MetricResult(
                name="retry_success_rate",
                value=_safe_divide(retry_fixed, retry_total),
                details={"numerator": retry_fixed, "denominator": retry_total},
            ),
            MetricResult(
                name="extraction_success_rate",
                value=extraction_success_rate,
                details={"numerator": successful_extractions, "denominator": len(sample_ids)},
            ),
        ]

    def _field_macro_f1(
        self,
        affiliation_pairs: Iterable[tuple[dict[str, Any], dict[str, Any]]],
    ) -> tuple[float, dict[str, Any]]:
        pairs = list(affiliation_pairs)
        field_scores: dict[str, float] = {}

        for field_name in _PARSED_FIELDS:
            pred_values: set[tuple[int, str]] = set()
            gt_values: set[tuple[int, str]] = set()
            for idx, (pred_aff, gt_aff) in enumerate(pairs):
                pred_value = _normalize(_parsed_fields(pred_aff).get(field_name))
                gt_value = _normalize(_parsed_fields(gt_aff).get(field_name))
                if pred_value:
                    pred_values.add((idx, pred_value))
                if gt_value:
                    gt_values.add((idx, gt_value))

            if not pred_values and not gt_values:
                field_scores[field_name] = 1.0
                continue

            tp = len(pred_values & gt_values)
            fp = len(pred_values - gt_values)
            fn = len(gt_values - pred_values)
            precision = _safe_divide(tp, tp + fp)
            recall = _safe_divide(tp, tp + fn)
            field_scores[field_name] = _safe_divide(2 * precision * recall, precision + recall)

        macro = sum(field_scores.values()) / len(_PARSED_FIELDS) if _PARSED_FIELDS else 0.0
        return macro, {"per_field_f1": field_scores}

    def _author_affiliation_accuracy(
        self,
        author_pairs: Iterable[tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    ) -> tuple[int, int]:
        """Compute author-affiliation link accuracy.

        GT affiliation IDs are pre-translated to prediction IDs before
        this method is called (via ``id_map`` in ``evaluate()``), so
        ``aff_001`` → ``1`` matching works correctly.
        """
        correct_links = 0
        total_links = 0

        for pred_authors, gt_authors in author_pairs:
            pred_index = {
                _normalize(author.get("name")): {
                    _normalize(ref) for ref in _coerce_list(author.get("affiliation_id_refs"))
                }
                for author in pred_authors
            }
            for gt_author in gt_authors:
                gt_name = _normalize(gt_author.get("name"))
                gt_refs = [_normalize(ref) for ref in _coerce_list(gt_author.get("affiliation_id_refs"))]
                predicted_refs = pred_index.get(gt_name, set())
                for gt_ref in gt_refs:
                    if not gt_ref:
                        continue
                    total_links += 1
                    if gt_ref in predicted_refs:
                        correct_links += 1
        return correct_links, total_links


def _sample_id(sample: Mapping[str, Any]) -> str:
    for key in ("sample_id", "id", "paper_id"):
        value = sample.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError("Each sample must include one of: sample_id, id, paper_id.")


def _extract_affiliations(sample: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    payload = _payload(sample)
    affiliations = payload.get("affiliations")
    if isinstance(affiliations, dict):
        return {str(key): value for key, value in affiliations.items() if isinstance(value, Mapping)}
    return {}


def _extract_authors(sample: Mapping[str, Any]) -> list[dict[str, Any]]:
    payload = _payload(sample)
    authors = payload.get("authors")
    if not isinstance(authors, list):
        return []
    return [author for author in authors if isinstance(author, Mapping)]


def _payload(sample: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("prediction", "response", "output", "ground_truth", "target"):
        value = sample.get(key)
        if isinstance(value, Mapping):
            return value
    return sample


def _parsed_fields(affiliation: Mapping[str, Any]) -> Mapping[str, Any]:
    parsed = affiliation.get("parsed")
    if isinstance(parsed, Mapping):
        return parsed
    return {}


def _is_schema_compliant(sample: Mapping[str, Any]) -> bool:
    for key in ("schema_compliant", "is_schema_compliant", "validation_passed"):
        value = sample.get(key)
        if isinstance(value, bool):
            return value

    validation = sample.get("validation")
    if isinstance(validation, Mapping):
        for key in ("passed", "initial_passed", "schema_compliant"):
            value = validation.get(key)
            if isinstance(value, bool):
                return value

    try:
        AffiliationExtractionResponse.model_validate(_payload(sample))
    except Exception:  # pragma: no cover - best-effort fallback
        return False
    return True


def _retry_status(sample: Mapping[str, Any]) -> tuple[bool, bool]:
    retry_meta = sample.get("retry")
    if isinstance(retry_meta, Mapping):
        attempted = _coerce_bool(retry_meta.get("attempted"))
        succeeded = _coerce_bool(retry_meta.get("succeeded"))
        if attempted is not None:
            return attempted, bool(succeeded)

    attempted = _coerce_bool(sample.get("had_retry"))
    succeeded = _coerce_bool(sample.get("retry_succeeded"))
    if attempted is not None:
        return attempted, bool(succeeded)

    attempts_count = sample.get("retry_count")
    if isinstance(attempts_count, int):
        return attempts_count > 0, attempts_count > 0

    return False, False


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _coerce_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _normalize(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    return " ".join(text.split())


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


AffiliationExperimentTaskConfig.evaluator_cls = AffiliationEvaluator
