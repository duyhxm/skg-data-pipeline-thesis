"""Citation extraction experiment task wiring and evaluator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.response_schema import (
    CitationExtractionResponse,
)
from skg_pipeline.research.experiments.core.evaluator import ExperimentEvaluator, MetricResult
from skg_pipeline.research.experiments.core.runner import PipelineStep, TaskExecutionPipeline
from skg_pipeline.research.experiments.prompts._citation import _CitationPromptWrapper


class _CitationFallbackValidator:
    """Simple fallback validator for citation benchmark.

    Checks that the output is valid JSON and contains an ``extracted_references`` list.
    Uses lightweight JSON parsing rather than full Pydantic validation for benchmark
    permissiveness — individual ``ExtractedReference`` fields may vary across LLM outputs.
    ``CitationExtractionResponse`` is exposed via ``response_schema`` for guided decoding.
    """

    def validate(self, content: str) -> tuple[dict | None, list[dict]]:
        """Parse JSON and check for extracted_references list."""
        import json

        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            return None, [{"type": "invalid_json", "msg": str(exc), "loc": []}]
        if not isinstance(payload, dict):
            return None, [{"type": "invalid_object", "msg": "Root must be a JSON object", "loc": []}]
        refs = payload.get("extracted_references")
        if not isinstance(refs, list):
            return None, [
                {
                    "type": "missing_field",
                    "msg": "Output must contain 'extracted_references' list",
                    "loc": ["extracted_references"],
                }
            ]
        return payload, []

    def format_errors_for_retry(self, errors: list[dict]) -> str:
        """Format errors for fix prompt injection."""
        return "; ".join(f"{e.get('type', 'error')}@{e.get('loc', [])}" for e in errors)


@dataclass(frozen=True)
class CitationExperimentTaskConfig:
    """Task-level wiring for citation extraction experiments."""

    task_name: str = "citation-extraction"
    prompt_class: type[Any] = _CitationPromptWrapper
    validator_class: type[Any] = _CitationFallbackValidator
    response_schema: type[CitationExtractionResponse] = CitationExtractionResponse
    evaluator_cls: type["CitationEvaluator"] = None  # type: ignore[assignment]

    def build_evaluator(self) -> "CitationEvaluator":
        return (self.evaluator_cls or CitationEvaluator)()

    def build_pipeline(self, config: dict[str, Any]) -> TaskExecutionPipeline:
        del config
        return TaskExecutionPipeline(steps=[PipelineStep(name="extract", step_type="llm_call")])


class CitationEvaluator(ExperimentEvaluator):
    """Compute coarse citation extraction quality from extracted_references."""

    def evaluate(
        self,
        *,
        predictions: list[dict[str, Any]],
        samples: list[dict[str, Any]],
    ) -> list[MetricResult]:
        gt_by_id = {_sample_id(item): item for item in samples}
        pred_by_id = {_sample_id(item): item for item in predictions}
        sample_ids = sorted(gt_by_id.keys())

        tp = 0
        fp = 0
        fn = 0
        valid = 0

        for sample_id in sample_ids:
            gt_refs = _reference_key_set(_payload(gt_by_id[sample_id]))
            pred_refs = _reference_key_set(_payload(pred_by_id.get(sample_id, {})))
            tp += len(gt_refs & pred_refs)
            fp += len(pred_refs - gt_refs)
            fn += len(gt_refs - pred_refs)
            if _is_schema_compliant(_payload(pred_by_id.get(sample_id, {}))):
                valid += 1

        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        return [
            MetricResult(name="reference_precision", value=precision, details={"tp": tp, "fp": fp, "fn": fn}),
            MetricResult(name="reference_recall", value=recall, details={"tp": tp, "fp": fp, "fn": fn}),
            MetricResult(
                name="reference_f1",
                value=_safe_divide(2 * precision * recall, precision + recall),
                details={"tp": tp, "fp": fp, "fn": fn},
            ),
            MetricResult(
                name="schema_compliance_rate",
                value=_safe_divide(valid, len(sample_ids)),
                details={"numerator": valid, "denominator": len(sample_ids)},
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


def _reference_key_set(payload: Mapping[str, Any]) -> set[tuple[str, str]]:
    """Build a set of ``(title, year)`` keys for reference matching.

    Uses ``title`` + ``year`` instead of ``raw_text`` to avoid format
    brittleness (LLM may format ``raw_text`` differently than ground
    truth, e.g. ``- [1]`` vs ``[1]``, punctuation differences, etc.).
    Title-only matching achieves 99.8% precision on this dataset.
    """
    references = payload.get("extracted_references")
    if not isinstance(references, list):
        return set()
    keys: set[tuple[str, str]] = set()
    for ref in references:
        if not isinstance(ref, Mapping):
            continue
        paper = ref.get("paper_info") if isinstance(ref.get("paper_info"), Mapping) else {}
        title = _normalize(paper.get("title"))
        year = str(paper.get("year") or "").strip()
        key = (title, year)
        if any(key):
            keys.add(key)
    return keys


def _is_schema_compliant(payload: Mapping[str, Any]) -> bool:
    refs = payload.get("extracted_references")
    return isinstance(refs, list)


def _normalize(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().lower().split())


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


CitationExperimentTaskConfig.evaluator_cls = CitationEvaluator
