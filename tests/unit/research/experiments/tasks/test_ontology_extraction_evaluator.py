from __future__ import annotations

import pytest

from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.response_schema import (
    OntologyExtractionResponse,
)
from skg_pipeline.research.experiments.prompts._ontology import _OntologyPromptWrapper
from skg_pipeline.research.experiments.tasks.ontology_extraction import (
    OntologyEvaluator,
    OntologyExperimentTaskConfig,
    _OntologyFallbackValidator,
)


def test_ontology_evaluator_computes_required_metrics() -> None:
    evaluator = OntologyEvaluator()
    ground_truths = [
        {
            "sample_id": "s1",
            "ground_truth": {
                "entities": [
                    {"id": "e1", "name": "Adam", "type": "Person"},
                    {"id": "e2", "name": "Acme", "type": "Organization"},
                ],
                "relationships": [{"subject_id": "e1", "predicate": "works_at", "object_id": "e2"}],
            },
        },
        {
            "sample_id": "s2",
            "ground_truth": {
                "entities": [{"id": "e3", "name": "GraphBERT", "type": "Method"}],
                "relationships": [],
            },
        },
    ]
    predictions = [
        {
            "sample_id": "s1",
            "prediction": {
                "entities": [
                    {"id": "e1", "name": "Adam", "type": "Person"},
                    {"id": "e2", "name": "Acme", "type": "Organization"},
                    {"id": "eX", "name": "Noise", "type": "Dataset"},
                ],
                "relationships": [
                    {"subject_name": "Adam", "predicate": "works_at", "object_name": "Acme"},
                    {
                        "subject_name": "Adam",
                        "predicate": "uses",
                        "object_name": "Noise",
                        "violates_domain_range": True,
                    },
                ],
            },
            "schema_compliant": True,
            "retry": {"attempted": True, "succeeded": True},
        },
        {
            "sample_id": "s2",
            "prediction": {
                "entities": [{"id": "e3", "name": "GraphBERT", "type": "Method"}],
                "relationships": [],
            },
            "schema_compliant": False,
            "retry": {"attempted": False, "succeeded": False},
        },
    ]

    metrics = {item.name: item for item in evaluator.evaluate(predictions=predictions, samples=ground_truths)}
    assert metrics["entity_precision"].value == pytest.approx(0.75)
    assert metrics["entity_recall"].value == pytest.approx(1.0)
    assert metrics["entity_f1"].value == pytest.approx(0.857142857, rel=1e-6)
    assert metrics["relation_precision"].value == pytest.approx(0.5)
    assert metrics["relation_recall"].value == pytest.approx(1.0)
    assert metrics["relation_f1"].value == pytest.approx(2.0 / 3.0)
    assert metrics["schema_compliance_rate"].value == pytest.approx(0.5)
    assert metrics["retry_success_rate"].value == pytest.approx(1.0)
    assert metrics["domain_range_violation_rate"].value == pytest.approx(0.5)


def test_ontology_task_config_wires_paths_and_evaluator() -> None:
    config = OntologyExperimentTaskConfig()
    assert config.task_name == "ontology-extraction"
    assert config.prompt_class is _OntologyPromptWrapper
    assert config.response_schema is OntologyExtractionResponse
    assert config.validator_class is _OntologyFallbackValidator
    assert isinstance(config.build_evaluator(), OntologyEvaluator)


def test_ontology_task_config_pipeline_has_single_extract_step() -> None:
    config = OntologyExperimentTaskConfig()
    pipeline = config.build_pipeline({})
    assert [step.name for step in pipeline.steps] == ["extract"]
    assert [step.step_type for step in pipeline.steps] == ["llm_call"]
