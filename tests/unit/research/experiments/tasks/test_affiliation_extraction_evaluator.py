from __future__ import annotations

import pytest

from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_schema import (
    AffiliationExtractionResponse,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_validator import (
    ResponseValidator,
)
from skg_pipeline.research.experiments.prompts._affiliation import _AffiliationPromptWrapper
from skg_pipeline.research.experiments.tasks.affiliation_extraction import (
    AffiliationEvaluator,
    AffiliationExperimentTaskConfig,
)


def test_affiliation_evaluator_computes_all_eight_metrics() -> None:
    evaluator = AffiliationEvaluator()

    ground_truths = [
        {
            "sample_id": "s1",
            "ground_truth": {
                "audit": {"confidence": "High", "audit_notes": None},
                "affiliations": {
                    "1": {
                        "raw_string": "MIT, Cambridge, USA",
                        "parsed": {
                            "institution": "Massachusetts Institute of Technology",
                            "department": None,
                            "laboratory": None,
                            "city": "Cambridge",
                            "country": "United States",
                            "state_region": None,
                        },
                    }
                },
                "authors": [
                    {
                        "name": "Alice Doe",
                        "email": "alice@mit.edu",
                        "affiliation_id_refs": ["1"],
                    }
                ],
            },
        },
        {
            "sample_id": "s2",
            "ground_truth": {
                "audit": {"confidence": "High", "audit_notes": None},
                "affiliations": {
                    "1": {
                        "raw_string": "University of Oxford, UK",
                        "parsed": {
                            "institution": "University of Oxford",
                            "department": None,
                            "laboratory": None,
                            "city": "Oxford",
                            "country": "United Kingdom",
                            "state_region": None,
                        },
                    }
                },
                "authors": [
                    {"name": "Bob Roe", "email": None, "affiliation_id_refs": ["1"]},
                ],
            },
        },
    ]

    predictions = [
        {
            "sample_id": "s1",
            "prediction": {
                "audit": {"confidence": "High", "audit_notes": None},
                "affiliations": {
                    "1": {
                        "raw_string": "MIT, Cambridge, USA",
                        "parsed": {
                            "institution": "Massachusetts Institute of Technology",
                            "department": None,
                            "laboratory": None,
                            "city": "Cambridge",
                            "country": "United States",
                            "state_region": None,
                        },
                    }
                },
                "authors": [
                    {
                        "name": "Alice Doe",
                        "email": "alice@mit.edu",
                        "affiliation_id_refs": ["1"],
                    }
                ],
            },
            "schema_compliant": True,
            "retry": {"attempted": False, "succeeded": False},
        },
        {
            "sample_id": "s2",
            "prediction": {
                "audit": {"confidence": "Medium", "audit_notes": "fixed by retry"},
                "affiliations": {
                    "1": {
                        "raw_string": "University Oxford, UK",
                        "parsed": {
                            "institution": "University Oxford",
                            "department": None,
                            "laboratory": None,
                            "city": "Oxford",
                            "country": "UK",
                            "state_region": None,
                        },
                    }
                },
                "authors": [
                    {"name": "Bob Roe", "email": None, "affiliation_id_refs": []},
                ],
            },
            "schema_compliant": False,
            "retry": {"attempted": True, "succeeded": True},
        },
    ]

    metric_results = evaluator.evaluate(predictions=predictions, samples=ground_truths)
    metrics = {metric.name: metric for metric in metric_results}

    assert metrics["institution_exact_match"].value == pytest.approx(0.5)
    assert metrics["country_exact_match"].value == pytest.approx(0.5)
    assert metrics["field_level_macro_f1"].value == pytest.approx(5.0 / 6.0)
    assert metrics["fuzzy_institution_match"].value == pytest.approx(1.0)
    assert metrics["author_affiliation_link_accuracy"].value == pytest.approx(0.5)
    assert metrics["schema_compliance_rate"].value == pytest.approx(0.5)
    assert metrics["retry_success_rate"].value == pytest.approx(1.0)
    assert metrics["extraction_success_rate"].value == pytest.approx(1.0)

    assert metrics["institution_exact_match"].details["numerator"] == 1
    assert metrics["extraction_success_rate"].details == {
        "numerator": 2,
        "denominator": 2,
    }


def test_affiliation_evaluator_extraction_success_rate_empty() -> None:
    """AF3 = 0.0 when all predictions have empty output."""
    evaluator = AffiliationEvaluator()

    ground_truths = [
        {
            "sample_id": "s1",
            "ground_truth": {"affiliations": {}, "authors": []},
        },
        {
            "sample_id": "s2",
            "ground_truth": {"affiliations": {}, "authors": []},
        },
    ]
    predictions = [
        {
            "sample_id": "s1",
            "prediction": {"affiliations": {}, "authors": []},
            "schema_compliant": True,
            "retry": {"attempted": False, "succeeded": False},
        },
        {
            "sample_id": "s2",
            "prediction": {"affiliations": {}, "authors": []},
            "schema_compliant": False,
            "retry": {"attempted": True, "succeeded": True},
        },
    ]

    metric_results = evaluator.evaluate(predictions=predictions, samples=ground_truths)
    metrics = {metric.name: metric for metric in metric_results}

    # AF3 = 0.0 because all predictions produced empty output
    assert metrics["extraction_success_rate"].value == pytest.approx(0.0)
    assert metrics["extraction_success_rate"].details == {
        "numerator": 0,
        "denominator": 2,
    }


def test_affiliation_task_config_wires_fields_and_evaluator() -> None:
    config = AffiliationExperimentTaskConfig()

    assert config.task_name == "affiliation-extraction"
    assert config.prompt_class is _AffiliationPromptWrapper
    assert config.response_schema is AffiliationExtractionResponse
    assert config.validator_class is ResponseValidator
    assert isinstance(config.prompt_class(), _AffiliationPromptWrapper)
    assert isinstance(config.validator_class(), ResponseValidator)
    assert isinstance(config.build_evaluator(), AffiliationEvaluator)
