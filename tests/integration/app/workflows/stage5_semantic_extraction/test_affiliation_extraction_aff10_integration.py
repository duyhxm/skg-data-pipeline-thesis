from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow import (
    AffiliationExtractionWorkflow,
)
from skg_pipeline.contracts.models.paper_blocks.affiliations import AffiliationsBlock
from skg_pipeline.infrastructure.base_clients.llm import LiteLlmAdapter
from skg_pipeline.infrastructure.base_clients.llm.port import LlmResponse, LlmUsage
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.raw_response_repository import (
    RawResponseRepository,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.prompts import (
    AffiliationExtractionPrompts,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_schema import (
    AffiliationExtractionResponse,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_validator import (
    ResponseValidator,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.worker import (
    AffiliationExtractionWorker,
)
from skg_pipeline.research.experiments.core.dataset import ExperimentDataset
from skg_pipeline.research.experiments.core.runner import ExperimentRunner
from skg_pipeline.research.experiments.tasks.affiliation_extraction import (
    AffiliationEvaluator,
)

_API_BASE = os.environ.get("SKG_LLM_API_BASE")
_API_KEY = os.environ.get("SKG_LLM_API_KEY", "dummy")
_MODEL = os.environ.get("SKG_LLM_SMOKE_MODEL", "llm.vllm.qwen3.6-27b")


def _valid_affiliation_response_json() -> str:
    return json.dumps(
        {
            "audit": {"confidence": "High", "audit_notes": "clean extraction"},
            "affiliations": {
                "1": {
                    "raw_string": "Department of CS, Example University, USA",
                    "parsed": {
                        "institution": "Example University",
                        "department": "Department of CS",
                        "laboratory": None,
                        "city": None,
                        "country": "USA",
                        "state_region": None,
                    },
                }
            },
            "authors": [
                {
                    "name": "Jane Doe",
                    "email": "jane@example.edu",
                    "affiliation_id_refs": ["1"],
                }
            ],
        }
    )


class StubLlm:
    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        model: str,
        messages: list[Any],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> LlmResponse:
        idx = len(self.calls)
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": response_format,
                "extra_body": extra_body,
            }
        )
        return LlmResponse(
            content=self._responses[idx],
            model=model,
            usage=LlmUsage(prompt_tokens=20, completion_tokens=30, total_tokens=50),
            latency_ms=42,
            finish_reason="stop",
            metadata={},
        )


class RunnerPromptAdapter:
    """Compatibility adapter for ExperimentRunner prompt interface."""

    def __init__(self) -> None:
        self._prompts = AffiliationExtractionPrompts()

    def render_extraction(
        self, *, content: str, title: str = "", metadata: dict[str, Any] | None = None
    ) -> list[Any]:
        del title, metadata
        return self._prompts.render_extraction(content=content)

    def render_fix(
        self, *, original_markdown: str, invalid_json: str, validation_errors: str
    ) -> list[Any]:
        return self._prompts.render_fix(
            original_markdown=original_markdown,
            invalid_json=invalid_json,
            validation_errors=validation_errors,
        )


@pytest.fixture
def mongodb_available() -> bool:
    try:
        import pymongo

        client = pymongo.MongoClient(
            os.environ.get("TEST_MONGODB_URI", "mongodb://localhost:27017"),
            serverSelectionTimeoutMS=2000,
        )
        client.admin.command("ping")
        client.close()
        return True
    except Exception:
        return False


@pytest.fixture
def test_mongodb(mongodb_available: bool):
    if not mongodb_available:
        pytest.skip("MongoDB not available")

    import pymongo

    database = f"test_aff10_stage5_{int(time.time())}"
    client = pymongo.MongoClient(os.environ.get("TEST_MONGODB_URI", "mongodb://localhost:27017"))
    db = client[database]
    db.create_collection("skg_papers")
    db.create_collection("raw_responses")
    db["skg_papers"].create_index("paper_id", unique=True)
    db["raw_responses"].create_index("response_id", unique=True)

    yield db

    client.drop_database(database)
    client.close()


@pytest.mark.integration
@pytest.mark.skipif(
    not _API_BASE,
    reason="SKG_LLM_API_BASE is not set; skipping affiliation extraction smoke test.",
)
def test_affiliation_extraction_smoke_real_llm() -> None:
    worker = AffiliationExtractionWorker(
        llm=LiteLlmAdapter(
            api_base=_API_BASE or "",
            api_key=_API_KEY,
            timeout_seconds=45.0,
            max_retries=1,
        ),
        model_name=_MODEL,
        max_retries=1,
        use_guided_decoding=False,
    )

    extracted_data, raw_payload = worker.extract(
        "# Authors\nJane Doe1\n\n# Affiliations\n1 Department of CS, Example University, USA"
    )

    assert raw_payload["model"]
    assert raw_payload["validation_passed"] is True
    assert "extraction_audit" in extracted_data
    assert "extracted_affiliations" in extracted_data
    assert "extracted_authors" in extracted_data


@pytest.mark.integration
def test_affiliation_experiment_e2e_mock_llm_load_run_evaluate_report(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "samples.jsonl").write_text(
        json.dumps(
            {
                "sample_id": "s1",
                "content": "# Header\\nJane Doe\\nExample University, USA",
                "metadata": {"ground_truth": json.loads(_valid_affiliation_response_json())},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    dataset = ExperimentDataset.from_directory(dataset_dir, task_name="affiliation-extraction")
    llm = StubLlm([_valid_affiliation_response_json()])
    runner = ExperimentRunner(
        llm=llm,
        model_name="qwen3.6-27b",
        prompts=RunnerPromptAdapter(),
        validator=ResponseValidator(),
        mapper=lambda parsed: {
            "extraction_audit": parsed.model_dump(mode="json")["audit"],
            "extracted_affiliations": parsed.model_dump(mode="json")["affiliations"],
            "extracted_authors": parsed.model_dump(mode="json")["authors"],
        },
        max_retries=1,
        use_guided_decoding=False,
        guided_schema=AffiliationExtractionResponse.model_json_schema(),
    )
    executions = runner.run(list(dataset.samples))

    predictions = []
    samples = []
    for execution, sample in zip(executions, dataset.samples, strict=True):
        prediction_payload = {
            "audit": execution.extracted_data["extraction_audit"],
            "affiliations": execution.extracted_data["extracted_affiliations"],
            "authors": execution.extracted_data["extracted_authors"],
        }
        predictions.append(
            {
                "sample_id": execution.sample_id,
                "prediction": prediction_payload,
                "schema_compliant": execution.raw_payload["validation_passed"],
                "retry": {
                    "attempted": execution.raw_payload["retry_count"] > 0,
                    "succeeded": execution.raw_payload["retry_count"] > 0,
                },
            }
        )
        samples.append(
            {
                "sample_id": sample.sample_id,
                "ground_truth": sample.metadata["ground_truth"],
            }
        )

    metrics = AffiliationEvaluator().evaluate(predictions=predictions, samples=samples)
    assert metrics
    assert {metric.name for metric in metrics} >= {
        "institution_exact_match",
        "country_exact_match",
        "field_level_macro_f1",
        "author_affiliation_link_accuracy",
        "schema_compliance_rate",
        "retry_success_rate",
    }

    report_path = tmp_path / "affiliation-extraction-report.md"
    lines = ["# Affiliation Extraction Report", ""]
    lines.extend(f"- {metric.name}: {metric.value:.4f}" for metric in metrics)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert report_path.exists()
    assert "institution_exact_match" in report_path.read_text(encoding="utf-8")


@pytest.mark.integration
def test_affiliation_workflow_integration_query_extract_patch_and_persist_raw_response(
    test_mongodb,
) -> None:
    paper_repo = PaperRepository(collection=test_mongodb["skg_papers"])
    raw_repo = RawResponseRepository(collection=test_mongodb["raw_responses"])

    paper_id = "a" * 64
    paper_repo.collection.insert_one(
        {
            "paper_id": paper_id,
            "audit": {"job_id": "job_aff10"},
            "governance": {"state": "ARTIFACTS_READY"},
            "artifacts": {
                "markdown": {
                    "storage_location": "gdrive://folder/paper.md",
                    "metadata": {"parsed_parts": {"p1": "# Header\nJane Doe\nExample University, USA"}},
                }
            },
            "affiliations": {"extracted_affiliations": {}},
        }
    )

    runtime_config = MagicMock()
    runtime_config.stages.semantic.affiliation_extraction.model_dump.return_value = {
        "model_name": "qwen3.6-27b",
        "max_retries": 1,
        "use_guided_decoding": False,
        "batch_size": 10,
    }
    storage = MagicMock()
    storage.download_text.return_value = "# Header\nJane Doe\nExample University, USA"
    llm = StubLlm([_valid_affiliation_response_json()])

    workflow = AffiliationExtractionWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        llm=llm,
        storage=storage,
    )

    result = workflow.execute(job_id="job_aff10", run_id="run_aff10", config={})
    assert result["processed_count"] == 1
    assert result["failed_count"] == 0

    saved_paper = paper_repo.get_paper(paper_id)
    assert saved_paper is not None
    assert "affiliations" in saved_paper
    mapped_affiliations = AffiliationsBlock.model_validate(saved_paper["affiliations"])
    assert mapped_affiliations.extraction_audit is not None
    assert mapped_affiliations.extraction_audit.confidence.value == "High"
    assert mapped_affiliations.extracted_affiliations["1"].parsed.institution == "Example University"
    assert mapped_affiliations.extracted_authors[0].name == "Jane Doe"
    assert mapped_affiliations.raw_references["affiliation_extraction"]

    raw_doc_id = mapped_affiliations.raw_references["affiliation_extraction"]
    raw_doc = raw_repo.collection.find_one({"response_id": raw_doc_id})
    assert raw_doc is not None
    assert raw_doc["source_type"] == "llm"
    assert raw_doc["is_success"] is True

