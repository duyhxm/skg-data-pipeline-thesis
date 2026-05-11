"""Unit tests for the ontology extraction worker.

Covers (per design spec §11.1):
  10. Worker happy path — orchestrator.run() populates ctx.extracted_data →
      worker.extract() returns (data, outcome) with outcome["status"] == "ok"
  11. Worker failure path — orchestrator steps fail →
      worker.extract() returns outcome["status"] == "failed" + error_code
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.orchestrator import (
    OntologyOrchestrationContext,
    StepResult,
)
from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.worker import (
    OntologyExtractionWorker,
)


# ===================================================================
# Helpers
# ===================================================================


def make_worker(**overrides: Any) -> OntologyExtractionWorker:
    """Build a worker with default config for test use.

    The ``llm`` parameter defaults to a MagicMock; callers can override it
    but typically the orchestrator is mocked at the module level so the
    real LLM is never called.
    """
    defaults: dict[str, Any] = {
        "llm": MagicMock(),
        "model_name": "test-model",
        "use_guided_decoding": False,
        "enable_thinking": False,
        "enable_audit": True,
        "max_retries": 1,
        "max_attempts": 3,
    }
    defaults.update(overrides)
    return OntologyExtractionWorker(**defaults)


class MockOrchestrator:
    """Fake orchestrator that mutates *ctx* to simulate a run outcome.

    Usage::

        mock = MockOrchestrator.success(ctx)     # or .failure(ctx)
        orchestrator.run(ctx)                     # mutates ctx in place
    """

    @staticmethod
    def success(ctx: OntologyOrchestrationContext) -> None:
        """Simulate a successful extraction."""
        ctx.step_results = {
            "llm_extract": StepResult(status="succeeded"),
            "llm_audit": StepResult(status="succeeded"),
            "parse_kg": StepResult(status="succeeded"),
            "validate_structure": StepResult(status="succeeded"),
            "map_to_contracts": StepResult(status="succeeded"),
        }
        ctx.extracted_data = {
            "entities": [
                {
                    "local_id": "e1",
                    "type": "Model",
                    "normalized_name": "BERT",
                    "paper_relation": "proposes",
                    "raw_text_evidence": "BERT model",
                },
            ],
            "relationships": [
                {
                    "subject_id": "e1",
                    "predicate": "isTrainedOn",
                    "object_id": "e2",
                    "raw_text_evidence": "trained on",
                },
            ],
        }
        ctx.entity_count = 1
        ctx.relationship_count = 1
        ctx.llm_extract_response = {
            "content": '{"entities": [], "relationships": []}',
            "model": "test-model",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            "finish_reason": "stop",
        }
        ctx.llm_audit_responses = [
            {
                "content": '{"corrected_kg": {"entities": [], "relationships": []}}',
                "model": "test-model",
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
                "finish_reason": "stop",
            },
        ]

    @staticmethod
    def failure(ctx: OntologyOrchestrationContext) -> None:
        """Simulate a failed extraction."""
        ctx.step_results = {
            "llm_extract": StepResult(status="succeeded"),
            "llm_audit": StepResult(
                status="failed",
                error_class="StructureValidationError",
                error_code="AUDIT_JSON_UNPARSEABLE",
                error_message="LLM response is not valid JSON",
            ),
            "parse_kg": StepResult(status="skipped"),
            "validate_structure": StepResult(status="skipped"),
            "map_to_contracts": StepResult(status="skipped"),
        }
        ctx.extracted_data = None
        ctx.entity_count = 0
        ctx.relationship_count = 0
        ctx.llm_extract_response = None
        ctx.llm_audit_responses = []


# ===================================================================
# §1  Worker happy path  (Test 10)
# ===================================================================


class TestWorkerHappyPath:
    """Worker succeeds when orchestrator completes all steps."""

    def test_returns_data_and_ok_outcome(self) -> None:
        """Worker.extract() returns (data, outcome) with status='ok'."""
        worker = make_worker()

        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.worker"
            ".build_ontology_orchestrator"
        ) as mock_builder:
            mock_orc = MagicMock()
            mock_orc.run.side_effect = MockOrchestrator.success
            mock_builder.return_value = mock_orc

            data, outcome = worker.extract(
                title="Test Paper",
                source_text="Abstract content here",
                paper_id="paper-001",
                run_id="run-001",
            )

        assert outcome["status"] == "ok"
        assert data is not None
        assert len(data["entities"]) == 1
        assert data["entities"][0]["local_id"] == "e1"
        assert len(data["relationships"]) == 1

    def test_entity_count_in_outcome(self) -> None:
        """Outcome dict contains correct entity_count and relationship_count."""
        worker = make_worker()

        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.worker"
            ".build_ontology_orchestrator"
        ) as mock_builder:
            mock_orc = MagicMock()
            mock_orc.run.side_effect = MockOrchestrator.success
            mock_builder.return_value = mock_orc

            _, outcome = worker.extract(
                title="Test Paper",
                source_text="Abstract content here",
                paper_id="paper-001",
                run_id="run-001",
            )

        assert outcome["entity_count"] == 1
        assert outcome["relationship_count"] == 1

    def test_raw_responses_in_outcome(self) -> None:
        """Outcome dict contains raw LLM response references."""
        worker = make_worker()

        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.worker"
            ".build_ontology_orchestrator"
        ) as mock_builder:
            mock_orc = MagicMock()
            mock_orc.run.side_effect = MockOrchestrator.success
            mock_builder.return_value = mock_orc

            _, outcome = worker.extract(
                title="Test Paper",
                source_text="Abstract content here",
                paper_id="paper-001",
                run_id="run-001",
            )

        raw = outcome.get("raw_responses", {})
        assert raw.get("extract") is not None
        assert len(raw.get("audit_responses", [])) == 1

    def test_worker_creates_ctx_correctly(self) -> None:
        """Worker passes correct values to OntologyOrchestrationContext."""
        worker = make_worker(model_name="custom-model", enable_audit=False, max_retries=2)

        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.worker"
            ".build_ontology_orchestrator"
        ) as mock_builder:
            mock_orc = MagicMock()
            mock_orc.run.side_effect = MockOrchestrator.success
            mock_builder.return_value = mock_orc

            worker.extract(
                title="Title",
                source_text="Source",
                paper_id="pid-42",
                run_id="run-999",
            )

        # Verify the call to build_ontology_orchestrator used the right args
        _call_kwargs = mock_builder.call_args.kwargs if mock_builder.call_args is not None else {}
        assert _call_kwargs.get("model_name") == "custom-model"
        assert _call_kwargs.get("enable_audit") is False
        assert _call_kwargs.get("max_retries") == 2
        assert _call_kwargs.get("paper_id") == "pid-42"
        assert _call_kwargs.get("run_id") == "run-999"


# ===================================================================
# §2  Worker failure path  (Test 11)
# ===================================================================


class TestWorkerFailurePath:
    """Worker returns failure outcome when orchestrator steps fail."""

    def test_returns_failed_outcome(self) -> None:
        """When steps fail, outcome['status'] == 'failed'."""
        worker = make_worker()

        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.worker"
            ".build_ontology_orchestrator"
        ) as mock_builder:
            mock_orc = MagicMock()
            mock_orc.run.side_effect = MockOrchestrator.failure
            mock_builder.return_value = mock_orc

            data, outcome = worker.extract(
                title="Test Paper",
                source_text="Abstract content here",
                paper_id="paper-001",
                run_id="run-001",
            )

        assert outcome["status"] == "failed"
        assert data is None

    def test_error_code_populated(self) -> None:
        """Outcome contains error details from the first failed step."""
        worker = make_worker()

        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.worker"
            ".build_ontology_orchestrator"
        ) as mock_builder:
            mock_orc = MagicMock()
            mock_orc.run.side_effect = MockOrchestrator.failure
            mock_builder.return_value = mock_orc

            _, outcome = worker.extract(
                title="Test Paper",
                source_text="Abstract content here",
                paper_id="paper-001",
                run_id="run-001",
            )

        assert outcome.get("error_class") == "StructureValidationError"
        assert outcome.get("error_code") == "AUDIT_JSON_UNPARSEABLE"
        assert outcome.get("error_message") == "LLM response is not valid JSON"

    def test_step_results_in_outcome(self) -> None:
        """Outcome dict contains all step_results with status/duration/error info."""
        worker = make_worker()

        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.worker"
            ".build_ontology_orchestrator"
        ) as mock_builder:
            mock_orc = MagicMock()
            mock_orc.run.side_effect = MockOrchestrator.failure
            mock_builder.return_value = mock_orc

            _, outcome = worker.extract(
                title="Test Paper",
                source_text="Abstract content here",
                paper_id="paper-001",
                run_id="run-001",
            )

        steps = outcome.get("step_results", {})
        assert "llm_audit" in steps
        assert steps["llm_audit"]["status"] == "failed"
        assert steps["llm_audit"]["error_code"] == "AUDIT_JSON_UNPARSEABLE"
        assert steps["llm_audit"]["error_class"] == "StructureValidationError"

    def test_failed_worker_zero_counts(self) -> None:
        """Failed extraction has entity_count=0 and relationship_count=0."""
        worker = make_worker()

        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.worker"
            ".build_ontology_orchestrator"
        ) as mock_builder:
            mock_orc = MagicMock()
            mock_orc.run.side_effect = MockOrchestrator.failure
            mock_builder.return_value = mock_orc

            _, outcome = worker.extract(
                title="Test Paper",
                source_text="Abstract content here",
                paper_id="paper-001",
                run_id="run-001",
            )

        assert outcome["entity_count"] == 0
        assert outcome["relationship_count"] == 0
