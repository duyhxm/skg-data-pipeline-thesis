"""Unit tests for CitationExtractionWorker with mocked orchestrator.

The worker delegates to ExtractionOrchestrator via
build_citation_orchestrator.  These tests mock that factory to
verify the worker reads results from the orchestration context
correctly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
from unittest.mock import ANY, patch

from skg_pipeline.infrastructure.base_clients.llm.port import LlmResponse, LlmUsage
from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.orchestrator import (
    CitationOrchestrationContext,
    StepResult,
)
from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.worker import (
    CitationExtractionWorker,
)


# ---------------------------------------------------------------------------
# Mock Orchestrator — simulates ExtractionOrchestrator.run() by populating
# the orchestration context.
# ---------------------------------------------------------------------------


@dataclass
class MockOrchestrator:
    """Fake ExtractionOrchestrator that populates ``ctx`` on ``run()``.

    The ``_populate`` callable receives the context and sets fields
    that the worker reads after ``run()`` returns (``parsed_refs``,
    ``llm_response``, ``step_results``).
    """

    _populate: Callable[[CitationOrchestrationContext], None] | None = None

    def run(self, ctx: CitationOrchestrationContext) -> CitationOrchestrationContext:
        """Simulate orchestrator execution by mutating the context."""
        if self._populate:
            self._populate(ctx)
        return ctx


# ---------------------------------------------------------------------------
# StubLlm — minimal LlmPort stub satisfying the type contract.  After the
# orchestrator refactor the worker no longer calls llm.complete() directly;
# the stub is still needed for the constructor parameter but is not invoked.
# ---------------------------------------------------------------------------


class StubLlm:
    """Minimal LlmPort stub — satisfies type contract only."""

    def complete(
        self,
        *,
        model: str,
        messages: list[Any],
        **kwargs: Any,
    ) -> LlmResponse:
        """Return empty response (not called in mock-orchestrator tests)."""
        return LlmResponse(
            content="",
            model=model,
            usage=LlmUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            latency_ms=0,
            finish_reason="",
            metadata={},
        )


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def _valid_refs() -> list[dict[str, Any]]:
    """Return one valid extracted reference dict."""
    return [
        {
            "reference_id": "550e8400-e29b-41d4-a716-446655440000",
            "audit_info": {
                "raw_text": "Doe, J. et al. (2023). Deep Learning. NeurIPS.",
                "confidence": "High",
                "reference_marker": "[1]",
                "audit_notes": None,
            },
            "paper_info": {
                "title": "Deep Learning",
                "authors": ["Doe, J."],
                "has_et_al": True,
                "year": 2023,
                "entry_type": "inproceedings",
            },
            "venue": {"name": "NeurIPS"},
            "identifiers": {
                "doi": "10.1234/n.2023.001",
                "arxiv_id": None,
                "url": None,
            },
        },
    ]


def _populate_success(ctx: CitationOrchestrationContext) -> None:
    """Populate context as after a successful extraction+validation."""
    ctx.parsed_refs = _valid_refs()
    ctx.llm_response = {
        "content": "",
        "model": "qwen3.6-27b",
        "usage": {"prompt_tokens": 10, "completion_tokens": 30, "total_tokens": 40},
        "latency_ms": 100,
        "finish_reason": "stop",
    }
    ctx.step_results = {
        "llm_extract": StepResult(status="succeeded", duration_ms=50.0),
        "validate": StepResult(status="succeeded", duration_ms=10.0),
    }


def _populate_validation_failure(ctx: CitationOrchestrationContext) -> None:
    """Populate context as after a validation failure (LLM succeeded)."""
    ctx.parsed_refs = []
    ctx.llm_response = {
        "content": '{"extracted_references": [{"bad": true}]}',
        "model": "qwen3.6-27b",
        "usage": {"prompt_tokens": 10, "completion_tokens": 30, "total_tokens": 40},
        "latency_ms": 100,
        "finish_reason": "stop",
    }
    ctx.step_results = {
        "llm_extract": StepResult(status="succeeded", duration_ms=50.0),
        "validate": StepResult(
            status="failed",
            duration_ms=5.0,
            error_class="ValidationError",
            error_message="Schema validation failed",
        ),
    }


def _make_llm() -> StubLlm:
    """Create a default StubLlm."""
    return StubLlm()


def _patch_orchestrator(
    populator: Callable[[CitationOrchestrationContext], None] | None = None,
) -> Any:
    """Return a ``mock.patch`` context for ``build_citation_orchestrator``.

    Usage::

        with _patch_orchestrator(_populate_success):
            worker = CitationExtractionWorker(llm=..., ...)
            ...
    """
    return patch(
        "skg_pipeline.modules.stage5_semantic_extraction"
        ".citation_extraction.worker.build_citation_orchestrator",
        return_value=MockOrchestrator(_populate=populator),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCitationExtractionWorker:
    """Tests for CitationExtractionWorker.extract_chunk()."""

    def test_extract_chunk_returns_valid_references(self) -> None:
        """Happy path: valid refs from orchestrator are returned."""
        with _patch_orchestrator(_populate_success):
            worker = CitationExtractionWorker(
                llm=_make_llm(),
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
            )
            extracted, raw_payload = worker.extract_chunk(
                raw_reference_text="Doe, J. et al. (2023). Deep Learning.",
                paper_id="test-paper-1",
            )

        assert len(extracted) == 1
        assert extracted[0]["paper_info"]["title"] == "Deep Learning"
        assert raw_payload["validation_passed"] is True

    def test_extract_chunk_builds_orchestrator_with_correct_args(self) -> None:
        """build_citation_orchestrator is called with expected parameters."""
        with _patch_orchestrator(_populate_success) as mock_factory:
            worker = CitationExtractionWorker(
                llm=_make_llm(),
                model_name="qwen3.6-27b",
                use_guided_decoding=True,
                run_id="test-run-42",
            )
            worker.extract_chunk(
                raw_reference_text="Some ref text",
                paper_id="test-paper-2",
            )

        mock_factory.assert_called_once_with(
            llm=ANY,
            model_name="qwen3.6-27b",
            use_guided_decoding=True,
            paper_id="test-paper-2",
            run_id="test-run-42",
        )

    def test_extract_chunk_reads_step_results_validate(self) -> None:
        """Worker reads ctx.step_results['validate'] to determine passed."""
        with _patch_orchestrator(_populate_success):
            worker = CitationExtractionWorker(
                llm=_make_llm(),
                model_name="qwen3.6-27b",
            )
            extracted, raw_payload = worker.extract_chunk(
                raw_reference_text="Some ref text",
                paper_id="test-paper-3",
            )

        assert raw_payload["validation_passed"] is True
        assert len(extracted) == 1

    def test_extract_chunk_returns_empty_on_validation_failure(self) -> None:
        """When validate step fails, extracted is empty and payload reflects failure."""
        with _patch_orchestrator(_populate_validation_failure):
            worker = CitationExtractionWorker(
                llm=_make_llm(),
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
            )
            extracted, raw_payload = worker.extract_chunk(
                raw_reference_text="broken ref",
                paper_id="test-paper-4",
            )

        assert extracted == []
        assert raw_payload["validation_passed"] is False

    def test_extract_chunk_includes_error_message_on_validation_failure(
        self,
    ) -> None:
        """raw_payload includes error key when validation fails."""
        with _patch_orchestrator(_populate_validation_failure):
            worker = CitationExtractionWorker(
                llm=_make_llm(),
                model_name="qwen3.6-27b",
            )
            _, raw_payload = worker.extract_chunk(
                raw_reference_text="broken ref",
                paper_id="test-paper-5",
            )

        assert "error" in raw_payload
        assert raw_payload["error"] == "Schema validation failed"

    def test_extract_chunk_passes_guided_decoding_to_orchestrator(
        self,
    ) -> None:
        """use_guided_decoding=True is forwarded to the orchestrator factory."""
        with _patch_orchestrator(_populate_success) as mock_factory:
            worker = CitationExtractionWorker(
                llm=_make_llm(),
                model_name="qwen3.6-27b",
                use_guided_decoding=True,
            )
            worker.extract_chunk(
                raw_reference_text="Some ref text",
                paper_id="test-paper-6",
            )

        mock_factory.assert_called_once_with(
            llm=ANY,
            model_name="qwen3.6-27b",
            use_guided_decoding=True,
            paper_id="test-paper-6",
            run_id="",
        )

    def test_extract_chunk_passes_no_guided_decoding_when_disabled(
        self,
    ) -> None:
        """use_guided_decoding=False is forwarded to the orchestrator factory."""
        with _patch_orchestrator(_populate_success) as mock_factory:
            worker = CitationExtractionWorker(
                llm=_make_llm(),
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
            )
            worker.extract_chunk(
                raw_reference_text="Some ref text",
                paper_id="test-paper-7",
            )

        mock_factory.assert_called_once_with(
            llm=ANY,
            model_name="qwen3.6-27b",
            use_guided_decoding=False,
            paper_id="test-paper-7",
            run_id="",
        )

    def test_extract_chunk_empty_reference_text(self) -> None:
        """Empty reference text still reaches orchestrator (orchestrator handles it)."""
        with _patch_orchestrator(_populate_success):
            worker = CitationExtractionWorker(
                llm=_make_llm(),
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
            )
            extracted, raw_payload = worker.extract_chunk(
                raw_reference_text="",
                paper_id="test-paper-8",
            )

        assert len(extracted) == 1
        assert raw_payload["validation_passed"] is True

    def test_extract_chunk_empty_text_returns_empty_when_orchestrator_returns_empty(
        self,
    ) -> None:
        """Empty text producing empty refs is handled gracefully."""
        def _populate_empty(ctx: CitationOrchestrationContext) -> None:
            ctx.parsed_refs = []
            ctx.llm_response = {
                "content": '{"extracted_references": []}',
                "model": "qwen3.6-27b",
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                "latency_ms": 50,
                "finish_reason": "stop",
            }
            ctx.step_results = {
                "llm_extract": StepResult(status="succeeded", duration_ms=30.0),
                "validate": StepResult(status="succeeded", duration_ms=5.0),
            }

        with _patch_orchestrator(_populate_empty):
            worker = CitationExtractionWorker(
                llm=_make_llm(),
                model_name="qwen3.6-27b",
            )
            extracted, raw_payload = worker.extract_chunk(
                raw_reference_text="",
                paper_id="test-paper-9",
            )

        assert extracted == []
        assert raw_payload["validation_passed"] is True

    def test_extract_chunk_raw_payload_has_expected_fields_on_success(
        self,
    ) -> None:
        """Successful extraction returns expected raw_payload fields."""
        with _patch_orchestrator(_populate_success):
            worker = CitationExtractionWorker(
                llm=_make_llm(),
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
            )
            _, raw_payload = worker.extract_chunk(
                raw_reference_text="Doe, J. et al. (2023). Deep Learning.",
                paper_id="test-paper-10",
            )

        expected_fields = {
            "validation_passed",
            "model",
            "usage",
            "latency_ms",
            "finish_reason",
        }
        assert set(raw_payload.keys()) == expected_fields
        assert raw_payload["model"] == "qwen3.6-27b"
        assert raw_payload["usage"]["total_tokens"] == 40
        assert raw_payload["latency_ms"] == 100
        assert raw_payload["finish_reason"] == "stop"

    def test_extract_chunk_with_llm_response_none(self) -> None:
        """When ctx.llm_response is None, raw_payload has no model/usage fields."""
        def _populate_no_llm(ctx: CitationOrchestrationContext) -> None:
            ctx.parsed_refs = _valid_refs()
            ctx.llm_response = None
            ctx.step_results = {
                "llm_extract": StepResult(status="succeeded", duration_ms=50.0),
                "validate": StepResult(status="succeeded", duration_ms=10.0),
            }

        with _patch_orchestrator(_populate_no_llm):
            worker = CitationExtractionWorker(
                llm=_make_llm(),
                model_name="qwen3.6-27b",
            )
            extracted, raw_payload = worker.extract_chunk(
                raw_reference_text="Some text",
                paper_id="test-paper-11",
            )

        assert len(extracted) == 1
        assert raw_payload == {"validation_passed": True}

    def test_extract_chunk_with_run_id_none_defaults_to_empty(self) -> None:
        """When run_id is None, orchestrator receives empty string."""
        with _patch_orchestrator(_populate_success) as mock_factory:
            worker = CitationExtractionWorker(
                llm=_make_llm(),
                model_name="qwen3.6-27b",
                use_guided_decoding=True,
                # run_id defaults to None
            )
            worker.extract_chunk(
                raw_reference_text="Some ref text",
                paper_id="test-paper-12",
            )

        mock_factory.assert_called_once_with(
            llm=ANY,
            model_name="qwen3.6-27b",
            use_guided_decoding=True,
            paper_id="test-paper-12",
            run_id="",
        )
