"""Unit tests for the refactored AffiliationExtractionWorker.

The worker now delegates all extraction logic to
:class:`ExtractionOrchestrator`.  These tests verify that the worker's
external interface (``extract()`` signature and return shape) is preserved
and that the orchestrator integration produces correct results.

**Important**: ``resolve_inference_policy`` is mocked in every test so that
assertions on ``temperature``, ``max_tokens``, ``seed``, and
``enable_thinking`` use **fixed test values** and never depend on the
production policy configuration.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

from skg_pipeline.infrastructure.base_clients.llm.port import LlmResponse, LlmUsage
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.worker import (
    AffiliationExtractionWorker,
)


# ── Policy fixture helpers ────────────────────────────────────────────────


def _make_policy(**overrides: Any) -> Any:
    """Build an ``LlmInferencePolicy`` with test-safe defaults.

    Any key passed as ``**overrides`` overrides the corresponding field.
    Because the policy is a Pydantic model, unknown keys raise immediately.
    """
    from skg_pipeline.infrastructure.base_clients.llm.policy import (
        LlmInferencePolicy,
    )

    kwargs: dict[str, Any] = dict(
        temperature=0.0,
        max_tokens=2048,
        seed=42,
    )
    kwargs.update(overrides)
    return LlmInferencePolicy(**kwargs)


# ── Stub ──────────────────────────────────────────────────────────────────


class StubLlm:
    """Simulates LLM completion with pre-defined responses."""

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
        call_index = len(self.calls)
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
        content = self._responses[call_index]
        return LlmResponse(
            content=content,
            model=model,
            usage=LlmUsage(prompt_tokens=12, completion_tokens=34, total_tokens=46),
            latency_ms=123,
            finish_reason="stop",
            metadata={},
        )


# ── Helpers ───────────────────────────────────────────────────────────────


_PATCH_PATH = (
    "skg_pipeline.modules.stage5_semantic_extraction."
    "affiliation_extraction.orchestrator.resolve_inference_policy"
)


def _valid_response_json() -> str:
    return json.dumps(
        {
            "audit": {"confidence": "High", "audit_notes": "clean"},
            "affiliations": {
                "1": {
                    "raw_string": "Computer Science Department, Example University, USA",
                    "parsed": {
                        "institution": "Example University",
                        "department": "Computer Science Department",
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


# ===================================================================
# §1  Happy path with fix recovery
# ===================================================================


class TestHappyPath:
    """Worker successfully extracts and recovers via LLM fix."""

    @patch(_PATCH_PATH)
    def test_fix_recovers_and_returns_mapped_output(
        self, mock_resolve: Any
    ) -> None:
        """First response invalid, fix recovers; telemetry reflects success."""
        mock_resolve.return_value = _make_policy()

        invalid_first = '{"audit":'
        valid_second = _valid_response_json()
        llm = StubLlm([invalid_first, valid_second])
        worker = AffiliationExtractionWorker(
            llm=llm,
            model_name="qwen3.6-27b",
            max_retries=1,
            use_guided_decoding=False,
        )

        extracted_data, telemetry = worker.extract("# Paper header")

        # --- LLM call assertions (2 calls: extract + fix) ---
        assert len(llm.calls) == 2
        # First call (initial extraction)
        assert llm.calls[0]["temperature"] == 0.0
        assert llm.calls[0]["max_tokens"] == 2048    # fixed test value
        assert llm.calls[0]["response_format"] is None
        # Second call (fix prompt)
        assert llm.calls[1]["response_format"] is None
        assert "# Paper header" in llm.calls[1]["messages"][1].content
        assert "SYNTAX_ERROR at $" in llm.calls[1]["messages"][1].content

        # --- Extracted data (country normalised) ---
        assert extracted_data == {
            "extraction_audit": {"confidence": "High", "audit_notes": "clean"},
            "extracted_affiliations": {
                "1": {
                    "raw_string": "Computer Science Department, Example University, USA",
                    "parsed": {
                        "institution": "Example University",
                        "department": "Computer Science Department",
                        "laboratory": None,
                        "city": None,
                        "country": "United States",
                        "state_region": None,
                    },
                }
            },
            "extracted_authors": [
                {
                    "name": "Jane Doe",
                    "email": "jane@example.edu",
                    "affiliation_id_refs": ["1"],
                }
            ],
        }

        # --- Telemetry fields ---
        assert telemetry["validation_passed"] is True
        assert telemetry["retry_count"] == 0  # fix succeeded, no increment
        assert telemetry["validation_errors"] == []
        assert telemetry["model"] == "qwen3.6-27b"
        assert telemetry["prompt_tokens"] == 12
        assert telemetry["completion_tokens"] == 34
        assert telemetry["total_tokens"] == 46
        assert telemetry["latency_ms"] == 123
        assert telemetry["finish_reason"] == "stop"

        # --- Step results ---
        assert "step_results" in telemetry
        step_names = {
            "llm_extract",
            "validate",
            "llm_fix",
            "map_to_contracts",
            "normalize_countries",
        }
        assert set(telemetry["step_results"].keys()) == step_names
        assert telemetry["step_results"]["llm_extract"]["status"] == "succeeded"
        assert telemetry["step_results"]["validate"]["status"] == "succeeded"
        assert telemetry["step_results"]["llm_fix"]["status"] == "succeeded"
        assert telemetry["step_results"]["map_to_contracts"]["status"] == "succeeded"
        assert telemetry["step_results"]["normalize_countries"]["status"] == "succeeded"


# ===================================================================
# §2  Guided decoding toggle
# ===================================================================


class TestGuidedDecoding:
    """Worker passes guided-decoding flag through to the orchestrator."""

    @patch(_PATCH_PATH)
    def test_guided_decoding_enabled_sets_extra_body(
        self, mock_resolve: Any
    ) -> None:
        """When use_guided_decoding=True, response_format is set with the schema."""
        mock_resolve.return_value = _make_policy()

        llm = StubLlm([_valid_response_json()])

        guided_worker = AffiliationExtractionWorker(
            llm=llm,
            model_name="qwen3.6-27b",
            max_retries=0,
            use_guided_decoding=True,
        )
        guided_worker.extract("# Header")

        response_format = llm.calls[0]["response_format"]
        assert response_format is not None
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["name"] == "affiliation-extract"
        extra_body = llm.calls[0]["extra_body"]
        assert extra_body is not None
        assert extra_body["seed"] == 42
        assert extra_body["chat_template_kwargs"]["enable_thinking"] is False
        assert "structured_outputs" not in extra_body

    @patch(_PATCH_PATH)
    def test_guided_decoding_disabled_omits_structured_outputs(
        self, mock_resolve: Any
    ) -> None:
        """When use_guided_decoding=False, extra_body has no structured_outputs."""
        mock_resolve.return_value = _make_policy()

        llm = StubLlm([_valid_response_json()])

        unguided_worker = AffiliationExtractionWorker(
            llm=llm,
            model_name="qwen3.6-27b",
            max_retries=0,
            use_guided_decoding=False,
        )
        unguided_worker.extract("# Header")

        assert llm.calls[0]["extra_body"] == {
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        }


# ===================================================================
# §3  Inference policy
# ===================================================================


class TestInferencePolicy:
    """Worker passes through whatever ``resolve_inference_policy`` returns."""

    @patch(_PATCH_PATH)
    def test_passes_through_seed_and_thinking(self, mock_resolve: Any) -> None:
        """When worker has enable_thinking=True, orchestrator injects chat_template_kwargs."""
        mock_resolve.return_value = _make_policy()

        llm = StubLlm([_valid_response_json()])
        worker = AffiliationExtractionWorker(
            llm=llm,
            model_name="qwen3.6-27b",
            max_retries=0,
            use_guided_decoding=False,
            enable_thinking=True,
        )
        worker.extract("# Header")

        extra_body = llm.calls[0]["extra_body"]
        assert extra_body is not None
        assert extra_body["seed"] == 42
        assert extra_body["chat_template_kwargs"]["enable_thinking"] is True


# ===================================================================
# §4  Retry exhaustion
# ===================================================================


class TestRetryExhaustion:
    """Worker returns empty data when LLM retries are exhausted."""

    @patch(_PATCH_PATH)
    def test_returns_empty_data_after_retry_exhausted(
        self, mock_resolve: Any
    ) -> None:
        """When all responses are invalid, extracted_data is empty."""
        mock_resolve.return_value = _make_policy()

        llm = StubLlm(['{"audit":', '{"audit":'])
        worker = AffiliationExtractionWorker(
            llm=llm,
            model_name="qwen3.6-27b",
            max_retries=1,
            use_guided_decoding=False,
        )

        extracted_data, telemetry = worker.extract("# Paper header")

        # Two LLM calls (extract + fix), both invalid
        assert len(llm.calls) == 2
        assert extracted_data == {}
        assert telemetry["validation_passed"] is False
        assert telemetry["retry_count"] == 1
        assert telemetry["validation_errors"][0]["code"] == "SYNTAX_ERROR"

        # Step results: map_to_contracts and normalize_countries are
        # skipped because validation did not pass.
        assert "step_results" in telemetry
        assert telemetry["step_results"]["llm_extract"]["status"] == "succeeded"
        assert telemetry["step_results"]["validate"]["status"] == "succeeded"
        assert telemetry["step_results"]["llm_fix"]["status"] == "succeeded"
        assert telemetry["step_results"]["map_to_contracts"]["status"] == "skipped"
        assert telemetry["step_results"]["normalize_countries"]["status"] == "skipped"


# ===================================================================
# §5  New parameters
# ===================================================================


class TestNewParameters:
    """Worker accepts new parameters with backward-compatible defaults."""

    @patch(_PATCH_PATH)
    def test_constructor_accepts_new_params_with_defaults(
        self, mock_resolve: Any
    ) -> None:
        """max_attempts and enable_thinking default gracefully."""
        mock_resolve.return_value = _make_policy()

        llm = StubLlm([_valid_response_json()])
        worker = AffiliationExtractionWorker(
            llm=llm,
            model_name="qwen3.6-27b",
            max_retries=0,
        )
        assert worker._max_attempts == 3
        assert worker._enable_thinking is False

    @patch(_PATCH_PATH)
    def test_extract_accepts_attempt_count(self, mock_resolve: Any) -> None:
        """attempt_count seeds the fix-gate retry counter."""
        mock_resolve.return_value = _make_policy()

        llm = StubLlm(['{"audit":', _valid_response_json()])
        worker = AffiliationExtractionWorker(
            llm=llm,
            model_name="qwen3.6-27b",
            max_retries=1,
            max_attempts=3,
        )
        # attempt_count=0 → fix gate fires (0 < 3-1)
        extracted_data, telemetry = worker.extract(
            "# Paper header",
            paper_id="test-001",
            attempt_count=0,
        )
        assert len(llm.calls) == 2  # extract + fix
        assert telemetry["validation_passed"] is True

    @patch(_PATCH_PATH)
    def test_extract_respects_exhausted_attempt_count(
        self, mock_resolve: Any
    ) -> None:
        """When attempt_count >= max_attempts-1, the fix gate stays closed."""
        mock_resolve.return_value = _make_policy()

        llm = StubLlm(['{"audit":', _valid_response_json()])
        worker = AffiliationExtractionWorker(
            llm=llm,
            model_name="qwen3.6-27b",
            max_retries=1,
            max_attempts=3,
        )
        # attempt_count=2 >= max_attempts-1=2 → fix gate is False
        extracted_data, telemetry = worker.extract(
            "# Paper header",
            paper_id="test-001",
            attempt_count=2,
        )
        # Only 1 LLM call — fix gate was closed
        assert len(llm.calls) == 1
        assert extracted_data == {}
        assert telemetry["validation_passed"] is False

    @patch(_PATCH_PATH)
    def test_extract_with_run_id(self, mock_resolve: Any) -> None:
        """run_id is accepted and propagated through the orchestrator."""
        mock_resolve.return_value = _make_policy()

        llm = StubLlm([_valid_response_json()])
        worker = AffiliationExtractionWorker(
            llm=llm,
            model_name="qwen3.6-27b",
            max_retries=0,
        )
        extracted_data, telemetry = worker.extract(
            "# Paper header",
            paper_id="test-001",
            run_id="run-abc-123",
        )
        assert telemetry["validation_passed"] is True
        assert extracted_data["extraction_audit"]["confidence"] == "High"
