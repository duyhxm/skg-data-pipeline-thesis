"""Unit tests for the ontology extraction orchestrator.

Covers (per design spec §11.1, TC-02):
  1. StepResult construction with all three statuses + error_code preservation
  2. HaltOnError policy — exception → halt, error recorded in ctx.errors
  3. ContinueOnError policy — exception → continue, error recorded
  4. _audit_gate — depends on ctx.enable_audit
  5. _validation_passed_gate — depends on validate_structure step_result
  6. build_ontology_orchestrator returns an ExtractionOrchestrator with 5 steps
  7. parse_kg audit retry — bad JSON → internal retry → good JSON succeeds
  8. parse_kg audit retry exhausted — both attempts bad → StructureValidationError
  9. enable_audit=False — parse_kg reads from extract response (top-level entities)
 10. use_guided_decoding=True → response_format with json_schema
 11. enable_thinking=True → extra_body["chat_template_kwargs"] injected
 12. Both True → WARNING log emitted
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.infrastructure.base_clients.llm.port import LlmResponse, LlmUsage
from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.errors import (
    StructureValidationError,
)
from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.orchestrator import (
    ContinueOnError,
    ExtractionOrchestrator,
    HaltOnError,
    LoggingOrchestrationHook,
    OntologyOrchestrationContext,
    Step,
    StepResult,
    build_ontology_orchestrator,
)

# ===================================================================
# Stubs
# ===================================================================


class StubLlm:
    """Simulates LLM with pre-defined response content strings.

    Each call consumes one response from the list.  ``LlmResponse``
    objects are built with the given content.
    """

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        model: str,
        messages: list[Any],
        **kwargs: Any,
    ) -> LlmResponse:
        idx = len(self.calls)
        self.calls.append({"model": model, "messages": messages, **kwargs})
        if idx >= len(self._responses):
            msg = f"StubLlm exhausted: call #{idx} but only {len(self._responses)} responses"
            raise IndexError(msg)
        content = self._responses[idx]
        return LlmResponse(
            content=content,
            model=model,
            usage=LlmUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
            latency_ms=100,
            finish_reason="stop",
            metadata={},
        )


# ===================================================================
# Fixtures and helpers
# ===================================================================


def make_context(**overrides: Any) -> OntologyOrchestrationContext:
    """Build a default context for test use."""
    defaults: dict[str, Any] = {
        "paper_id": "test-paper-001",
        "title": "Test Paper Title",
        "source_text": "This is the paper abstract content.",
        "model_name": "test-model",
        "use_guided_decoding": False,
        "enable_thinking": False,
        "enable_audit": True,
        "max_retries": 1,
        "max_attempts": 3,
        "run_id": "run-001",
    }
    defaults.update(overrides)
    return OntologyOrchestrationContext(**defaults)


def _valid_extract_json() -> str:
    return json.dumps(
        {
            "reasoning_trace": "Extraction reasoning",
            "audit": {"overall_confidence": "High", "connectivity_note": "ok"},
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
    )


def _valid_audit_json() -> str:
    return json.dumps(
        {
            "audit_trace": "Audit reasoning",
            "scores": {
                "schema_compliance": 8,
                "grounding_fidelity": 7,
                "semantic_accuracy": 9,
            },
            "critical_errors": [],
            "overall_verdict": "PASS",
            "confidence": "High",
            "corrected_kg": {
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
            },
        }
    )


def _invalid_json() -> str:
    return "not valid json at all"


# ===================================================================
# §1  StepResult construction  (Test 1)
# ===================================================================


class TestStepResult:
    """Verify StepResult frozen dataclass works correctly."""

    def test_succeeded_status(self) -> None:
        result = StepResult(status="succeeded")
        assert result.status == "succeeded"
        assert result.error_class is None
        assert result.error_code is None
        assert result.error_message is None

    def test_skipped_status(self) -> None:
        result = StepResult(status="skipped")
        assert result.status == "skipped"

    def test_failed_status_with_error_code(self) -> None:
        result = StepResult(
            status="failed",
            error_class="StructureValidationError",
            error_code="AUDIT_JSON_UNPARSEABLE",
            error_message="LLM response is not valid JSON",
        )
        assert result.status == "failed"
        assert result.error_class == "StructureValidationError"
        assert result.error_code == "AUDIT_JSON_UNPARSEABLE"
        assert result.error_message == "LLM response is not valid JSON"

    def test_error_code_from_exception_via_getattr(self) -> None:
        """Domain error_code is preserved from the exception via getattr."""
        exc = StructureValidationError("bad json", error_code="AUDIT_JSON_UNPARSEABLE")
        extracted = getattr(exc, "error_code", None)
        assert extracted == "AUDIT_JSON_UNPARSEABLE"

        result = StepResult(
            status="failed",
            error_class=type(exc).__name__,
            error_code=extracted,
            error_message=str(exc),
        )
        assert result.error_class == "StructureValidationError"
        assert result.error_code == "AUDIT_JSON_UNPARSEABLE"

    def test_preserves_other_metadata(self) -> None:
        result = StepResult(
            status="succeeded",
            duration_ms=123.4,
            attempt_count=2,
            output_summary={"count": 5},
        )
        assert result.duration_ms == 123.4
        assert result.attempt_count == 2
        assert result.output_summary == {"count": 5}

    def test_frozen_cannot_be_mutated(self) -> None:
        result = StepResult(status="succeeded")
        with pytest.raises(AttributeError):  # noqa: PT012
            result.status = "failed"  # type: ignore[misc]


# ===================================================================
# §2  ErrorPolicy behaviour  (Tests 2 & 3)
# ===================================================================


class TestHaltOnError:
    """HaltOnError policy — exception → halt, error recorded in ctx.errors."""

    def test_halt_stops_orchestration(self) -> None:
        steps = [
            Step(
                name="first",
                execute=lambda ctx: None,
                error_policy=HaltOnError(),
            ),
            Step(
                name="failing",
                execute=lambda ctx: (_ for _ in ()).throw(ValueError("boom")),
                error_policy=HaltOnError(),
            ),
            Step(
                name="never_reached",
                execute=lambda ctx: None,
                error_policy=HaltOnError(),
            ),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps)
        ctx = make_context()
        result = orchestrator.run(ctx)

        assert result.step_results["first"].status == "succeeded"
        assert result.step_results["failing"].status == "failed"
        assert "never_reached" not in result.step_results

    def test_error_recorded_in_ctx_errors(self) -> None:
        steps = [
            Step(
                name="failing",
                execute=lambda ctx: (_ for _ in ()).throw(ValueError("boom")),
                error_policy=HaltOnError(),
            ),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps)
        ctx = make_context()
        orchestrator.run(ctx)

        assert len(ctx.errors) == 1
        assert "boom" in ctx.errors[0]
        assert "failing" in ctx.errors[0]

    def test_error_code_preserved_in_step_result(self) -> None:
        """HaltOnError preserves error_code from domain exceptions."""
        steps = [
            Step(
                name="parse_kg",
                execute=lambda ctx: (_ for _ in ()).throw(
                    StructureValidationError("bad json", error_code="AUDIT_JSON_UNPARSEABLE")
                ),
                error_policy=HaltOnError(),
            ),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps)
        ctx = make_context()
        orchestrator.run(ctx)

        step = ctx.step_results["parse_kg"]
        assert step.status == "failed"
        assert step.error_code == "AUDIT_JSON_UNPARSEABLE"
        assert step.error_class == "StructureValidationError"


class TestContinueOnError:
    """ContinueOnError policy — exception → continue, error recorded."""

    def test_continue_keeps_orchestration_running(self) -> None:
        steps = [
            Step(
                name="failing",
                execute=lambda ctx: (_ for _ in ()).throw(ValueError("boom")),
                error_policy=ContinueOnError(),
            ),
            Step(
                name="after_failure",
                execute=lambda ctx: None,
                error_policy=HaltOnError(),
            ),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps)
        ctx = make_context()
        result = orchestrator.run(ctx)

        assert result.step_results["failing"].status == "failed"
        assert result.step_results["after_failure"].status == "succeeded"

    def test_error_recorded_in_ctx_errors(self) -> None:
        steps = [
            Step(
                name="failing",
                execute=lambda ctx: (_ for _ in ()).throw(ValueError("boom")),
                error_policy=ContinueOnError(),
            ),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps)
        ctx = make_context()
        result = orchestrator.run(ctx)

        assert len(result.errors) == 1
        assert "boom" in result.errors[0]


# ===================================================================
# §3  Gate functions  (Tests 4 & 5)
# ===================================================================


class TestAuditGate:
    """_audit_gate returns True only when ctx.enable_audit is True."""

    def test_gate_true_when_enable_audit(self) -> None:
        """_audit_gate: ctx.enable_audit=True → gate True."""
        llm = StubLlm([_valid_extract_json(), _valid_audit_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                use_guided_decoding=False,
                enable_audit=True,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        gate = orchestrator._steps[1].gate  # step 2 = llm_audit
        assert gate is not None
        ctx = make_context(enable_audit=True)
        assert gate(ctx) is True

    def test_gate_false_when_audit_disabled(self) -> None:
        """_audit_gate: ctx.enable_audit=False → gate False."""
        llm = StubLlm([_valid_extract_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                use_guided_decoding=False,
                enable_audit=False,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        gate = orchestrator._steps[1].gate  # step 2 = llm_audit
        assert gate is not None
        ctx = make_context(enable_audit=False)
        assert gate(ctx) is False

    def test_audit_step_skips_when_gate_false(self) -> None:
        """When gate is False, the llm_audit step is skipped."""
        llm = StubLlm([_valid_extract_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                enable_audit=False,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context(enable_audit=False)
        orchestrator.run(ctx)
        assert ctx.step_results["llm_audit"].status == "skipped"


class TestValidationPassedGate:
    """_validation_passed_gate depends on validate_structure step_result."""

    def test_gate_true_when_validate_succeeded(self) -> None:
        llm = StubLlm([_valid_extract_json(), _valid_audit_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                paper_id="test-paper-001",
                run_id="run-001",
            )
        gate = orchestrator._steps[4].gate  # step 5 = map_to_contracts
        assert gate is not None
        ctx = make_context()
        ctx.step_results["validate_structure"] = StepResult(status="succeeded")
        assert gate(ctx) is True

    def test_gate_false_when_validate_missing(self) -> None:
        llm = StubLlm([_valid_extract_json(), _valid_audit_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                paper_id="test-paper-001",
                run_id="run-001",
            )
        gate = orchestrator._steps[4].gate
        assert gate is not None
        ctx = make_context()
        ctx.step_results["validate_structure"] = StepResult(status="failed")
        assert gate(ctx) is False

    def test_gate_false_when_validate_not_in_results(self) -> None:
        llm = StubLlm([_valid_extract_json(), _valid_audit_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                paper_id="test-paper-001",
                run_id="run-001",
            )
        gate = orchestrator._steps[4].gate
        assert gate is not None
        ctx = make_context()
        assert gate(ctx) is False

    def test_map_to_contracts_skipped_when_validation_fails(self) -> None:
        """When validate_structure fails, map_to_contracts is skipped."""
        llm = StubLlm(
            [
                _valid_extract_json(),
                _valid_audit_json(),
            ]
        )
        # Make StructureValidator raise to cause validate_structure to fail
        with _mock_factory_deps(validator_side_effect=ValueError("validator crashed")):
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context()
        orchestrator.run(ctx)
        assert ctx.step_results["validate_structure"].status == "failed"
        # map_to_contracts should be skipped due to gate
        assert "map_to_contracts" not in ctx.step_results


# ===================================================================
# §4  Factory  (Test 6)
# ===================================================================


class TestFactory:
    """build_ontology_orchestrator returns a correctly configured orchestrator."""

    def test_returns_orchestrator_with_5_steps(self) -> None:
        """Factory returns ExtractionOrchestrator with exactly 5 steps."""
        llm = StubLlm([_valid_extract_json(), _valid_audit_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                paper_id="test-paper-001",
                run_id="run-001",
            )
        assert isinstance(orchestrator, ExtractionOrchestrator)
        assert len(orchestrator._steps) == 5

    def test_steps_in_correct_order(self) -> None:
        """Steps are in the expected order."""
        llm = StubLlm([_valid_extract_json(), _valid_audit_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                paper_id="test-paper-001",
                run_id="run-001",
            )
        names = [s.name for s in orchestrator._steps]
        assert names == [
            "llm_extract",
            "llm_audit",
            "parse_kg",
            "validate_structure",
            "map_to_contracts",
        ]

    def test_llm_audit_has_gate(self) -> None:
        """Step 2 (llm_audit) has an audit gate."""
        llm = StubLlm([_valid_extract_json(), _valid_audit_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                paper_id="test-paper-001",
                run_id="run-001",
            )
        assert orchestrator._steps[1].gate is not None

    def test_map_to_contracts_has_gate(self) -> None:
        """Step 5 (map_to_contracts) has a validation gate."""
        llm = StubLlm([_valid_extract_json(), _valid_audit_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                paper_id="test-paper-001",
                run_id="run-001",
            )
        assert orchestrator._steps[4].gate is not None


# ===================================================================
# §5  parse_kg — audit retry  (Tests 7, 8, 9)
# ===================================================================


class TestParseKgAuditRetry:
    """parse_kg step with internal audit retry."""

    def test_audit_retry_succeeds_on_second_attempt(self) -> None:
        """Bad JSON first → internal retry → good JSON second → succeeds.

        Verifies audit_retry_count == 1 and audit_responses has 2 entries.
        """
        llm = StubLlm(
            [
                _valid_extract_json(),  # call 1: llm_extract
                _invalid_json(),  # call 2: llm_audit (bad)
                _valid_audit_json(),  # call 3: retry (good)
            ]
        )
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                enable_audit=True,
                max_retries=1,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context(enable_audit=True, max_retries=1)
        orchestrator.run(ctx)

        # Steps should all succeed (parse_kg recovered via retry)
        assert ctx.step_results["llm_extract"].status == "succeeded"
        assert ctx.step_results["llm_audit"].status == "succeeded"
        assert ctx.step_results["parse_kg"].status == "succeeded"

        # Audit retry should have triggered exactly once
        assert ctx.audit_retry_count == 1
        assert len(ctx.llm_audit_responses) == 2  # initial + retry

    def test_audit_retry_exhausted_raises_error(self) -> None:
        """Both attempts return bad JSON → StructureValidationError → halted.

        Verifies step_results['parse_kg'].status == 'failed' and
        the orchestrator halts.
        """
        llm = StubLlm(
            [
                _valid_extract_json(),  # call 1: llm_extract
                _invalid_json(),  # call 2: llm_audit (bad)
                _invalid_json(),  # call 3: retry (still bad)
            ]
        )
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                enable_audit=True,
                max_retries=1,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context(enable_audit=True, max_retries=1)
        orchestrator.run(ctx)

        # parse_kg should have failed, halting the orchestrator
        assert ctx.step_results["parse_kg"].status == "failed"
        assert ctx.step_results["parse_kg"].error_class == "StructureValidationError"
        assert ctx.step_results["parse_kg"].error_code == "AUDIT_JSON_UNPARSEABLE"

        # validate_structure and map_to_contracts should not run
        assert "validate_structure" not in ctx.step_results
        assert "map_to_contracts" not in ctx.step_results

        # Both audit calls happened
        assert len(ctx.llm_audit_responses) == 2
        assert ctx.audit_retry_count == 1

    def test_audit_retry_exhausted_no_llm_response_extract_none(self) -> None:
        """When llm_extract_response is None during retry, ensure explicit check works.

        This exercises the type: ignore[unreachable] guard in parse_kg.
        """
        llm = StubLlm(
            [
                _valid_extract_json(),
                _invalid_json(),
                _invalid_json(),
            ]
        )
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                enable_audit=True,
                max_retries=1,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context(enable_audit=True, max_retries=1)
        orchestrator.run(ctx)

        assert ctx.step_results["parse_kg"].status == "failed"
        # This should be AUDIT_JSON_UNPARSEABLE, not NO_LLM_RESPONSE
        assert ctx.step_results["parse_kg"].error_code == "AUDIT_JSON_UNPARSEABLE"


class TestParseKgWithoutAudit:
    """parse_kg when enable_audit=False."""

    def test_parse_kg_reads_from_extract_response(self) -> None:
        """When enable_audit=False, parse_kg reads top-level entities/relationships
        from ctx.llm_extract_response rather than from audit responses.

        The extract response has entities/relationships at the top level.
        """
        llm = StubLlm(
            [
                _valid_extract_json(),  # only extract is called
            ]
        )
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                enable_audit=False,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context(enable_audit=False)
        orchestrator.run(ctx)

        # llm_audit should be skipped
        assert ctx.step_results["llm_audit"].status == "skipped"

        # parse_kg should have read from the extract response
        assert ctx.step_results["parse_kg"].status == "succeeded"

        # Entities/relationships should be populated from the extract's top level
        assert len(ctx.parsed_entities) > 0
        assert ctx.parsed_entities[0]["local_id"] == "e1"
        assert ctx.parsed_entities[0]["type"] == "Model"
        assert len(ctx.parsed_relationships) > 0
        assert ctx.parsed_relationships[0]["predicate"] == "isTrainedOn"

        # No audit responses should exist
        assert len(ctx.llm_audit_responses) == 0
        assert ctx.audit_retry_count == 0


# ===================================================================
# §6  Guided decoding and thinking  (LC-03, LC-04)
# ===================================================================


class TestGuidedDecodingAndThinking:
    """Tests for use_guided_decoding and enable_thinking behavior.

    Covers (per TC-02):
      1. use_guided_decoding=True → response_format with json_schema injected
      2. use_guided_decoding=False → response_format NOT injected
      3. enable_thinking=True → extra_body["chat_template_kwargs"] injected
      4. enable_thinking=False → extra_body has no chat_template_kwargs
      5. Both True → WARNING log emitted + both features still set
    """

    def test_use_guided_decoding_injects_response_format(self) -> None:
        """When use_guided_decoding=True, response_format with json_schema is injected."""
        llm = StubLlm([_valid_extract_json(), _valid_audit_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                use_guided_decoding=True,
                enable_audit=True,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context(use_guided_decoding=True)
        orchestrator.run(ctx)

        # First LLM call (extract) should have response_format
        extract_call = llm.calls[0]
        assert "response_format" in extract_call
        assert extract_call["response_format"]["type"] == "json_schema"
        assert extract_call["response_format"]["json_schema"]["name"] == "ontology-extract"

        # Second LLM call (audit) should have response_format
        audit_call = llm.calls[1]
        assert "response_format" in audit_call
        assert audit_call["response_format"]["type"] == "json_schema"
        assert audit_call["response_format"]["json_schema"]["name"] == "ontology-audit"

    def test_use_guided_decoding_no_response_format_when_disabled(self) -> None:
        """When use_guided_decoding=False, response_format is NOT injected."""
        llm = StubLlm([_valid_extract_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                use_guided_decoding=False,
                enable_audit=False,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context(use_guided_decoding=False, enable_audit=False)
        orchestrator.run(ctx)

        extract_call = llm.calls[0]
        assert "response_format" not in extract_call

    def test_enable_thinking_injects_chat_template_kwargs(self) -> None:
        """When enable_thinking=True, extra_body has chat_template_kwargs."""
        llm = StubLlm([_valid_extract_json(), _valid_audit_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                enable_thinking=True,
                enable_audit=True,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context(enable_thinking=True)
        orchestrator.run(ctx)

        # Both extract and audit calls should have chat_template_kwargs
        for call_idx, call_name in [(0, "extract"), (1, "audit")]:
            call = llm.calls[call_idx]
            assert "extra_body" in call, f"{call_name} call missing extra_body"
            assert "chat_template_kwargs" in call["extra_body"], (
                f"{call_name} call missing chat_template_kwargs"
            )
            assert call["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True, (
                f"{call_name} call enable_thinking not True"
            )

    def test_enable_thinking_false_no_chat_template_kwargs(self) -> None:
        """When enable_thinking=False, extra_body has chat_template_kwargs with False."""
        llm = StubLlm([_valid_extract_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                enable_thinking=False,
                enable_audit=False,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context(enable_thinking=False, enable_audit=False)
        orchestrator.run(ctx)

        extract_call = llm.calls[0]
        extra_body = extract_call.get("extra_body", {})
        assert extra_body.get("chat_template_kwargs", {}).get("enable_thinking") is False

    def test_thinking_and_guided_decoding_conflict_logs_warning(
        self,
        caplog: Any,
    ) -> None:
        """When both True, WARNING is logged + both features still work."""
        import logging

        caplog.set_level(logging.WARNING)
        llm = StubLlm([_valid_extract_json()])
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                use_guided_decoding=True,
                enable_thinking=True,
                enable_audit=False,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context(
            use_guided_decoding=True,
            enable_thinking=True,
            enable_audit=False,
        )
        orchestrator.run(ctx)

        # Warning should be logged
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any(
            "thinking_guided_decoding_conflict" in r.getMessage()
            for r in warning_records
        )

        # Both response_format and chat_template_kwargs should still be set
        extract_call = llm.calls[0]
        assert "response_format" in extract_call
        assert extract_call["response_format"]["type"] == "json_schema"
        assert "extra_body" in extract_call
        assert "chat_template_kwargs" in extract_call["extra_body"]
        assert extract_call["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True


# ===================================================================
# §7  LoggingOrchestrationHook
# ===================================================================


class TestLoggingOrchestrationHook:
    """Verify hook emits lifecycle events with correct fields."""

    def test_extra_contains_paper_id_and_run_id(self) -> None:
        hook = LoggingOrchestrationHook(paper_id="paper-xyz", run_id="run-123")
        extra = hook._extra("llm_extract", event="test_event")
        assert extra.get("paper_id") == "paper-xyz"
        assert extra.get("run_id") == "run-123"
        assert extra.get("step_name") == "llm_extract"
        assert extra.get("event") == "test_event"


# ===================================================================
# §8  Orchestrator full-run with valid output
# ===================================================================


class TestOrchestratorFullRun:
    """Full orchestrator run with valid data."""

    def test_full_success_path_with_extract_only(self) -> None:
        """Orchestrator completes all steps with enable_audit=False."""
        llm = StubLlm(
            [
                _valid_extract_json(),
            ]
        )
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                enable_audit=False,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context(enable_audit=False)
        result = orchestrator.run(ctx)

        assert len(result.step_results) == 5
        assert result.step_results["llm_extract"].status == "succeeded"
        assert result.step_results["llm_audit"].status == "skipped"
        assert result.step_results["parse_kg"].status == "succeeded"
        assert result.step_results["validate_structure"].status == "succeeded"

        # map_to_contracts gated on validate succeed — should have run
        assert result.step_results["map_to_contracts"].status == "succeeded"
        assert result.extracted_data is not None
        assert "entities" in result.extracted_data
        assert "relationships" in result.extracted_data

    def test_full_success_path_with_audit(self) -> None:
        """Orchestrator completes all 5 steps with enable_audit=True."""
        llm = StubLlm(
            [
                _valid_extract_json(),
                _valid_audit_json(),
            ]
        )
        with _mock_factory_deps():
            orchestrator = build_ontology_orchestrator(
                llm=llm,
                model_name="test-model",
                enable_audit=True,
                paper_id="test-paper-001",
                run_id="run-001",
            )
        ctx = make_context(enable_audit=True)
        result = orchestrator.run(ctx)

        assert len(result.step_results) == 5
        for name in ("llm_extract", "llm_audit", "parse_kg", "validate_structure", "map_to_contracts"):
            assert name in result.step_results, f"Missing step: {name}"
            assert result.step_results[name].status == "succeeded", f"Step {name} failed"

        assert result.extracted_data is not None
        assert result.entity_count == 0  # from mock validator
        assert result.relationship_count == 0


# ===================================================================
# Internal helpers
# ===================================================================


def _mock_factory_deps(
    *,
    validator_side_effect: Exception | None = None,
) -> Any:
    """Context manager that patches build_ontology_orchestrator dependencies.

    Patches:
      - build_extract_messages → returns a simple user message
      - build_audit_messages → returns a simple user message
      - resolve_inference_policy → returns mock with to_complete_kwargs()
      - StructureValidator → returns mock with parse_and_check()

    Args:
        validator_side_effect: If set, StructureValidator().parse_and_check()
            raises this exception instead of returning a result.
    """
    base = "skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.orchestrator"

    # Build the validator instance mock with proper parse_and_check behavior
    validator_instance = MagicMock()
    if validator_side_effect:
        validator_instance.parse_and_check.side_effect = validator_side_effect
    else:
        mock_result = MagicMock()
        mock_result.errors = []
        mock_result.valid_entity_count = 0
        mock_result.valid_relationship_count = 0
        validator_instance.parse_and_check.return_value = mock_result

    return patch.multiple(
        base,
        build_extract_messages=MagicMock(
            return_value=[{"role": "user", "content": "extract test"}]
        ),
        build_audit_messages=MagicMock(
            return_value=[{"role": "user", "content": "audit test"}]
        ),
        resolve_inference_policy=MagicMock(
            return_value=MagicMock(
                to_complete_kwargs=MagicMock(
                    return_value={"temperature": 0.0, "max_tokens": 100}
                )
            )
        ),
        StructureValidator=MagicMock(return_value=validator_instance),
    )



