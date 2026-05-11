"""Unit tests for the citation extraction orchestrator.

Covers every component in ``orchestrator.py``:

- ``StepResult`` — immutable per-step trace record
- ``HaltOnError`` / ``ContinueOnError`` — error policy strategies
- ``ExtractionOrchestrator`` — generic step executor
- ``OrchestrationHook`` — lifecycle observer protocol
- ``CitationOrchestrationContext`` — concrete context for citation extraction
- ``LoggingOrchestrationHook`` — structured logging lifecycle hook
- ``build_citation_orchestrator`` — factory assembly
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.infrastructure.base_clients.llm.port import LlmResponse, LlmUsage  # type: ignore[import-untyped]
from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.orchestrator import (  # type: ignore[import-untyped]
    build_citation_orchestrator,
    CitationOrchestrationContext,
    ContinueOnError,
    ExtractionOrchestrator,
    HaltOnError,
    LoggingOrchestrationHook,
    OrchestrationContext,
    Step,
    StepResult,
)


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


@dataclass
class MockContext:
    """Minimal context implementing the ``OrchestrationContext`` protocol.

    Used in tests that do not need the full ``CitationOrchestrationContext``.
    """

    step_results: dict[str, StepResult] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


class StubLlm:
    """Simulates ``LlmPort.complete()`` with pre-defined responses."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = list(responses) if responses else []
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
        self.calls.append({
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": response_format,
            "extra_body": extra_body,
        })
        content = self._responses[idx] if idx < len(self._responses) else ""
        return LlmResponse(
            content=content,
            model=model,
            usage=LlmUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
            latency_ms=100,
            finish_reason="stop",
            metadata={},
        )


class StubLlmFailing:
    """Simulates an LLM that always raises an exception."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        model: str,
        messages: list[Any],
        **kwargs: Any,
    ) -> LlmResponse:
        self.calls.append({"model": model, "messages": messages, **kwargs})
        raise self._exc


class RecordingHook:
    """Hook that records lifecycle events for verification."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def on_started(self, step_name: str, ctx: OrchestrationContext) -> None:
        self.events.append({"event": "on_started", "step_name": step_name})

    def on_skipped(
        self,
        step_name: str,
        ctx: OrchestrationContext,
        reason: str,
    ) -> None:
        self.events.append({
            "event": "on_skipped",
            "step_name": step_name,
            "reason": reason,
        })

    def on_completed(
        self,
        step_name: str,
        ctx: OrchestrationContext,
        result: StepResult,
    ) -> None:
        self.events.append({
            "event": "on_completed",
            "step_name": step_name,
            "status": result.status,
        })

    def on_failed(
        self,
        step_name: str,
        ctx: OrchestrationContext,
        exc: Exception,
        will_halt: bool,
    ) -> None:
        self.events.append({
            "event": "on_failed",
            "step_name": step_name,
            "error": str(exc),
            "will_halt": will_halt,
        })


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_step(
    name: str,
    *,
    execute: Any = None,
    gate: Any = None,
    error_policy: Any = None,
) -> Step[Any]:
    """Convenience factory for ``Step`` instances in tests."""
    return Step(
        name=name,
        execute=execute if execute is not None else (lambda _ctx: None),
        gate=gate,
        error_policy=error_policy,
    )


# ===================================================================
# §1  StepResult
# ===================================================================


class TestStepResult:
    """``StepResult`` dataclass construction, defaults, and immutability."""

    def test_constructs_with_all_fields(self) -> None:
        """All ``StepResult`` fields can be set via the constructor."""
        result = StepResult(
            status="succeeded",
            duration_ms=42.5,
            attempt_count=3,
            error_class="ValueError",
            error_message="something went wrong",
            output_summary={"refs_extracted": 5},
        )
        assert result.status == "succeeded"
        assert result.duration_ms == 42.5
        assert result.attempt_count == 3
        assert result.error_class == "ValueError"
        assert result.error_message == "something went wrong"
        assert result.output_summary == {"refs_extracted": 5}

    def test_default_duration_ms(self) -> None:
        """``duration_ms`` defaults to ``0.0``."""
        result = StepResult(status="succeeded")
        assert result.duration_ms == 0.0

    def test_default_attempt_count(self) -> None:
        """``attempt_count`` defaults to ``1``."""
        result = StepResult(status="succeeded")
        assert result.attempt_count == 1

    def test_immutable(self) -> None:
        """``StepResult`` is frozen — attribute assignment raises."""
        result = StepResult(status="succeeded")
        with pytest.raises(AttributeError):
            result.status = "failed"


# ===================================================================
# §2  ErrorPolicy
# ===================================================================


class TestErrorPolicy:
    """Behaviour of ``HaltOnError`` and ``ContinueOnError``."""

    # -- HaltOnError --------------------------------------------------------

    def test_halt_on_error_returns_halt(self) -> None:
        """``HaltOnError.handle()`` returns ``\"halt\"``."""
        policy = HaltOnError()
        ctx = MockContext()
        decision = policy.handle(
            step_name="test", exc=ValueError("boom"), ctx=ctx,
        )
        assert decision == "halt"

    def test_halt_on_error_appends_to_ctx_errors(self) -> None:
        """``HaltOnError`` appends ``[step_name] message`` to ``ctx.errors``."""
        policy = HaltOnError()
        ctx = MockContext()
        policy.handle(
            step_name="test_step", exc=ValueError("boom"), ctx=ctx,
        )
        assert len(ctx.errors) == 1
        assert "[test_step] boom" in ctx.errors[0]

    # -- ContinueOnError ----------------------------------------------------

    def test_continue_on_error_returns_continue(self) -> None:
        """``ContinueOnError.handle()`` returns ``\"continue\"``."""
        policy = ContinueOnError()
        ctx = MockContext()
        decision = policy.handle(
            step_name="test", exc=ValueError("boom"), ctx=ctx,
        )
        assert decision == "continue"

    def test_continue_on_error_appends_to_ctx_errors(self) -> None:
        """``ContinueOnError`` appends ``[step_name] message`` to ``ctx.errors``."""
        policy = ContinueOnError()
        ctx = MockContext()
        policy.handle(
            step_name="test_step", exc=ValueError("boom"), ctx=ctx,
        )
        assert len(ctx.errors) == 1
        assert "[test_step] boom" in ctx.errors[0]


# ===================================================================
# §3  ExtractionOrchestrator
# ===================================================================


class TestExtractionOrchestrator:
    """``ExtractionOrchestrator`` orchestration mechanics."""

    def test_runs_all_steps_sequentially(self) -> None:
        """All steps are executed in declaration order."""
        execution_order: list[str] = []

        def _tracker(name: str) -> Any:
            def execute(_ctx: Any) -> None:
                execution_order.append(name)
            return execute

        steps = [
            _make_step("step_a", execute=_tracker("step_a")),
            _make_step("step_b", execute=_tracker("step_b")),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps)
        ctx = MockContext()
        orchestrator.run(ctx)

        assert execution_order == ["step_a", "step_b"]
        assert ctx.step_results["step_a"].status == "succeeded"
        assert ctx.step_results["step_b"].status == "succeeded"

    def test_skips_step_when_gate_returns_false(self) -> None:
        """Gate returning ``False`` produces a ``\"skipped\"`` result."""
        steps = [
            _make_step("step_a"),
            _make_step(
                "step_b",
                gate=lambda _ctx: False,
                execute=lambda _ctx: (_ for _ in ()).throw(
                    RuntimeError("should not be reached"),
                ),
            ),
            _make_step("step_c"),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps)
        ctx = MockContext()
        result = orchestrator.run(ctx)

        assert result.step_results["step_a"].status == "succeeded"
        assert result.step_results["step_b"].status == "skipped"
        assert result.step_results["step_c"].status == "succeeded"

    def test_halts_on_step_error(self) -> None:
        """``HaltOnError`` stops the orchestration on exception."""
        steps = [
            _make_step("step_a"),
            _make_step(
                "step_b",
                execute=lambda _ctx: (_ for _ in ()).throw(ValueError("boom")),
                error_policy=HaltOnError(),
            ),
            _make_step(
                "never_reached",
                execute=lambda _ctx: (_ for _ in ()).throw(
                    RuntimeError("should not be reached"),
                ),
            ),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps)
        ctx = MockContext()
        result = orchestrator.run(ctx)

        assert result.step_results["step_a"].status == "succeeded"
        assert result.step_results["step_b"].status == "failed"
        assert "never_reached" not in result.step_results

    def test_continues_on_step_error_with_continue_policy(self) -> None:
        """``ContinueOnError`` allows the orchestrator to proceed past a failure."""
        steps = [
            _make_step(
                name="failing",
                execute=lambda _ctx: (_ for _ in ()).throw(ValueError("boom")),
                error_policy=ContinueOnError(),
            ),
            _make_step(name="after_failure"),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps)
        ctx = MockContext()
        result = orchestrator.run(ctx)

        assert result.step_results["failing"].status == "failed"
        assert result.step_results["after_failure"].status == "succeeded"

    def test_records_duration_ms_per_step(self) -> None:
        """Each step result has a positive ``duration_ms``."""
        steps = [
            _make_step("step_a"),
            _make_step("step_b"),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps)
        ctx = MockContext()
        result = orchestrator.run(ctx)

        for name in ("step_a", "step_b"):
            assert result.step_results[name].duration_ms > 0

    def test_hook_on_started_called_for_each_step(self) -> None:
        """``on_started`` is called for every step before execution."""
        hook = RecordingHook()
        steps = [
            _make_step("step_a"),
            _make_step("step_b"),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps, hooks=[hook])
        orchestrator.run(MockContext())

        started = [e for e in hook.events if e["event"] == "on_started"]
        assert len(started) == 2
        assert started[0]["step_name"] == "step_a"
        assert started[1]["step_name"] == "step_b"

    def test_halts_on_gate_exception(self) -> None:
        """When a gate raises, orchestration halts and the step is marked failed."""
        steps = [
            _make_step("step_a"),
            _make_step(
                "step_b",
                gate=lambda _ctx: (_ for _ in ()).throw(ValueError("gate_error")),
            ),
            _make_step(
                "never_reached",
                execute=lambda _ctx: (_ for _ in ()).throw(
                    RuntimeError("should not be reached"),
                ),
            ),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps)
        ctx = MockContext()
        result = orchestrator.run(ctx)

        assert result.step_results["step_a"].status == "succeeded"
        assert result.step_results["step_b"].status == "failed"
        assert result.step_results["step_b"].error_class == "ValueError"
        assert result.step_results["step_b"].error_message == "gate_error"
        assert "never_reached" not in result.step_results

    def test_run_returns_mutated_context(self) -> None:
        """``run()`` returns the **same** context object (mutated in place)."""
        steps = [_make_step("step_a")]
        orchestrator = ExtractionOrchestrator(steps=steps)
        ctx = MockContext()
        result = orchestrator.run(ctx)

        assert result is ctx


# ===================================================================
# §4  OrchestrationHook
# ===================================================================


class TestOrchestrationHook:
    """Hook lifecycle event ordering and invocation."""

    def test_hook_lifecycle_events_in_order(self) -> None:
        """Events fire: ``on_started`` → execute → ``on_completed``."""
        hook = RecordingHook()
        steps = [_make_step("step_a")]
        orchestrator = ExtractionOrchestrator(steps=steps, hooks=[hook])
        orchestrator.run(MockContext())

        assert len(hook.events) == 2
        assert hook.events[0]["event"] == "on_started"
        assert hook.events[0]["step_name"] == "step_a"
        assert hook.events[1]["event"] == "on_completed"
        assert hook.events[1]["step_name"] == "step_a"

    def test_hook_on_failed_called_when_step_raises(self) -> None:
        """``on_failed`` is called when a step raises."""
        hook = RecordingHook()
        steps = [
            _make_step(
                name="failing",
                execute=lambda _ctx: (_ for _ in ()).throw(ValueError("boom")),
                error_policy=HaltOnError(),
            ),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps, hooks=[hook])
        orchestrator.run(MockContext())

        failed = [e for e in hook.events if e["event"] == "on_failed"]
        assert len(failed) == 1
        assert failed[0]["step_name"] == "failing"
        assert failed[0]["will_halt"] is True

    def test_hook_on_skipped_called_when_gate_false(self) -> None:
        """``on_skipped`` is called when the gate returns ``False``."""
        hook = RecordingHook()
        steps = [
            _make_step(
                name="skippable",
                gate=lambda _ctx: False,
            ),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps, hooks=[hook])
        orchestrator.run(MockContext())

        skipped = [e for e in hook.events if e["event"] == "on_skipped"]
        assert len(skipped) == 1
        assert skipped[0]["step_name"] == "skippable"
        assert skipped[0]["reason"] == "gate_false"

    def test_multiple_hooks_all_called(self) -> None:
        """All registered hooks receive lifecycle events."""
        hook1 = RecordingHook()
        hook2 = RecordingHook()
        steps = [_make_step("step_a")]
        orchestrator = ExtractionOrchestrator(steps=steps, hooks=[hook1, hook2])
        orchestrator.run(MockContext())

        assert len(hook1.events) == 2
        assert len(hook2.events) == 2

    def test_hook_receives_correct_context(self) -> None:
        """Hook receives the same context object that the orchestrator mutates."""
        captured: list[Any] = []

        class CapturingHook:
            def on_started(
                self,
                step_name: str,
                ctx: OrchestrationContext,
            ) -> None:
                captured.append(ctx)

            def on_skipped(
                self,
                step_name: str,
                ctx: OrchestrationContext,
                reason: str,
            ) -> None:
                pass

            def on_completed(
                self,
                step_name: str,
                ctx: OrchestrationContext,
                result: StepResult,
            ) -> None:
                pass

            def on_failed(
                self,
                step_name: str,
                ctx: OrchestrationContext,
                exc: Exception,
                will_halt: bool,
            ) -> None:
                pass

        steps = [_make_step("step_a")]
        orchestrator = ExtractionOrchestrator(
            steps=steps, hooks=[CapturingHook()],
        )
        ctx = MockContext()
        orchestrator.run(ctx)

        assert captured[0] is ctx

    def test_hook_on_failed_with_will_halt_false(self) -> None:
        """``on_failed`` receives ``will_halt=False`` with ``ContinueOnError``."""
        hook = RecordingHook()
        steps = [
            _make_step(
                name="failing",
                execute=lambda _ctx: (_ for _ in ()).throw(ValueError("boom")),
                error_policy=ContinueOnError(),
            ),
        ]
        orchestrator = ExtractionOrchestrator(steps=steps, hooks=[hook])
        orchestrator.run(MockContext())

        failed = [e for e in hook.events if e["event"] == "on_failed"]
        assert len(failed) == 1
        assert failed[0]["will_halt"] is False


# ===================================================================
# §5  CitationOrchestrationContext
# ===================================================================


class TestCitationOrchestrationContext:
    """``CitationOrchestrationContext`` fields and defaults."""

    def test_has_input_fields(self) -> None:
        """All required input fields can be set via the constructor."""
        ctx = CitationOrchestrationContext(
            paper_id="test-123",
            chunk_index=0,
            chunk_text="Some reference text here.",
            model_name="gpt-4o",
            use_guided_decoding=True,
        )
        assert ctx.paper_id == "test-123"
        assert ctx.chunk_index == 0
        assert ctx.chunk_text == "Some reference text here."
        assert ctx.model_name == "gpt-4o"
        assert ctx.use_guided_decoding is True

    def test_has_intermediate_fields_with_defaults(self) -> None:
        """``llm_response`` defaults to ``None``; ``parsed_refs`` to ``[]``."""
        ctx = CitationOrchestrationContext()
        assert ctx.llm_response is None
        assert ctx.parsed_refs == []

    def test_has_trace_fields_with_defaults(self) -> None:
        """``step_results`` defaults to ``{}``; ``errors`` to ``[]``."""
        ctx = CitationOrchestrationContext()
        assert ctx.step_results == {}
        assert ctx.errors == []

    def test_default_paper_id_is_empty_string(self) -> None:
        """Default ``paper_id`` is ``\"\"``."""
        ctx = CitationOrchestrationContext()
        assert ctx.paper_id == ""

    def test_default_chunk_index_is_zero(self) -> None:
        """Default ``chunk_index`` is ``0``."""
        ctx = CitationOrchestrationContext()
        assert ctx.chunk_index == 0

    def test_can_set_llm_response_after_construction(self) -> None:
        """``llm_response`` can be set post-construction (it is mutable)."""
        ctx = CitationOrchestrationContext()
        response = {"content": "test", "model": "gpt-4o"}
        ctx.llm_response = response
        assert ctx.llm_response == response

    def test_can_append_to_parsed_refs(self) -> None:
        """``parsed_refs`` list supports append."""
        ctx = CitationOrchestrationContext()
        ctx.parsed_refs.append({"reference_id": "ref-1"})
        assert len(ctx.parsed_refs) == 1

    def test_can_append_to_errors(self) -> None:
        """``errors`` list supports append."""
        ctx = CitationOrchestrationContext()
        ctx.errors.append("something went wrong")
        assert len(ctx.errors) == 1


# ===================================================================
# §6  LoggingOrchestrationHook
# ===================================================================


class TestLoggingOrchestrationHook:
    """Structured lifecycle event emission."""

    # -- on_started ---------------------------------------------------------

    def test_emit_started_event(self) -> None:
        """``on_started`` emits a ``stage5_citation_extraction_chunk_started`` event."""
        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction"
            ".citation_extraction.orchestrator.logger",
        ) as mock_logger:
            hook = LoggingOrchestrationHook(
                paper_id="paper-001", pipeline_run_id="run-001",
            )
            ctx = CitationOrchestrationContext()
            hook.on_started("llm_extract", ctx)

        mock_logger.info.assert_called_once()
        extra = mock_logger.info.call_args[1]["extra"]
        assert extra["event"] == "stage5_citation_extraction_chunk_started"
        assert extra["status"] == "started"
        assert extra["paper_id"] == "paper-001"

    # -- on_completed -------------------------------------------------------

    def test_emit_completed_event(self) -> None:
        """``on_completed`` emits a completed event with duration and attempt count."""
        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction"
            ".citation_extraction.orchestrator.logger",
        ) as mock_logger:
            hook = LoggingOrchestrationHook(
                paper_id="paper-001", pipeline_run_id="run-001",
            )
            ctx = CitationOrchestrationContext()
            result = StepResult(status="succeeded", duration_ms=42.5)
            hook.on_completed("llm_extract", ctx, result)

        mock_logger.info.assert_called_once()
        extra = mock_logger.info.call_args[1]["extra"]
        assert extra["event"] == "stage5_citation_extraction_chunk_completed"
        assert extra["status"] == "completed"
        assert extra["duration_ms"] == 42.5
        assert extra["attempt_count"] == 1

    def test_emit_completed_event_validate_step(self) -> None:
        """``on_completed`` for the ``validate`` step uses ``_chunk_validated`` event name."""
        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction"
            ".citation_extraction.orchestrator.logger",
        ) as mock_logger:
            hook = LoggingOrchestrationHook(paper_id="paper-001")
            ctx = CitationOrchestrationContext()
            result = StepResult(status="succeeded", duration_ms=10.0)
            hook.on_completed("validate", ctx, result)

        extra = mock_logger.info.call_args[1]["extra"]
        assert extra["event"] == "stage5_citation_extraction_chunk_validated"

    # -- on_failed ----------------------------------------------------------

    def test_emit_failed_event(self) -> None:
        """``on_failed`` emits an error event with ``error_class`` and ``error_message``."""
        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction"
            ".citation_extraction.orchestrator.logger",
        ) as mock_logger:
            hook = LoggingOrchestrationHook(paper_id="paper-001")
            ctx = CitationOrchestrationContext()
            exc = ValueError("invalid JSON output")
            hook.on_failed("validate", ctx, exc, will_halt=True)

        mock_logger.error.assert_called_once()
        extra = mock_logger.error.call_args[1]["extra"]
        assert extra["event"] == "stage5_citation_extraction_chunk_failed"
        assert extra["status"] == "failed"
        assert extra["error_class"] == "ValueError"
        assert extra["error_message"] == "invalid JSON output"
        assert extra["will_halt"] is True

    def test_emit_failed_event_with_continue(self) -> None:
        """``on_failed`` emits ``will_halt=False`` when policy continues."""
        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction"
            ".citation_extraction.orchestrator.logger",
        ) as mock_logger:
            hook = LoggingOrchestrationHook(paper_id="paper-001")
            ctx = CitationOrchestrationContext()
            exc = RuntimeError("non-critical error")
            hook.on_failed("metrics", ctx, exc, will_halt=False)

        extra = mock_logger.error.call_args[1]["extra"]
        assert extra["will_halt"] is False

    # -- on_skipped ---------------------------------------------------------

    def test_emit_skipped_event(self) -> None:
        """``on_skipped`` emits a lifecycle event with a ``reason`` field."""
        with patch(
            "skg_pipeline.modules.stage5_semantic_extraction"
            ".citation_extraction.orchestrator.logger",
        ) as mock_logger:
            hook = LoggingOrchestrationHook(paper_id="paper-001")
            ctx = CitationOrchestrationContext()
            hook.on_skipped("llm_fix", ctx, "gate_false")

        mock_logger.info.assert_called_once()
        extra = mock_logger.info.call_args[1]["extra"]
        assert extra["event"] == "citation_step_llm_fix_skipped"
        assert extra["status"] == "skipped"
        assert extra["reason"] == "gate_false"

    # -- _extra helper ------------------------------------------------------

    def test_hook_extra_contains_paper_id_and_run_id(self) -> None:
        """``_extra()`` dict contains ``paper_id``, ``run_id``, ``step_name``, ``event``."""
        hook = LoggingOrchestrationHook(
            paper_id="paper-xyz",
            pipeline_run_id="run-123",
        )
        extra = hook._extra("llm_extract", event="test_event")
        assert extra.get("paper_id") == "paper-xyz"
        assert extra.get("run_id") == "run-123"
        assert extra.get("step_name") == "llm_extract"
        assert extra.get("event") == "test_event"


# ===================================================================
# §7  build_citation_orchestrator factory
# ===================================================================


# -- Valid JSON payload used across factory tests ---------------------------

_VALID_JSON = (
    '{"extracted_references": ['
    '{'
    '"reference_id": "r1", '
    '"audit_info": {"raw_text": "test", "confidence": "High"}, '
    '"paper_info": {"authors": ["Doe"], "has_et_al": false}, '
    '"venue": {"name": "NeurIPS"}, '
    '"identifiers": {}'
    "}"
    "]}"
)

_LLM_EXTRACT_ARGS = {"temperature": 0.0, "max_tokens": 2048}


def _mock_policy() -> MagicMock:
    """Return a ``MagicMock`` that behaves like ``LlmInferencePolicy``."""
    policy = MagicMock()
    policy.to_complete_kwargs.return_value = dict(_LLM_EXTRACT_ARGS)
    return policy


def _patch_factory() -> Any:
    """Context manager that patches ``resolve_inference_policy``."""
    return patch(
        "skg_pipeline.modules.stage5_semantic_extraction"
        ".citation_extraction.orchestrator.resolve_inference_policy",
    )


class TestBuildCitationOrchestrator:
    """Factory function ``build_citation_orchestrator``."""

    def test_returns_extraction_orchestrator(self) -> None:
        """Factory returns an ``ExtractionOrchestrator`` instance."""
        llm = StubLlm([_VALID_JSON])

        with _patch_factory() as mock_resolve:
            mock_resolve.return_value = _mock_policy()
            orchestrator = build_citation_orchestrator(
                llm=llm,
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
                paper_id="test-001",
                run_id="run-001",
            )

        assert isinstance(orchestrator, ExtractionOrchestrator)

    def test_has_two_steps(self) -> None:
        """Factory produces an orchestrator with exactly two steps."""
        llm = StubLlm([_VALID_JSON])

        with _patch_factory() as mock_resolve:
            mock_resolve.return_value = _mock_policy()
            orchestrator = build_citation_orchestrator(
                llm=llm,
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
                paper_id="test-001",
                run_id="run-001",
            )

        assert len(orchestrator._steps) == 2

    def test_steps_have_halt_on_error(self) -> None:
        """Both steps use ``HaltOnError`` as their error policy."""
        llm = StubLlm([_VALID_JSON])

        with _patch_factory() as mock_resolve:
            mock_resolve.return_value = _mock_policy()
            orchestrator = build_citation_orchestrator(
                llm=llm,
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
                paper_id="test-001",
                run_id="run-001",
            )

        for step in orchestrator._steps:
            assert isinstance(step.error_policy, HaltOnError)

    def test_steps_have_no_gate(self) -> None:
        """Both steps have ``gate=None`` (always run)."""
        llm = StubLlm([_VALID_JSON])

        with _patch_factory() as mock_resolve:
            mock_resolve.return_value = _mock_policy()
            orchestrator = build_citation_orchestrator(
                llm=llm,
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
                paper_id="test-001",
                run_id="run-001",
            )

        for step in orchestrator._steps:
            assert step.gate is None

    def test_step_names_are_correct(self) -> None:
        """The two steps are named ``\"llm_extract\"`` and ``\"validate\"``."""
        llm = StubLlm([_VALID_JSON])

        with _patch_factory() as mock_resolve:
            mock_resolve.return_value = _mock_policy()
            orchestrator = build_citation_orchestrator(
                llm=llm,
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
                paper_id="test-001",
                run_id="run-001",
            )

        assert orchestrator._steps[0].name == "llm_extract"
        assert orchestrator._steps[1].name == "validate"

    def test_resolves_policy(self) -> None:
        """``resolve_inference_policy`` is called with ``\"citation_extraction\"``."""
        llm = StubLlm([_VALID_JSON])

        with _patch_factory() as mock_resolve:
            mock_resolve.return_value = _mock_policy()
            build_citation_orchestrator(
                llm=llm,
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
                paper_id="test-001",
                run_id="run-001",
            )

        mock_resolve.assert_called_once_with("citation_extraction")

    def test_build_orchestrator_runs_llm_extract_then_validate(self) -> None:
        """Integration-style: build + run with mock LLM and mock parser."""
        llm = StubLlm([_VALID_JSON])

        with (
            _patch_factory() as mock_resolve,
            patch(
                "skg_pipeline.modules.stage5_semantic_extraction"
                ".citation_extraction.orchestrator.OutputParser",
            ) as mock_parser_cls,
        ):
            mock_resolve.return_value = _mock_policy()

            mock_parser = MagicMock()
            mock_parser.parse_and_validate.return_value = [
                {"reference_id": "r1", "paper_info": {"title": "Deep Learning"}},
            ]
            mock_parser_cls.return_value = mock_parser

            orchestrator = build_citation_orchestrator(
                llm=llm,
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
                paper_id="test-001",
                run_id="run-001",
            )

            ctx = CitationOrchestrationContext(
                paper_id="test-001",
                chunk_index=0,
                chunk_text="Some reference text about Deep Learning.",
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
            )
            result = orchestrator.run(ctx)

        # Both steps succeeded
        assert result.step_results["llm_extract"].status == "succeeded"
        assert result.step_results["validate"].status == "succeeded"

        # LLM was called once
        assert len(llm.calls) == 1

        # Parser was invoked
        mock_parser.parse_and_validate.assert_called_once()

        # Parsed refs are populated
        assert len(result.parsed_refs) == 1
        assert result.parsed_refs[0]["paper_info"]["title"] == "Deep Learning"

        # LLM response stored in context
        assert result.llm_response is not None
        assert result.llm_response["model"] == "qwen3.6-27b"

    def test_build_orchestrator_fails_on_llm_error(self) -> None:
        """When the LLM raises, ``HaltOnError`` stops orchestration."""
        llm = StubLlmFailing(ValueError("LLM unavailable"))

        with _patch_factory() as mock_resolve:
            mock_resolve.return_value = _mock_policy()
            orchestrator = build_citation_orchestrator(
                llm=llm,
                model_name="qwen3.6-27b",
                use_guided_decoding=False,
                paper_id="test-001",
                run_id="run-001",
            )

            ctx = CitationOrchestrationContext(
                paper_id="test-001",
                chunk_index=0,
                chunk_text="Some text.",
                model_name="qwen3.6-27b",
            )
            result = orchestrator.run(ctx)

        assert result.step_results["llm_extract"].status == "failed"
        assert result.step_results["llm_extract"].error_class == "ValueError"
        assert "validate" not in result.step_results

    def test_build_orchestrator_with_guided_decoding(self) -> None:
        """``use_guided_decoding=True`` injects ``response_format``."""
        llm = StubLlm([_VALID_JSON])

        with _patch_factory() as mock_resolve:
            mock_resolve.return_value = _mock_policy()
            orchestrator = build_citation_orchestrator(
                llm=llm,
                model_name="qwen3.6-27b",
                use_guided_decoding=True,
                paper_id="test-001",
                run_id="run-001",
            )

            ctx = CitationOrchestrationContext(
                paper_id="test-001",
                chunk_index=0,
                chunk_text="Some text.",
                model_name="qwen3.6-27b",
                use_guided_decoding=True,
            )
            orchestrator.run(ctx)

        assert len(llm.calls) == 1
        response_format = llm.calls[0]["response_format"]
        assert response_format is not None
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["name"] == "citation-extract"
        assert "schema" in response_format["json_schema"]
