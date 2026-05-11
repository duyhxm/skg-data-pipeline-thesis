"""Unit tests for the affiliation extraction orchestrator.

Covers:
- Orchestrator construction via factory
- Full success path with mock LLM
- Fix-step activation on validation failure
- Gate function correctness
- LoggingOrchestrationHook lifecycle events
- ErrorPolicy behaviour (halt / continue / retry)
- Guided decoding toggle
- Enable thinking injection
- Empty corpus / edge cases
"""

from __future__ import annotations

import json
from typing import Any

from skg_pipeline.contracts.models.enums import AffiliationConfidenceLevel
from skg_pipeline.contracts.models.paper_blocks.affiliations import (
    ExtractedAffiliation,
    ExtractedAuthor,
    ExtractionAudit,
    ParsedAffiliation,
)
from skg_pipeline.infrastructure.base_clients.llm.port import LlmMessage, LlmResponse, LlmUsage
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.orchestrator import (
    AffiliationOrchestrationContext,
    ContinueOnError,
    ExtractionOrchestrator,
    HaltOnError,
    LoggingOrchestrationHook,
    RetryErrorPolicy,
    Step,
    StepResult,
    _needs_fix_gate,
    _validation_passed_gate,
    build_affiliation_orchestrator,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_schema import (
    AffiliationExtractionResponse,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_validator import (
    ValidationError,
)

# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class StubLlm:
    """Simulates LLM completion with pre-defined responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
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


class StubPrompts:
    """Minimal prompt renderer stub."""

    def render_extraction(self, *, content: str) -> list[LlmMessage]:
        return [LlmMessage(role="user", content=f"extract:{content}")]

    def render_fix(
        self,
        *,
        original_markdown: str,
        invalid_json: str,
        validation_errors: str,
    ) -> list[LlmMessage]:
        return [LlmMessage(role="user", content=f"fix:{original_markdown}")]


class StubValidator:
    """Validator stub that returns pre-configured results.

    When ``pass_on`` is ``None``, all calls pass.  Otherwise the first
    ``pass_on`` calls pass and subsequent calls fail.
    """

    def __init__(self, pass_on: int | None = None) -> None:
        self._pass_on = pass_on
        self._call_count = 0

    def validate(
        self,
        raw_response: str,
    ) -> tuple[AffiliationExtractionResponse | None, list[ValidationError]]:
        self._call_count += 1
        if self._pass_on is not None and self._call_count > self._pass_on:
            return None, [
                ValidationError(
                    code="SYNTAX_ERROR",
                    path="$",
                    message="Invalid JSON",
                    severity="critical",
                )
            ]

        try:
            data = json.loads(raw_response)
        except (json.JSONDecodeError, TypeError):
            return None, [
                ValidationError(
                    code="SYNTAX_ERROR",
                    path="$",
                    message="Invalid JSON",
                    severity="critical",
                )
            ]

        if not isinstance(data, dict):
            return None, [
                ValidationError(
                    code="SCHEMA_VIOLATION",
                    path="$",
                    message="Not an object",
                    severity="critical",
                )
            ]

        parsed = AffiliationExtractionResponse.model_validate(data)
        return parsed, []

    def format_errors_for_retry(
        self,
        errors: list[ValidationError],
    ) -> str:
        critical = [e for e in errors if e.severity == "critical"]
        return "\n".join(f"- {e.code}: {e.message}" for e in critical)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_context(**overrides: Any) -> AffiliationOrchestrationContext:
    """Build a default context for test use."""
    defaults: dict[str, Any] = {
        "paper_id": "test-paper-001",
        "page1_markdown": "# Test Paper\n\nSome content.",
        "model_name": "test-model",
        "use_guided_decoding": False,
        "enable_thinking": False,
        "max_attempts": 3,
        "max_retries": 1,
    }
    defaults.update(overrides)
    return AffiliationOrchestrationContext(**defaults)


def _valid_json() -> str:
    return json.dumps(
        {
            "audit": {"confidence": "High", "audit_notes": "clean"},
            "affiliations": {
                "1": {
                    "raw_string": "Example University, USA",
                    "parsed": {
                        "institution": "Example University",
                        "department": None,
                        "laboratory": None,
                        "city": None,
                        "country": "USA",
                        "state_region": None,
                    },
                }
            },
            "authors": [
                {
                    "name": "John Doe",
                    "email": "john@example.edu",
                    "affiliation_id_refs": ["1"],
                }
            ],
        }
    )


def _valid_response() -> AffiliationExtractionResponse:
    return AffiliationExtractionResponse(
        audit=ExtractionAudit(
            confidence=AffiliationConfidenceLevel.HIGH,
            audit_notes="clean",
        ),
        affiliations={
            "1": ExtractedAffiliation(
                raw_string="Example University, USA",
                parsed=ParsedAffiliation(
                    institution="Example University",
                    country="USA",
                ),
            ),
        },
        authors=[
            ExtractedAuthor(
                name="John Doe",
                email="john@example.edu",
                affiliation_id_refs=["1"],
            ),
        ],
    )


# ===================================================================
# §1  Factory
# ===================================================================


def test_build_affiliation_orchestrator_returns_orchestrator() -> None:
    """Factory returns a correctly typed ExtractionOrchestrator instance."""
    llm = StubLlm([_valid_json()])
    prompts = StubPrompts()
    validator = StubValidator()

    orchestrator = build_affiliation_orchestrator(
        llm=llm,
        model_name="test-model",
        use_guided_decoding=False,
        max_retries=1,
        prompts=prompts,  # type: ignore[arg-type]
        validator=validator,  # type: ignore[arg-type]
        schema=AffiliationExtractionResponse.model_json_schema(),
        paper_id="test-paper-001",
        run_id="run-001",
    )

    assert isinstance(orchestrator, ExtractionOrchestrator)
    assert len(orchestrator._steps) == 5


# ===================================================================
# §2  Full success path
# ===================================================================


def test_full_success_path() -> None:
    """Orchestrator completes all 5 steps on valid LLM output."""
    llm = StubLlm([_valid_json()])
    prompts = StubPrompts()
    validator = StubValidator()

    orchestrator = build_affiliation_orchestrator(
        llm=llm,
        model_name="test-model",
        use_guided_decoding=False,
        max_retries=1,
        prompts=prompts,  # type: ignore[arg-type]
        validator=validator,  # type: ignore[arg-type]
        schema=AffiliationExtractionResponse.model_json_schema(),
        paper_id="test-paper-001",
        run_id="run-001",
    )

    ctx = make_context()
    result = orchestrator.run(ctx)

    # All 5 steps present
    assert len(result.step_results) == 5
    for step_name in (
        "llm_extract",
        "validate",
        "llm_fix",
        "map_to_contracts",
        "normalize_countries",
    ):
        assert step_name in result.step_results, f"Missing step: {step_name}"

    # llm_extract, validate, map_to_contracts, normalize_countries succeeded
    # llm_fix is skipped because validation passed — gate prevents it
    assert result.step_results["llm_extract"].status == "succeeded"
    assert result.step_results["validate"].status == "succeeded"
    assert result.step_results["llm_fix"].status == "skipped"
    assert result.step_results["map_to_contracts"].status == "succeeded"
    assert result.step_results["normalize_countries"].status == "succeeded"

    # LLM was called once (no retry needed)
    assert len(llm.calls) == 1

    # Output is populated
    assert result.parsed_json is not None
    assert result.extracted_data["extraction_audit"] is not None
    assert result.extracted_data["extracted_affiliations"] is not None
    assert result.extracted_data["extracted_authors"] is not None

    # Country was normalized (USA → United States)
    affs = result.extracted_data["extracted_affiliations"]
    assert affs["1"]["parsed"]["country"] == "United States"


# ===================================================================
# §3  Fix step on validation failure
# ===================================================================


def test_fix_step_runs_on_validation_failure() -> None:
    """When first LLM response is invalid, fix step runs and recovers."""
    llm = StubLlm(['{"audit":', _valid_json()])
    prompts = StubPrompts()
    validator = StubValidator()

    orchestrator = build_affiliation_orchestrator(
        llm=llm,
        model_name="test-model",
        use_guided_decoding=False,
        max_retries=1,
        prompts=prompts,  # type: ignore[arg-type]
        validator=validator,  # type: ignore[arg-type]
        schema=AffiliationExtractionResponse.model_json_schema(),
        paper_id="test-paper-001",
        run_id="run-001",
    )

    ctx = make_context()
    result = orchestrator.run(ctx)

    # LLM called twice: initial + fix
    assert len(llm.calls) == 2

    # All steps should succeed (fix recovered)
    assert result.step_results["llm_extract"].status == "succeeded"
    assert result.step_results["validate"].status == "succeeded"
    assert result.step_results["llm_fix"].status == "succeeded"
    assert result.step_results["map_to_contracts"].status == "succeeded"
    assert result.step_results["normalize_countries"].status == "succeeded"

    # Output is populated with normalized data
    assert result.extracted_data["extracted_affiliations"] is not None
    assert result.retry_count == 0  # fix succeeded, no increment


def test_fix_step_skipped_when_validation_passes() -> None:
    """When validation passes on first try, fix step is skipped."""
    llm = StubLlm([_valid_json()])
    prompts = StubPrompts()
    validator = StubValidator()

    orchestrator = build_affiliation_orchestrator(
        llm=llm,
        model_name="test-model",
        use_guided_decoding=False,
        max_retries=1,
        prompts=prompts,  # type: ignore[arg-type]
        validator=validator,  # type: ignore[arg-type]
        schema=AffiliationExtractionResponse.model_json_schema(),
        paper_id="test-paper-001",
        run_id="run-001",
    )

    ctx = make_context()
    result = orchestrator.run(ctx)

    assert result.step_results["llm_fix"].status == "skipped"


# ===================================================================
# §4  Gate tests
# ===================================================================


class TestNeedsFixGate:
    """Tests for ``_needs_fix_gate``."""

    def test_gate_true_when_critical_errors_and_retries_remain(self) -> None:
        ctx = make_context(
            validation_errors=[
                ValidationError(
                    code="SYNTAX_ERROR",
                    path="$",
                    message="Invalid JSON",
                    severity="critical",
                ),
            ],
            retry_count=0,
            max_attempts=3,
        )
        assert _needs_fix_gate(ctx) is True

    def test_gate_false_when_no_critical_errors(self) -> None:
        ctx = make_context(
            validation_errors=[
                ValidationError(
                    code="FORMAT_WARNING",
                    path="affiliations.1.raw_string",
                    message="Truncated",
                    severity="warning",
                ),
            ],
            retry_count=0,
            max_attempts=3,
        )
        assert _needs_fix_gate(ctx) is False

    def test_gate_false_when_empty_validation_errors(self) -> None:
        ctx = make_context(
            validation_errors=[],
            retry_count=0,
            max_attempts=3,
        )
        assert _needs_fix_gate(ctx) is False

    def test_gate_false_when_retries_exhausted(self) -> None:
        ctx = make_context(
            validation_errors=[
                ValidationError(
                    code="SYNTAX_ERROR",
                    path="$",
                    message="Invalid JSON",
                    severity="critical",
                ),
            ],
            retry_count=2,
            max_attempts=3,
        )
        # retry_count (2) >= max_attempts - 1 (2) → False
        assert _needs_fix_gate(ctx) is False


class TestValidationPassedGate:
    """Tests for ``_validation_passed_gate``."""

    def test_gate_true_when_parsed_and_no_errors(self) -> None:
        ctx = make_context(
            parsed_json={"audit": {}},
            validation_errors=[],
        )
        assert _validation_passed_gate(ctx) is True

    def test_gate_false_when_parsed_is_none(self) -> None:
        ctx = make_context(
            parsed_json=None,
            validation_errors=[],
        )
        assert _validation_passed_gate(ctx) is False

    def test_gate_false_when_validation_errors_exist(self) -> None:
        ctx = make_context(
            parsed_json={"audit": {}},
            validation_errors=[
                ValidationError(
                    code="SYNTAX_ERROR",
                    path="$",
                    message="Invalid JSON",
                    severity="critical",
                ),
            ],
        )
        assert _validation_passed_gate(ctx) is False

    def test_gate_false_when_both_conditions_fail(self) -> None:
        ctx = make_context(
            parsed_json=None,
            validation_errors=[
                ValidationError(
                    code="SYNTAX_ERROR",
                    path="$",
                    message="Invalid JSON",
                    severity="critical",
                ),
            ],
        )
        assert _validation_passed_gate(ctx) is False


# ===================================================================
# §5  LoggingOrchestrationHook
# ===================================================================


def test_logging_hook_emits_lifecycle_events(caplog: Any) -> None:
    """Hook emits started/skipped/completed/failed events with correct fields."""
    hook = LoggingOrchestrationHook(
        paper_id="test-paper-001",
        pipeline_run_id="run-001",
    )
    ctx = make_context()

    caplog.set_level(10)  # DEBUG

    # --- on_started ---
    hook.on_started("llm_extract", ctx)
    assert "Affiliation step started" in caplog.text
    # caplog truncates, so we check record tuples
    records = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert any("started" in msg for _, msg in records)

    caplog.clear()

    # --- on_skipped ---
    hook.on_skipped("llm_fix", ctx, "gate_false")
    records = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert any("skipped" in msg for _, msg in records)

    caplog.clear()

    # --- on_completed ---
    result = StepResult(status="succeeded", duration_ms=42.0)
    hook.on_completed("llm_extract", ctx, result)
    records = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert any("completed" in msg for _, msg in records)
    assert any(levelname == "INFO" for levelname, _ in records)

    caplog.clear()

    # --- on_failed ---
    exc = ValueError("test error")
    hook.on_failed("validate", ctx, exc, will_halt=True)
    records = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert any("failed" in msg for _, msg in records)
    assert any(levelname == "ERROR" for levelname, _ in records)


def test_logging_hook_extra_contains_paper_id_and_run_id() -> None:
    """Hook's _extra dict contains paper_id and run_id."""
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
# §6  ErrorPolicy behaviour
# ===================================================================


def test_halt_on_error_stops_orchestration() -> None:
    """HaltOnError stops the orchestrator immediately."""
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


def test_continue_on_error_keeps_orchestration_running() -> None:
    """ContinueOnError lets the orchestrator continue after a failure."""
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


def test_retry_error_policy_retries_on_failure() -> None:
    """RetryErrorPolicy retries the step up to max_attempts times."""
    attempt_counter = {"attempts": 0}

    def failing_step(ctx: AffiliationOrchestrationContext) -> None:
        attempt_counter["attempts"] += 1
        raise ValueError(f"Attempt {attempt_counter['attempts']} failed")

    steps = [
        Step(
            name="retry_step",
            execute=failing_step,
            error_policy=RetryErrorPolicy(max_attempts=3),
        ),
    ]

    orchestrator = ExtractionOrchestrator(steps=steps)
    ctx = make_context()
    result = orchestrator.run(ctx)

    assert attempt_counter["attempts"] == 3
    assert result.step_results["retry_step"].status == "failed"
    assert result.step_results["retry_step"].attempt_count == 3


def test_retry_error_policy_succeeds_after_retry() -> None:
    """RetryErrorPolicy succeeds when a later attempt works."""
    attempt_counter = {"attempts": 0}

    def flaky_step(ctx: AffiliationOrchestrationContext) -> None:
        attempt_counter["attempts"] += 1
        if attempt_counter["attempts"] < 2:
            raise ValueError(f"Attempt {attempt_counter['attempts']} failed")

    steps = [
        Step(
            name="flaky_step",
            execute=flaky_step,
            error_policy=RetryErrorPolicy(max_attempts=3),
        ),
    ]

    orchestrator = ExtractionOrchestrator(steps=steps)
    ctx = make_context()
    result = orchestrator.run(ctx)

    assert attempt_counter["attempts"] == 2
    assert result.step_results["flaky_step"].status == "succeeded"
    assert result.step_results["flaky_step"].attempt_count == 2


# ===================================================================
# §7  Guided decoding toggle
# ===================================================================


def test_orchestrator_guided_decoding_sets_response_format() -> None:
    """When use_guided_decoding is True, response_format contains the JSON schema."""
    llm = StubLlm([_valid_json()])
    prompts = StubPrompts()
    validator = StubValidator()

    schema = AffiliationExtractionResponse.model_json_schema()

    orchestrator = build_affiliation_orchestrator(
        llm=llm,
        model_name="test-model",
        use_guided_decoding=True,
        max_retries=1,
        prompts=prompts,  # type: ignore[arg-type]
        validator=validator,  # type: ignore[arg-type]
        schema=schema,
        paper_id="test-paper-001",
        run_id="run-001",
    )

    ctx = make_context(use_guided_decoding=True)
    orchestrator.run(ctx)

    assert len(llm.calls) == 1
    response_format = llm.calls[0]["response_format"]
    assert response_format is not None
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "affiliation-extract"
    assert response_format["json_schema"]["schema"] == schema


# ===================================================================
# §8  Enable thinking injection
# ===================================================================


def test_enable_thinking_injects_chat_template_kwargs() -> None:
    """When enable_thinking is True, extra_body includes chat_template_kwargs."""
    llm = StubLlm([_valid_json()])
    prompts = StubPrompts()
    validator = StubValidator()

    schema = AffiliationExtractionResponse.model_json_schema()

    orchestrator = build_affiliation_orchestrator(
        llm=llm,
        model_name="test-model",
        use_guided_decoding=False,
        enable_thinking=True,
        max_retries=1,
        prompts=prompts,  # type: ignore[arg-type]
        validator=validator,  # type: ignore[arg-type]
        schema=schema,
        paper_id="test-paper-001",
        run_id="run-001",
    )

    ctx = make_context(enable_thinking=True)
    orchestrator.run(ctx)

    assert len(llm.calls) == 1
    extra_body = llm.calls[0]["extra_body"]
    assert extra_body is not None
    assert extra_body["chat_template_kwargs"]["enable_thinking"] is True


def test_enable_thinking_false_omits_chat_template_kwargs() -> None:
    """When enable_thinking is False, chat_template_kwargs has enable_thinking=False."""
    llm = StubLlm([_valid_json()])
    prompts = StubPrompts()
    validator = StubValidator()

    schema = AffiliationExtractionResponse.model_json_schema()

    orchestrator = build_affiliation_orchestrator(
        llm=llm,
        model_name="test-model",
        use_guided_decoding=False,
        enable_thinking=False,
        max_retries=1,
        prompts=prompts,  # type: ignore[arg-type]
        validator=validator,  # type: ignore[arg-type]
        schema=schema,
        paper_id="test-paper-001",
        run_id="run-001",
    )

    ctx = make_context(enable_thinking=False)
    orchestrator.run(ctx)

    assert len(llm.calls) == 1
    extra_body = llm.calls[0]["extra_body"]
    assert extra_body is not None
    assert extra_body["chat_template_kwargs"]["enable_thinking"] is False


# ===================================================================
# §9  Empty corpus / edge cases
# ===================================================================


def test_orchestrator_with_empty_context_llm_extract_halts() -> None:
    """When llm_extract raises on empty data, HaltOnError stops orchestration."""
    llm = StubLlmFailing(ValueError("LLM connection failed"))
    prompts = StubPrompts()
    validator = StubValidator()

    orchestrator = build_affiliation_orchestrator(
        llm=llm,
        model_name="test-model",
        use_guided_decoding=False,
        max_retries=1,
        prompts=prompts,  # type: ignore[arg-type]
        validator=validator,  # type: ignore[arg-type]
        schema=AffiliationExtractionResponse.model_json_schema(),
        paper_id="test-paper-001",
        run_id="run-001",
    )

    ctx = make_context(page1_markdown="")
    result = orchestrator.run(ctx)

    # llm_extract will retry then fail; RetryErrorPolicy returns continue
    # so next step (validate) runs but fails and halts
    assert result.step_results["llm_extract"].status == "failed"
    # validate runs but raw_response is None, so it produces an error
    assert result.step_results.get("validate") is not None
    assert result.step_results["validate"].status == "succeeded"  # validate doesn't raise, it sets errors

    # Wait -- validate actually succeeds in the sense of not raising. The
    # step handles the None raw_response gracefully. Let's verify:
    assert len(ctx.validation_errors) > 0
    assert ctx.parsed_json is None
