"""LLM Step Orchestration for affiliation extraction.

Implements the LLM Step Orchestration pattern (foundation spec) for the
affiliation extraction module.  Contains the core abstractions (StepResult,
ErrorPolicy, Step, ExtractionOrchestrator, OrchestrationHook) as inline
definitions per the cross-module copy-per-module convention (ref:
foundation spec §7.4 -- promoted to _shared/ when a third module adopts).

Factory: ``build_affiliation_orchestrator()`` assembles a 5-step pipeline.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Protocol, TypeVar

from skg_pipeline.infrastructure.base_clients.llm.policy import resolve_inference_policy
from skg_pipeline.infrastructure.base_clients.llm.port import LlmPort
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)

from .errors import NormalizationError
from .normalizer import normalize_country
from .prompts import AffiliationExtractionPrompts
from .response_validator import ResponseValidator, ValidationError

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Generic type variable bound to the OrchestrationContext protocol
# ---------------------------------------------------------------------------

CtxT = TypeVar("CtxT", bound="OrchestrationContext")


# ===================================================================
# §3.1  StepResult -- immutable per-step trace
# ===================================================================


@dataclass(frozen=True)
class StepResult:
    """Immutable per-step outcome record."""

    status: Literal["succeeded", "skipped", "failed"]
    duration_ms: float = 0.0
    attempt_count: int = 1
    error_class: str | None = None
    error_message: str | None = None
    output_summary: dict[str, Any] | None = None


# ===================================================================
# §3.2  OrchestrationContext -- protocol for shared mutable state
# ===================================================================


class OrchestrationContext(Protocol):
    """Minimal protocol every orchestration context must satisfy.

    Concrete contexts (e.g. ``AffiliationOrchestrationContext``) must expose
    at least ``step_results`` and ``errors`` so the orchestrator can record
    execution traces.
    """

    step_results: dict[str, StepResult]
    errors: list[str]


# ===================================================================
# §3.5  ErrorPolicy -- strategy for handling step exceptions
# ===================================================================


class ErrorPolicy(Protocol):
    """Strategy invoked when a step raises an exception."""

    def handle(
        self,
        *,
        step_name: str,
        exc: Exception,
        ctx: OrchestrationContext,
    ) -> Literal["halt", "continue"]: ...


@dataclass(frozen=True)
class HaltOnError:
    """Exception → record error, halt the orchestration immediately."""

    def handle(
        self,
        *,
        step_name: str,
        exc: Exception,
        ctx: OrchestrationContext,
    ) -> Literal["halt", "continue"]:
        ctx.errors.append(f"[{step_name}] {exc}")
        return "halt"


@dataclass(frozen=True)
class ContinueOnError:
    """Exception → record error, continue to the next step."""

    def handle(
        self,
        *,
        step_name: str,
        exc: Exception,
        ctx: OrchestrationContext,
    ) -> Literal["halt", "continue"]:
        ctx.errors.append(f"[{step_name}] {exc}")
        return "continue"


@dataclass(frozen=True)
class RetryErrorPolicy:
    """Retry on failure up to ``max_attempts`` total tries.

    After all attempts are exhausted, the policy falls back to ``continue``
    (record the error and let the orchestrator advance to the next step).
    """

    max_attempts: int = 2

    def handle(
        self,
        *,
        step_name: str,
        exc: Exception,
        ctx: OrchestrationContext,
    ) -> Literal["halt", "continue"]:
        ctx.errors.append(f"[{step_name}] {exc} (after {self.max_attempts} attempts)")
        return "continue"


# ===================================================================
# §3.3 + §3.1  Step -- atomic processing unit
# ===================================================================


@dataclass(frozen=True)
class Step(Generic[CtxT]):
    """Atomic processing unit within an orchestration.

    Attributes:
        name: Unique step identifier (used in logging and ``step_results``).
        execute: Callable that mutates the context.
        gate: Optional predicate; if ``False`` the step is skipped.
        error_policy: Strategy applied when ``execute`` raises.
    """

    name: str
    execute: Callable[[CtxT], None]
    gate: Callable[[CtxT], bool] | None = None
    error_policy: ErrorPolicy = field(default_factory=HaltOnError)


# ===================================================================
# §3.6  OrchestrationHook -- observability listener
# ===================================================================


class OrchestrationHook(Protocol):
    """Lifecycle observer called by the orchestrator for each step.

    Note: This protocol is deliberately non-generic to avoid TypeVar
    invariance issues with mypy.  Concrete contexts that satisfy the
    ``OrchestrationContext`` protocol (``step_results`` + ``errors``)
    are accepted structurally.
    """

    def on_started(self, step_name: str, ctx: OrchestrationContext) -> None: ...

    def on_skipped(self, step_name: str, ctx: OrchestrationContext, reason: str) -> None: ...

    def on_completed(
        self,
        step_name: str,
        ctx: OrchestrationContext,
        result: StepResult,
    ) -> None: ...

    def on_failed(
        self,
        step_name: str,
        ctx: OrchestrationContext,
        exc: Exception,
        will_halt: bool,
    ) -> None: ...


# ===================================================================
# §3.4  ExtractionOrchestrator -- the executor
# ===================================================================


class ExtractionOrchestrator(Generic[CtxT]):
    """Generic orchestrator that runs steps in sequence.

    Responsibilities:
    * Evaluate gates before each step.
    * Execute steps with timing instrumentation.
    * Apply error policies when steps raise.
    * Emit lifecycle events through hooks.

    Contains **no business logic** -- all domain logic lives inside steps.
    """

    def __init__(
        self,
        steps: list[Step[CtxT]],
        hooks: list[OrchestrationHook] | None = None,
    ) -> None:
        self._steps = list(steps)
        self._hooks = list(hooks) if hooks is not None else []

    def run(self, ctx: CtxT) -> CtxT:
        """Execute all steps in declared order, mutating *ctx* in place."""
        for step in self._steps:
            outcome = self._evaluate_step(step, ctx)
            if outcome == "halt":
                break
        return ctx

    # ------------------------------------------------------------------
    def _evaluate_step(
        self,
        step: Step[CtxT],
        ctx: CtxT,
    ) -> Literal["continue", "halt"]:
        for hook in self._hooks:
            hook.on_started(step.name, ctx)

        # --- Gate evaluation ---
        if step.gate is not None:
            try:
                if not step.gate(ctx):
                    ctx.step_results[step.name] = StepResult(status="skipped")
                    for hook in self._hooks:
                        hook.on_skipped(step.name, ctx, "gate_false")
                    return "continue"
            except Exception as exc:
                ctx.step_results[step.name] = StepResult(
                    status="failed",
                    error_class=type(exc).__name__,
                    error_message=str(exc),
                )
                for hook in self._hooks:
                    hook.on_failed(step.name, ctx, exc, will_halt=True)
                return "halt"

        # --- Resolve attempt budget ---
        max_attempts = 1
        if isinstance(step.error_policy, RetryErrorPolicy):
            max_attempts = max(1, step.error_policy.max_attempts)

        start = time.perf_counter()
        last_exception: Exception | None = None
        attempt_count = 0

        for attempt in range(1, max_attempts + 1):
            attempt_count = attempt
            try:
                step.execute(ctx)
                last_exception = None
                break
            except Exception as exc:
                last_exception = exc
                if attempt < max_attempts:
                    continue  # will retry
                break  # all attempts exhausted; fall through to error handling

        duration_ms = (time.perf_counter() - start) * 1000

        # --- Error path ---
        if last_exception is not None:
            decision = step.error_policy.handle(
                step_name=step.name,
                exc=last_exception,
                ctx=ctx,
            )
            ctx.step_results[step.name] = StepResult(
                status="failed",
                duration_ms=duration_ms,
                attempt_count=attempt_count,
                error_class=type(last_exception).__name__,
                error_message=str(last_exception),
            )
            for hook in self._hooks:
                hook.on_failed(
                    step.name,
                    ctx,
                    last_exception,
                    will_halt=(decision == "halt"),
                )
            return decision

        # --- Success path ---
        result = StepResult(
            status="succeeded",
            duration_ms=duration_ms,
            attempt_count=attempt_count,
        )
        ctx.step_results[step.name] = result
        for hook in self._hooks:
            hook.on_completed(step.name, ctx, result)
        return "continue"


# ===================================================================
# §3.6.1  LoggingOrchestrationHook -- concrete structured-logging hook
# ===================================================================


class LoggingOrchestrationHook:
    """Emit structured log events for each step lifecycle.

    Follows the canonical implementation from the foundation spec §3.6.1.
    """

    def __init__(
        self,
        *,
        paper_id: str,
        pipeline_run_id: str | None = None,
    ) -> None:
        self._paper_id = paper_id
        self._run_id = pipeline_run_id or ""

    def _extra(self, step_name: str, *, event: str, **fields: Any) -> dict[str, Any]:
        return build_event_extra(
            event=event,
            paper_id=self._paper_id,
            run_id=self._run_id,
            step_name=step_name,
            **fields,
        )

    def on_started(self, step_name: str, ctx: OrchestrationContext) -> None:
        with scoped_log_context(**self._extra(step_name, event="affiliation_step_started")):
            logger.info(
                "Affiliation step started",
                extra=self._extra(
                    step_name,
                    event=f"affiliation_step_{step_name}_started",
                    status="started",
                ),
            )

    def on_skipped(self, step_name: str, ctx: OrchestrationContext, reason: str) -> None:
        with scoped_log_context(**self._extra(step_name, event="affiliation_step_skipped", reason=reason)):
            logger.info(
                "Affiliation step skipped",
                extra=self._extra(
                    step_name,
                    event=f"affiliation_step_{step_name}_skipped",
                    status="skipped",
                    reason=reason,
                ),
            )

    def on_completed(
        self,
        step_name: str,
        ctx: OrchestrationContext,
        result: StepResult,
    ) -> None:
        with scoped_log_context(
            **self._extra(
                step_name,
                event="affiliation_step_completed",
                duration_ms=result.duration_ms,
                attempt_count=result.attempt_count,
                output_summary=result.output_summary,
            ),
        ):
            logger.info(
                "Affiliation step completed",
                extra=self._extra(
                    step_name,
                    event=f"affiliation_step_{step_name}_completed",
                    status="completed",
                    duration_ms=result.duration_ms,
                    attempt_count=result.attempt_count,
                ),
            )

    def on_failed(
        self,
        step_name: str,
        ctx: OrchestrationContext,
        exc: Exception,
        will_halt: bool,
    ) -> None:
        with scoped_log_context(
            **self._extra(
                step_name,
                event="affiliation_step_failed",
                error_class=type(exc).__name__,
                error_message=str(exc),
                will_halt=will_halt,
            ),
        ):
            logger.error(
                "Affiliation step failed",
                extra=self._extra(
                    step_name,
                    event=f"affiliation_step_{step_name}_failed",
                    status="failed",
                    error_class=type(exc).__name__,
                    error_message=str(exc),
                    will_halt=will_halt,
                ),
            )


# ===================================================================
# §5.4  AffiliationOrchestrationContext -- concrete context
# ===================================================================


@dataclass
class AffiliationOrchestrationContext:
    """Concrete orchestration context for affiliation extraction.

    Groups:
        Input fields (set before ``orchestrator.run()``):
            paper_id, page1_markdown, model_name, use_guided_decoding,
            enable_thinking, max_attempts, max_retries.

        Intermediate fields (populated by steps):
            raw_response, parsed_json, validation_errors, extracted_data,
            llm_response, retry_count.

        Trace fields (orchestrator + steps write):
            step_results, errors.
    """

    # ---- Input fields ----
    paper_id: str = ""
    page1_markdown: str = ""
    model_name: str = ""
    use_guided_decoding: bool = False
    enable_thinking: bool = False
    max_attempts: int = 3
    max_retries: int = 1

    # ---- Intermediate fields ----
    raw_response: str | None = None
    parsed_json: dict[str, Any] | None = None
    validation_errors: list[ValidationError] = field(default_factory=list)
    extracted_data: dict[str, Any] = field(default_factory=dict)
    llm_response: Any = None
    retry_count: int = 0

    # ---- Trace fields ----
    step_results: dict[str, StepResult] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


# ===================================================================
# §6.3  Gate definitions
# ===================================================================


def _needs_fix_gate(ctx: AffiliationOrchestrationContext) -> bool:
    """Gate: run fix step only if validation has critical errors and retries remain.

    Uses ``ctx.max_attempts`` (cross-run limit), **not** ``ctx.max_retries``
    (within-run LLM retry).  The fix runs at most once per orchestration
    invocation.  Multiple fix attempts happen across ``continue`` runs via
    ``ctx.retry_count``.

    When ``retry_count >= max_attempts - 1`` (leaving room for the initial
    extraction as attempt 1), the gate is permanently ``False``.
    """
    has_critical = any(e.severity == "critical" for e in ctx.validation_errors)
    return has_critical and ctx.retry_count < ctx.max_attempts - 1


def _validation_passed_gate(ctx: AffiliationOrchestrationContext) -> bool:
    """Gate: run mapping/normalization only if validation produced a valid result.

    Checks ``ctx.parsed_json`` (set by the ``validate`` step, potentially
    overwritten by ``llm_fix``) rather than ``ctx.extracted_data`` (which
    would be circular).
    """
    return ctx.parsed_json is not None and not ctx.validation_errors


# ===================================================================
# §5.3  build_affiliation_orchestrator -- factory
# ===================================================================


def build_affiliation_orchestrator(
    *,
    llm: LlmPort,
    model_name: str,
    use_guided_decoding: bool,
    enable_thinking: bool = False,
    max_retries: int,
    prompts: AffiliationExtractionPrompts,
    validator: ResponseValidator,
    schema: dict[str, Any],
    paper_id: str,
    run_id: str,
) -> ExtractionOrchestrator[AffiliationOrchestrationContext]:
    """Assemble the 5-step LLM Step Orchestration for affiliation extraction.

    Step functions are defined as closures inside this factory so they
    capture ``llm``, ``prompts``, ``validator``, ``schema``, and
    ``model_name`` / ``use_guided_decoding`` without requiring messy global
    state or context-passing.

    Returns:
        ``ExtractionOrchestrator[AffiliationOrchestrationContext]`` ready
        to ``run()`` on a properly initialised context.
    """

    # -- Step 1: llm_extract ------------------------------------------------
    def _execute_llm_extract(ctx: AffiliationOrchestrationContext) -> None:
        policy_kwargs = resolve_inference_policy("affiliation_extraction").to_complete_kwargs()
        extra_body = dict(policy_kwargs.get("extra_body") or {})

        if use_guided_decoding:
            policy_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "affiliation-extract", "schema": schema},
            }

        ctk = dict(extra_body.get("chat_template_kwargs", {}))
        ctk["enable_thinking"] = enable_thinking
        extra_body["chat_template_kwargs"] = ctk
        if enable_thinking and use_guided_decoding:
            logger.warning(
                "stage5_affiliation_extraction_thinking_guided_decoding_conflict",
                extra=build_event_extra(paper_id=paper_id, run_id=run_id),
            )

        if extra_body:
            policy_kwargs["extra_body"] = extra_body

        messages = prompts.render_extraction(content=ctx.page1_markdown)
        response = llm.complete(
            model=model_name,
            messages=messages,
            **policy_kwargs,
        )
        ctx.raw_response = response.content
        ctx.llm_response = response

    # -- Step 2: validate ---------------------------------------------------
    def _execute_validate(ctx: AffiliationOrchestrationContext) -> None:
        if ctx.raw_response is None:
            ctx.parsed_json = None
            ctx.validation_errors = [
                ValidationError(
                    code="STATE_ERROR",
                    path="$",
                    message="No raw response to validate.",
                    severity="critical",
                ),
            ]
            return

        parsed, errors = validator.validate(ctx.raw_response)
        if parsed is not None:
            ctx.parsed_json = parsed.model_dump(mode="json")
            ctx.validation_errors = []
        else:
            ctx.parsed_json = None
            ctx.validation_errors = errors

    # -- Step 3: llm_fix (conditional) --------------------------------------
    def _execute_llm_fix(ctx: AffiliationOrchestrationContext) -> None:
        error_text = validator.format_errors_for_retry(ctx.validation_errors)

        messages = prompts.render_fix(
            original_markdown=ctx.page1_markdown,
            invalid_json=ctx.raw_response or "",
            validation_errors=error_text,
        )

        policy_kwargs = resolve_inference_policy("affiliation_extraction").to_complete_kwargs()
        extra_body = dict(policy_kwargs.get("extra_body") or {})

        if use_guided_decoding:
            policy_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "affiliation-fix", "schema": schema},
            }

        ctk = dict(extra_body.get("chat_template_kwargs", {}))
        ctk["enable_thinking"] = enable_thinking
        extra_body["chat_template_kwargs"] = ctk
        if enable_thinking and use_guided_decoding:
            logger.warning(
                "stage5_affiliation_extraction_thinking_guided_decoding_conflict",
                extra=build_event_extra(paper_id=paper_id, run_id=run_id),
            )

        if extra_body:
            policy_kwargs["extra_body"] = extra_body

        response = llm.complete(
            model=model_name,
            messages=messages,
            **policy_kwargs,
        )

        # Re-validate the fix response.
        parsed, errors = validator.validate(response.content)
        if parsed is not None:
            # Fix succeeded -- overwrite context with the corrected data.
            ctx.parsed_json = parsed.model_dump(mode="json")
            ctx.validation_errors = []
            ctx.raw_response = response.content
            ctx.llm_response = response
        else:
            # Fix failed -- increment retry count for the gate to track.
            ctx.retry_count += 1
            ctx.raw_response = response.content
            ctx.llm_response = response

    # -- Step 4: map_to_contracts -------------------------------------------
    def _execute_map(ctx: AffiliationOrchestrationContext) -> None:
        if ctx.parsed_json is None:
            return
        ctx.extracted_data = {
            "extraction_audit": ctx.parsed_json.get("audit"),
            "extracted_affiliations": ctx.parsed_json.get("affiliations"),
            "extracted_authors": ctx.parsed_json.get("authors"),
        }

    # -- Step 5: normalize_countries ----------------------------------------
    def _execute_normalize(ctx: AffiliationOrchestrationContext) -> None:
        affiliations = ctx.extracted_data.get("extracted_affiliations") or {}
        for aff_id, aff_data in affiliations.items():
            if not isinstance(aff_data, dict):
                continue
            parsed = aff_data.get("parsed")
            if not isinstance(parsed, dict):
                continue
            country = parsed.get("country")
            try:
                normalized = normalize_country(country)
            except Exception as exc:
                raise NormalizationError(
                    f"Country normalization failed for affiliation '{aff_id}': {exc}",
                    paper_id=ctx.paper_id,
                ) from exc
            if normalized != country:
                parsed["country"] = normalized

    # -- Assemble steps -----------------------------------------------------
    steps = [
        Step(
            name="llm_extract",
            execute=_execute_llm_extract,
            gate=None,
            error_policy=RetryErrorPolicy(max_attempts=max_retries),
        ),
        Step(
            name="validate",
            execute=_execute_validate,
            gate=None,
            error_policy=HaltOnError(),
        ),
        Step(
            name="llm_fix",
            execute=_execute_llm_fix,
            gate=_needs_fix_gate,
            error_policy=ContinueOnError(),
        ),
        Step(
            name="map_to_contracts",
            execute=_execute_map,
            gate=_validation_passed_gate,
            error_policy=HaltOnError(),
        ),
        Step(
            name="normalize_countries",
            execute=_execute_normalize,
            gate=_validation_passed_gate,
            error_policy=ContinueOnError(),
        ),
    ]

    hooks: list[OrchestrationHook] = [
        LoggingOrchestrationHook(paper_id=paper_id, pipeline_run_id=run_id),
    ]

    return ExtractionOrchestrator(steps=steps, hooks=hooks)
