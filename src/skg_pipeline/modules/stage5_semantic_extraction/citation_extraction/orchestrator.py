"""LLM Step Orchestration base abstractions for citation extraction.

Implements the canonical LLM Step Orchestration pattern (foundation spec
§6) for the citation extraction module.  Contains the core generic
abstractions:

* ``StepResult`` — immutable per-step trace record.
* ``OrchestrationContext`` — protocol for shared mutable state.
* ``ErrorPolicy`` — strategy for handling step exceptions.
* ``HaltOnError`` / ``ContinueOnError`` — concrete error policies.
* ``OrchestrationHook`` — lifecycle observer protocol.
* ``Step`` — atomic processing unit.
* ``ExtractionOrchestrator`` — generic executor that runs steps in sequence.

Per the cross-module copy-per-module convention (foundation spec §7.4),
these definitions live in the module's own ``orchestrator.py``.  They will
be promoted to ``_shared/llm_orchestration.py`` when a third Stage 5 module
adopts the pattern.

Usage::

    ctx = CitationOrchestrationContext(paper_id=..., chunk_text=...)
    orchestrator = build_citation_orchestrator(llm=..., ...)
    final_ctx = orchestrator.run(ctx)
"""

from __future__ import annotations

import time
from collections.abc import (
    Callable,  # noqa: TC003 — used in dataclass field types, cannot move behind TYPE_CHECKING
)
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Protocol, TypeVar

from skg_pipeline.infrastructure.base_clients.llm.policy import resolve_inference_policy
from skg_pipeline.infrastructure.base_clients.llm.port import LlmMessage, LlmPort
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)

from .parser import OutputParser
from .prompts import EXTRACTION_SYSTEM_PROMPT, EXTRACTION_USER_TEMPLATE  # type: ignore[attr-defined]
from .response_schema import CitationExtractionResponse

logger = get_logger(__name__)

# Schema generated from Pydantic model for use with vLLM Guided Decoding.
# Pydantic v2 omits "required" for fields with defaults (e.g.,
# extracted_references with default_factory=list).  vLLM needs the required
# key to guarantee generation, so we inject it explicitly.
_EXTRACT_SCHEMA_RAW: dict[str, Any] = CitationExtractionResponse.model_json_schema()
if "required" not in _EXTRACT_SCHEMA_RAW:
    _EXTRACT_SCHEMA_RAW["required"] = ["extracted_references"]
EXTRACT_OUTPUT_SCHEMA: dict[str, Any] = dict(_EXTRACT_SCHEMA_RAW)

# ---------------------------------------------------------------------------
# Generic type variable bound to the OrchestrationContext protocol
# ---------------------------------------------------------------------------

CtxT = TypeVar("CtxT", bound="OrchestrationContext")


# ===================================================================
# StepResult — immutable per-step trace
# ===================================================================


@dataclass(frozen=True)
class StepResult:
    """Immutable per-step outcome record.

    Attributes:
        status: One of ``"succeeded"``, ``"skipped"``, or ``"failed"``.
        duration_ms: Wall-clock time spent executing the step (milliseconds).
        attempt_count: Number of execution attempts (always 1 for non-retry
            policies; higher values for retry-capable policies).
        error_class: Fully-qualified exception class name when status is
            ``"failed"``.
        error_message: Exception message when status is ``"failed"``.
        output_summary: Optional structured payload summarising step output
            (e.g. ``{"refs_extracted": 12, "tokens": 800}``).

    """

    status: Literal["succeeded", "skipped", "failed"]
    duration_ms: float = 0.0
    attempt_count: int = 1
    error_class: str | None = None
    error_message: str | None = None
    output_summary: dict[str, Any] | None = None


# ===================================================================
# OrchestrationContext — protocol for shared mutable state
# ===================================================================


class OrchestrationContext(Protocol):
    """Minimal protocol every orchestration context must satisfy.

    Concrete contexts (e.g. ``CitationOrchestrationContext``) must expose at
    least ``step_results`` and ``errors`` so the orchestrator can record
    execution traces and error policies can append error messages.

    This is a structural protocol — no inheritance is required.  Any class
    (typically a ``@dataclass``) with matching attributes is accepted.
    """

    step_results: dict[str, StepResult]
    errors: list[str]


# ===================================================================
# ErrorPolicy — strategy for handling step exceptions
# ===================================================================


class ErrorPolicy(Protocol):
    """Strategy invoked when a step's ``execute`` raises an exception.

    Implementations inspect the exception and the current context, then
    return a decision: ``"halt"`` to stop the orchestration immediately,
    or ``"continue"`` to proceed to the next step.
    """

    def handle(
        self,
        *,
        step_name: str,
        exc: Exception,
        ctx: OrchestrationContext,
    ) -> Literal["halt", "continue"]:
        """Handle a step execution exception.

        Args:
            step_name: Name of the step that raised.
            exc: The exception that was raised.
            ctx: The orchestration context (may be mutated).

        Returns:
            ``"halt"`` to stop the orchestration, ``"continue"`` to proceed.

        """


@dataclass(frozen=True)
class HaltOnError:
    """Default error policy: record the error and halt the orchestration.

    On exception:
    1. Append ``"[<step_name>] <exc>"`` to ``ctx.errors``.
    2. Return ``"halt"`` — the orchestrator will not execute subsequent steps.
    """

    def handle(
        self,
        *,
        step_name: str,
        exc: Exception,
        ctx: OrchestrationContext,
    ) -> Literal["halt", "continue"]:
        """Handle exception by recording error and halting.

        Args:
            step_name: Name of the step that raised.
            exc: The exception that was raised.
            ctx: The orchestration context (``ctx.errors`` is appended to).

        Returns:
            Always ``"halt"``.

        """
        ctx.errors.append(f"[{step_name}] {exc}")
        return "halt"


@dataclass(frozen=True)
class ContinueOnError:
    """Best-effort error policy: record the error and continue.

    On exception:
    1. Append ``"[<step_name>] <exc>"`` to ``ctx.errors``.
    2. Return ``"continue"`` — the orchestrator proceeds to the next step.

    Suitable for non-critical steps such as metrics emission or audit-trail
    logging where a failure should not block the rest of the pipeline.
    """

    def handle(
        self,
        *,
        step_name: str,
        exc: Exception,
        ctx: OrchestrationContext,
    ) -> Literal["halt", "continue"]:
        """Handle exception by recording error and continuing.

        Args:
            step_name: Name of the step that raised.
            exc: The exception that was raised.
            ctx: The orchestration context (``ctx.errors`` is appended to).

        Returns:
            Always ``"continue"``.

        """
        ctx.errors.append(f"[{step_name}] {exc}")
        return "continue"


# ===================================================================
# Step — atomic processing unit
# ===================================================================


@dataclass(frozen=True)
class Step(Generic[CtxT]):  # noqa: UP046 — PEP 695 causes mypy false positives
    """Atomic processing unit within an orchestration.

    Attributes:
        name: Unique step identifier within the orchestration (used for
            logging and ``step_results`` lookup).
        execute: Callable that reads from and mutates the context in place.
            Contains exactly one responsibility (e.g. one LLM call, one
            parse step, one validation).
        gate: Optional predicate ``(ctx) -> bool`` evaluated before
            execution.  When ``False`` the step is skipped with status
            ``"skipped"``.  ``None`` means always run.
        error_policy: Strategy applied when ``execute`` raises.  Defaults
            to ``HaltOnError()``.

    """

    name: str
    execute: Callable[[CtxT], None]
    gate: Callable[[CtxT], bool] | None = None
    error_policy: ErrorPolicy = field(default_factory=HaltOnError)


# ===================================================================
# OrchestrationHook — lifecycle observer
# ===================================================================


class OrchestrationHook(Protocol):
    """Lifecycle observer invoked by the orchestrator for each step.

    Implementations receive per-step lifecycle events and can perform
    logging, metrics emission, tracing, or any other cross-cutting concern.

    All four methods are called **after** the orchestrator has already
    updated ``ctx.step_results`` and ``ctx.errors`` where applicable.

    Note:
        This protocol is deliberately non-generic to avoid TypeVar invariance
        issues with mypy (``Invariant type variable "CtxT" used in protocol
        where contravariant one is expected``).  Concrete contexts that satisfy
        the ``OrchestrationContext`` protocol are accepted structurally.

    """

    def on_started(self, step_name: str, ctx: OrchestrationContext) -> None:
        """Call before gate evaluation for each step."""
        ...

    def on_skipped(
        self, step_name: str, ctx: OrchestrationContext, reason: str,
    ) -> None:
        """Call when the gate returns ``False`` (step skipped)."""
        ...

    def on_completed(
        self,
        step_name: str,
        ctx: OrchestrationContext,
        result: StepResult,
    ) -> None:
        """Call after a successful step execution."""
        ...

    def on_failed(
        self,
        step_name: str,
        ctx: OrchestrationContext,
        exc: Exception,
        will_halt: bool,  # noqa: FBT001 — Protocol method, positional bool is intentional
    ) -> None:
        """Run after a step raises and the error policy has been applied.

        Args:
            step_name: Name of the step that failed.
            ctx: The orchestration context.
            exc: The exception that was raised.
            will_halt: ``True`` if the error policy decided to halt the
                orchestration, ``False`` if it decided to continue.

        """
        ...


# ===================================================================
# ExtractionOrchestrator — generic executor
# ===================================================================


class ExtractionOrchestrator(Generic[CtxT]):  # noqa: UP046 — PEP 695 causes mypy false positives
    """Generic orchestrator that runs steps in declared order.

    Responsibilities:

    * Evaluate gates before each step.
    * Execute steps with timing instrumentation (``time.perf_counter()``).
    * Apply error policies when steps raise exceptions.
    * Emit lifecycle events through registered hooks.

    Contains **no business logic** — all domain logic lives inside the
    ``Step.execute`` callables.
    """

    def __init__(
        self,
        steps: list[Step[CtxT]],
        hooks: list[OrchestrationHook] | None = None,
    ) -> None:
        """Initialise the orchestrator with steps and optional hooks.

        Args:
            steps: Ordered list of steps to execute.
            hooks: Optional lifecycle observers.  Empty list if ``None``.

        """
        self._steps = list(steps)
        self._hooks = list(hooks) if hooks is not None else []

    # ------------------------------------------------------------------
    def run(self, ctx: CtxT) -> CtxT:
        """Execute all steps in sequence, mutating *ctx* in place.

        For each step:
        1. Call ``on_started`` on every registered hook.
        2. Evaluate the step's gate (if any).
           - Gate returns ``False`` → record ``StepResult(status="skipped")``,
             call ``on_skipped``, advance to next step.
           - Gate raises → record ``StepResult(status="failed")``,
             call ``on_failed`` with ``will_halt=True``, **break**.
        3. Execute the step with ``time.perf_counter()`` timing.
           - Success → record ``StepResult(status="succeeded", duration_ms=...)``,
             call ``on_completed``.
           - Exception → invoke ``step.error_policy.handle()``.
             - ``"halt"`` → record failed result, call ``on_failed``, **break**.
             - ``"continue"`` → record failed result, call ``on_failed``,
               advance to next step.
        4. If a step halted, subsequent steps do not run.

        Returns:
            The (mutated) context with ``ctx.step_results`` and
            ``ctx.errors`` fully populated.

        """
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
        """Run a single step: gate evaluation → execution → error handling.

        *ctx* is mutated in place (``step_results``, ``errors``).

        Args:
            step: The step to evaluate.
            ctx: The orchestration context.

        Returns:
            ``"continue"`` to proceed to the next step, ``"halt"`` to stop.

        """
        # -- Lifecycle: started --
        for hook in self._hooks:
            hook.on_started(step.name, ctx)

        # -- Gate evaluation --
        if step.gate is not None:
            try:
                if not step.gate(ctx):
                    ctx.step_results[step.name] = StepResult(status="skipped")
                    for hook in self._hooks:
                        hook.on_skipped(step.name, ctx, "gate_false")
                    return "continue"
            except Exception as exc:  # noqa: BLE001
                ctx.step_results[step.name] = StepResult(
                    status="failed",
                    error_class=type(exc).__name__,
                    error_message=str(exc),
                )
                for hook in self._hooks:
                    hook.on_failed(step.name, ctx, exc, will_halt=True)
                return "halt"

        # -- Execution with timing --
        start = time.perf_counter()
        try:
            step.execute(ctx)
        except Exception as exc:  # noqa: BLE001
            duration_ms = (time.perf_counter() - start) * 1000
            decision = step.error_policy.handle(
                step_name=step.name,
                exc=exc,
                ctx=ctx,
            )
            ctx.step_results[step.name] = StepResult(
                status="failed",
                duration_ms=duration_ms,
                attempt_count=1,
                error_class=type(exc).__name__,
                error_message=str(exc),
            )
            for hook in self._hooks:
                hook.on_failed(
                    step.name,
                    ctx,
                    exc,
                    will_halt=(decision == "halt"),
                )
            return decision

        # -- Success --
        duration_ms = (time.perf_counter() - start) * 1000
        result = StepResult(status="succeeded", duration_ms=duration_ms)
        ctx.step_results[step.name] = result
        for hook in self._hooks:
            hook.on_completed(step.name, ctx, result)
        return "continue"


# ===================================================================
# CitationOrchestrationContext — concrete context for citation extraction
# ===================================================================


@dataclass
class CitationOrchestrationContext:
    """Mutable state per chunk — one instance per LLM call.

    Groups:
        Input fields (set before ``orchestrator.run()``):
            paper_id, chunk_index, chunk_text, model_name, use_guided_decoding.

        Intermediate fields (populated by steps):
            llm_response (step: llm_extract), parsed_refs (step: validate).

        Trace fields (orchestrator + steps write):
            step_results, errors.
    """

    # ---- Input fields ----
    paper_id: str = ""
    chunk_index: int = 0
    chunk_text: str = ""
    model_name: str = ""
    use_guided_decoding: bool = False

    # ---- Intermediate fields ----
    llm_response: dict[str, Any] | None = None
    parsed_refs: list[dict[str, Any]] = field(default_factory=list)

    # ---- Trace fields ----
    step_results: dict[str, StepResult] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


# ===================================================================
# LoggingOrchestrationHook — structured logging lifecycle hook
# ===================================================================


class LoggingOrchestrationHook:
    """Per-chunk structured logging hook.

    Emits lifecycle events for each step in the orchestration.  Instantiated
    once per chunk call (one instance per LLM invocation).
    """

    def __init__(
        self,
        *,
        paper_id: str,
        pipeline_run_id: str | None = None,
    ) -> None:
        self._paper_id = paper_id
        self._run_id = pipeline_run_id or ""

    # ------------------------------------------------------------------
    def _extra(self, step_name: str, *, event: str, **fields: Any) -> dict[str, Any]:  # noqa: CCR001 — cognitive complexity acceptable for logging helper
        return build_event_extra(
            event=event,
            paper_id=self._paper_id,
            run_id=self._run_id,
            step_name=step_name,
            **fields,
        )

    # ------------------------------------------------------------------
    def on_started(self, step_name: str, ctx: OrchestrationContext) -> None:
        """Emit step started lifecycle event."""
        with scoped_log_context(
            **self._extra(step_name, event="citation_step_started"),
        ):
            logger.info(
                "Citation extraction step started",
                extra=self._extra(
                    step_name,
                    event="stage5_citation_extraction_chunk_started",
                    status="started",
                ),
            )

    # ------------------------------------------------------------------
    def on_skipped(
        self,
        step_name: str,
        ctx: OrchestrationContext,
        reason: str,
    ) -> None:
        """Emit step skipped lifecycle event."""
        with scoped_log_context(
            **self._extra(step_name, event="citation_step_skipped", reason=reason),
        ):
            logger.info(
                "Citation extraction step skipped",
                extra=self._extra(
                    step_name,
                    event=f"citation_step_{step_name}_skipped",
                    status="skipped",
                    reason=reason,
                ),
            )

    # ------------------------------------------------------------------
    def on_completed(
        self,
        step_name: str,
        ctx: OrchestrationContext,
        result: StepResult,
    ) -> None:
        """Emit step completed lifecycle event.

        Event name varies by step:
        - ``llm_extract``: stage5_citation_extraction_chunk_completed
        - ``validate``:    stage5_citation_extraction_chunk_validated
        """
        event = (
            "stage5_citation_extraction_chunk_completed"
            if step_name == "llm_extract"
            else "stage5_citation_extraction_chunk_validated"
        )
        with scoped_log_context(
            **self._extra(
                step_name,
                event="citation_step_completed",
                duration_ms=result.duration_ms,
                attempt_count=result.attempt_count,
                output_summary=result.output_summary,
            ),
        ):
            logger.info(
                "Citation extraction step completed",
                extra=self._extra(
                    step_name,
                    event=event,
                    status="completed",
                    duration_ms=result.duration_ms,
                    attempt_count=result.attempt_count,
                ),
            )

    # ------------------------------------------------------------------
    def on_failed(
        self,
        step_name: str,
        ctx: OrchestrationContext,
        exc: Exception,
        will_halt: bool,
    ) -> None:
        """Emit step failed lifecycle event."""
        with scoped_log_context(
            **self._extra(
                step_name,
                event="citation_step_failed",
                error_class=type(exc).__name__,
                error_message=str(exc),
                will_halt=will_halt,
            ),
        ):
            logger.error(
                "Citation extraction step failed",
                extra=self._extra(
                    step_name,
                    event="stage5_citation_extraction_chunk_failed",
                    status="failed",
                    error_class=type(exc).__name__,
                    error_message=str(exc),
                    will_halt=will_halt,
                ),
            )


# ===================================================================
# build_citation_orchestrator — factory
# ===================================================================


def build_citation_orchestrator(
    *,
    llm: LlmPort,
    model_name: str,
    use_guided_decoding: bool,
    paper_id: str,
    run_id: str,
) -> ExtractionOrchestrator[CitationOrchestrationContext]:
    """Assemble the concrete 2-step orchestration for citation extraction.

    Steps:
      1. ``llm_extract`` — build system+user messages, call LLM with
         guided decoding (gate=None, error_policy=HaltOnError).
      2. ``validate`` — parse JSON + Pydantic schema check
         (gate=None, error_policy=HaltOnError).

    Hooks:
      ``LoggingOrchestrationHook`` — per-step lifecycle → structured logs.

    Default pipeline (v1): ``llm_extract → validate``.  Both steps always
    run (gate=None).  If either fails, the orchestrator halts (HaltOnError).
    No LLM retry/fix loop — exactly one LLM call per chunk.

    Returns:
        ``ExtractionOrchestrator[CitationOrchestrationContext]`` ready
        to ``run()`` on a properly initialised context.
    """
    policy = resolve_inference_policy("citation_extraction")
    schema = EXTRACT_OUTPUT_SCHEMA

    # ---- Step 1: LLM Extract --------------------------------------------
    def _execute_llm_extract(ctx: CitationOrchestrationContext) -> None:
        """Build system+user messages, call LLM with guided decoding.

        Reads:  ctx.chunk_text, ctx.model_name, ctx.use_guided_decoding
        Writes: ctx.llm_response (dict with content, model, usage,
                latency_ms, finish_reason)
        """
        messages = [
            LlmMessage(role="system", content=EXTRACTION_SYSTEM_PROMPT),
            LlmMessage(
                role="user",
                content=EXTRACTION_USER_TEMPLATE.replace(
                    "{{input}}", ctx.chunk_text
                ),
            ),
        ]
        policy_kwargs = policy.to_complete_kwargs()
        extra_body = dict(policy_kwargs.get("extra_body") or {})

        # Always disable thinking for citation extraction (deterministic, temp=0.0)
        ctk = dict(extra_body.get("chat_template_kwargs", {}))
        ctk["enable_thinking"] = False
        extra_body["chat_template_kwargs"] = ctk

        if use_guided_decoding:
            policy_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "citation-extract", "schema": schema},
            }

        if extra_body:
            policy_kwargs["extra_body"] = extra_body

        response = llm.complete(
            model=model_name,
            messages=messages,
            **policy_kwargs,
        )

        # Store rich response for validate step + raw_payload construction.
        ctx.llm_response = {
            "content": response.content,
            "model": response.model,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
            "latency_ms": response.latency_ms,
            "finish_reason": response.finish_reason,
        }

    # ---- Step 2: Validate ------------------------------------------------
    def _execute_validate(ctx: CitationOrchestrationContext) -> None:
        """Parse JSON from raw LLM response, validate against schema.

        Reads:  ctx.llm_response["content"]
        Writes: ctx.parsed_refs (list of validated ref dicts)
        Raises: ValueError if JSON cannot be parsed or schema check fails.
        """
        parser = OutputParser()
        # Guard: llm_extract step always runs first, so llm_response is
        # guaranteed to be populated by the time validate executes.
        assert ctx.llm_response is not None
        ctx.parsed_refs = parser.parse_and_validate(ctx.llm_response["content"])

    # ---- Assemble steps -------------------------------------------------
    steps = [
        Step(
            name="llm_extract",
            execute=_execute_llm_extract,
            gate=None,
            error_policy=HaltOnError(),
        ),
        Step(
            name="validate",
            execute=_execute_validate,
            gate=None,
            error_policy=HaltOnError(),
        ),
    ]

    hooks: list[OrchestrationHook] = [
        LoggingOrchestrationHook(paper_id=paper_id, pipeline_run_id=run_id),
    ]

    return ExtractionOrchestrator(steps=steps, hooks=hooks)
