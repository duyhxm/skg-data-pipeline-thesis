"""LLM Step Orchestration for ontology extraction.

Base abstractions (tier-1 copy-per-module, per foundation spec §7.4).
Concrete ontology-specific classes added in ONT-10.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Protocol, TypeVar

from skg_pipeline.infrastructure.base_clients.llm.policy import resolve_inference_policy
from skg_pipeline.infrastructure.base_clients.llm.port import LlmMessage, LlmPort
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)

from .errors import ContractMappingError, StructureValidationError
from .prompts import build_audit_messages, build_extract_messages  # type: ignore[attr-defined]
from .response_schema import OntologyAuditResponse, OntologyExtractionResponse
from .structure_validator import StructureValidator

logger = get_logger(__name__)

CtxT = TypeVar("CtxT", bound="OrchestrationContext")
_CtxT_contra = TypeVar("_CtxT_contra", bound="OrchestrationContext", contravariant=True)


# ===================================================================
# StepResult — immutable per-step outcome trace
# ===================================================================


@dataclass(frozen=True)
class StepResult:
    """Immutable per-step outcome record.

    CRITICAL: ``error_code`` field is the domain error code (e.g.,
    ``"AUDIT_JSON_UNPARSEABLE"``) extracted from the exception's
    ``error_code`` attribute. This is used by the workflow's
    ``_classify_error()`` for TRANSIENT/TERMINAL routing.
    """

    status: Literal["succeeded", "skipped", "failed"]
    duration_ms: float = 0.0
    attempt_count: int = 1
    error_class: str | None = None  # Python class name (e.g., "StructureValidationError")
    error_code: str | None = None  # Domain error code (e.g., "AUDIT_JSON_UNPARSEABLE")
    error_message: str | None = None
    output_summary: dict[str, Any] | None = None


# ===================================================================
# OrchestrationContext — protocol for shared mutable state
# ===================================================================


class OrchestrationContext(Protocol):
    """Minimal protocol every orchestration context must satisfy."""

    step_results: dict[str, StepResult]
    errors: list[str]


# ===================================================================
# ErrorPolicy — strategy for handling step exceptions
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


# ===================================================================
# Step — atomic processing unit
# ===================================================================


@dataclass(frozen=True)
class Step(Generic[CtxT]):
    """Atomic processing unit within an orchestration."""

    name: str
    execute: Callable[[CtxT], None]
    gate: Callable[[CtxT], bool] | None = None
    error_policy: ErrorPolicy = field(default_factory=HaltOnError)


# ===================================================================
# OrchestrationHook — observability listener
# ===================================================================


class OrchestrationHook(Protocol[_CtxT_contra]):
    """Lifecycle observer called by the orchestrator for each step."""

    def on_started(self, step_name: str, ctx: _CtxT_contra) -> None: ...

    def on_skipped(self, step_name: str, ctx: _CtxT_contra, reason: str) -> None: ...

    def on_completed(
        self,
        step_name: str,
        ctx: _CtxT_contra,
        result: StepResult,
    ) -> None: ...

    def on_failed(
        self,
        step_name: str,
        ctx: _CtxT_contra,
        exc: Exception,
        will_halt: bool,
    ) -> None: ...


# ===================================================================
# ExtractionOrchestrator — generic step executor
# ===================================================================


class ExtractionOrchestrator(Generic[CtxT]):
    """Generic orchestrator that runs steps in sequence.

    CRITICAL: When a step raises an exception, ``_evaluate_step`` MUST
    extract the domain ``error_code`` via ``getattr(exc, "error_code", None)``
    and store it in ``StepResult.error_code``. All module-specific exceptions
    (``OntologyExtractionError`` subclasses) carry an ``error_code`` attribute.
    """

    def __init__(
        self,
        steps: list[Step[CtxT]],
        hooks: list[OrchestrationHook[CtxT]] | None = None,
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
                    error_code=getattr(exc, "error_code", None),
                    error_message=str(exc),
                )
                for hook in self._hooks:
                    hook.on_failed(step.name, ctx, exc, will_halt=True)
                return "halt"

        # --- Execution ---
        start = time.perf_counter()
        try:
            step.execute(ctx)
        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000

            # CRITICAL: extract domain error_code from exception
            error_code = getattr(exc, "error_code", None)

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
                error_code=error_code,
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

        duration_ms = (time.perf_counter() - start) * 1000

        # --- Success path ---
        result = StepResult(
            status="succeeded",
            duration_ms=duration_ms,
            attempt_count=1,
        )
        ctx.step_results[step.name] = result
        for hook in self._hooks:
            hook.on_completed(step.name, ctx, result)
        return "continue"


# ===================================================================
# OntologyOrchestrationContext — concrete context for ontology extraction
# ===================================================================


@dataclass
class OntologyOrchestrationContext:
    """Mutable state per paper — one instance per extraction.

    Groups:
        Input fields (set before orchestrator.run()):
            paper_id, title, source_text, model_name, etc.
        Intermediate fields (populated by steps):
            llm_extract_response, llm_audit_responses, parsed_entities, etc.
        Trace fields (orchestrator + steps write):
            step_results, errors.
    """

    # ── Input fields ──
    paper_id: str
    title: str
    source_text: str
    model_name: str
    use_guided_decoding: bool = False
    enable_thinking: bool = False
    enable_audit: bool = True
    max_retries: int = 1
    max_attempts: int = 3
    run_id: str = ""

    # ── Intermediate fields ──
    llm_extract_response: dict | None = None
    llm_audit_responses: list[dict] = field(default_factory=list)
    audit_retry_count: int = 0
    parsed_entities: list[dict] = field(default_factory=list)
    parsed_relationships: list[dict] = field(default_factory=list)
    validation_errors: list[dict] = field(default_factory=list)
    entity_count: int = 0
    relationship_count: int = 0
    extracted_data: dict | None = None

    # ── Trace fields ──
    step_results: dict[str, StepResult] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


# ===================================================================
# LoggingOrchestrationHook — per-paper structured logging hook
# ===================================================================


class LoggingOrchestrationHook:
    """Per-paper structured logging hook. Instantiated once per extraction."""

    def __init__(self, *, paper_id: str, run_id: str) -> None:
        self._paper_id = paper_id
        self._run_id = run_id

    def _extra(self, step_name: str, *, event: str, **fields: Any) -> dict[str, Any]:
        return build_event_extra(
            event=event,
            paper_id=self._paper_id,
            run_id=self._run_id,
            step_name=step_name,
            **fields,
        )

    def on_started(self, step_name: str, ctx: OntologyOrchestrationContext) -> None:
        with scoped_log_context(**self._extra(step_name, event="ontology_step_started")):
            logger.info(
                "stage5_ontology_extraction_step_started",
                extra=self._extra(
                    step_name,
                    event="stage5_ontology_extraction_step_started",
                    status="started",
                ),
            )

    def on_skipped(self, step_name: str, ctx: OntologyOrchestrationContext, reason: str) -> None:
        with scoped_log_context(
            **self._extra(step_name, event="ontology_step_skipped", reason=reason),
        ):
            logger.info(
                "stage5_ontology_extraction_step_skipped",
                extra=self._extra(
                    step_name,
                    event="stage5_ontology_extraction_step_skipped",
                    status="skipped",
                    reason=reason,
                ),
            )

    def on_completed(self, step_name: str, ctx: OntologyOrchestrationContext, result: StepResult) -> None:
        event_fields: dict[str, Any] = {
            "duration_ms": result.duration_ms,
            "attempt_count": result.attempt_count,
            "output_summary": result.output_summary,
        }
        # Per-step token tracking
        if step_name == "llm_extract" and ctx.llm_extract_response:
            event_fields["prompt_tokens"] = ctx.llm_extract_response.get("usage", {}).get("prompt_tokens")
            event_fields["completion_tokens"] = ctx.llm_extract_response.get("usage", {}).get("completion_tokens")
        elif step_name == "llm_audit" and ctx.llm_audit_responses:
            latest = ctx.llm_audit_responses[-1]
            event_fields["prompt_tokens"] = latest.get("usage", {}).get("prompt_tokens")
            event_fields["completion_tokens"] = latest.get("usage", {}).get("completion_tokens")
        elif step_name == "validate_structure":
            event_fields["entity_count"] = ctx.entity_count
            event_fields["relationship_count"] = ctx.relationship_count

        event = f"stage5_ontology_extraction_step_{step_name}_completed"
        with scoped_log_context(**self._extra(step_name, event="ontology_step_completed", **event_fields)):
            logger.info(event, extra=self._extra(step_name, event=event, status="completed", **event_fields))

    def on_failed(self, step_name: str, ctx: OntologyOrchestrationContext, exc: Exception, will_halt: bool) -> None:
        with scoped_log_context(
            **self._extra(
                step_name,
                event="ontology_step_failed",
                error_class=type(exc).__name__,
                error_message=str(exc),
                will_halt=will_halt,
            ),
        ):
            logger.error(
                "stage5_ontology_extraction_step_failed",
                extra=self._extra(
                    step_name,
                    event="stage5_ontology_extraction_step_failed",
                    status="failed",
                    error_class=type(exc).__name__,
                    error_message=str(exc),
                    will_halt=will_halt,
                ),
            )


# ===================================================================
# build_ontology_orchestrator — factory with 5-step pipeline
# ===================================================================


def build_ontology_orchestrator(
    *,
    llm: LlmPort,
    model_name: str,
    use_guided_decoding: bool = False,
    enable_thinking: bool = False,
    enable_audit: bool = True,
    max_retries: int = 1,
    paper_id: str = "",
    run_id: str = "",
) -> ExtractionOrchestrator[OntologyOrchestrationContext]:
    """Assemble the concrete 5-step orchestration for ontology extraction.

    Steps (in order):
      1. llm_extract        — build messages + call LLM with guided decoding
      2. llm_audit          — build audit messages + call LLM (gate: enable_audit)
      3. parse_kg           — parse corrected_kg; internally retries audit call once if unparseable
      4. validate_structure — 10-layer structure validator
      5. map_to_contracts   — map validated output to Pydantic models (gate: validation succeeded)

    Hooks:
      LoggingOrchestrationHook — per-step lifecycle → structured log events
    """
    policy = resolve_inference_policy("ontology_extraction")
    extract_schema = OntologyExtractionResponse.model_json_schema()
    audit_schema = OntologyAuditResponse.model_json_schema()
    validator = StructureValidator()

    # ── Gates ──
    def _audit_gate(ctx: OntologyOrchestrationContext) -> bool:
        return ctx.enable_audit

    def _validation_passed_gate(ctx: OntologyOrchestrationContext) -> bool:
        v_result = ctx.step_results.get("validate_structure")
        return v_result is not None and v_result.status == "succeeded"

    # ── Step 1: LLM Extract ──
    def _execute_llm_extract(ctx: OntologyOrchestrationContext) -> None:
        raw_messages = build_extract_messages(title=ctx.title, source_text=ctx.source_text)
        messages = [LlmMessage(role=m["role"], content=m["content"]) for m in raw_messages]  # type: ignore[arg-type]
        policy_kwargs = policy.to_complete_kwargs()
        extra_body = dict(policy_kwargs.pop("extra_body", {}) or {})
        if ctx.use_guided_decoding:
            policy_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "ontology-extract", "schema": extract_schema},
            }
        ctk = dict(extra_body.get("chat_template_kwargs", {}))
        ctk["enable_thinking"] = ctx.enable_thinking
        extra_body["chat_template_kwargs"] = ctk
        if ctx.enable_thinking and ctx.use_guided_decoding:
            logger.warning(
                "stage5_ontology_extraction_thinking_guided_decoding_conflict",
                extra=build_event_extra(
                    event="stage5_ontology_extraction_thinking_guided_decoding_conflict",
                    paper_id=paper_id,
                    run_id=run_id,
                ),
            )
        if extra_body:
            policy_kwargs["extra_body"] = extra_body
        response = llm.complete(model=ctx.model_name, messages=messages, **policy_kwargs)
        ctx.llm_extract_response = {
            "content": response.content,
            "model": response.model,
            "usage": response.usage.model_dump(),
            "finish_reason": response.finish_reason,
        }

    # ── Step 2: LLM Audit ──
    def _execute_llm_audit(ctx: OntologyOrchestrationContext) -> None:
        if ctx.llm_extract_response is None:  # type: ignore[unreachable]
            raise StructureValidationError(
                "llm_extract must complete before llm_audit",
                error_code="NO_LLM_RESPONSE",
            )
        extracted_json = ctx.llm_extract_response["content"]
        raw_messages = build_audit_messages(
            title=ctx.title, source_text=ctx.source_text, extracted_json=extracted_json,
        )
        messages = [LlmMessage(role=m["role"], content=m["content"]) for m in raw_messages]  # type: ignore[arg-type]
        policy_kwargs = policy.to_complete_kwargs()
        extra_body = dict(policy_kwargs.pop("extra_body", {}) or {})
        if ctx.use_guided_decoding:
            policy_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "ontology-audit", "schema": audit_schema},
            }
        ctk = dict(extra_body.get("chat_template_kwargs", {}))
        ctk["enable_thinking"] = ctx.enable_thinking
        extra_body["chat_template_kwargs"] = ctk
        if ctx.enable_thinking and ctx.use_guided_decoding:
            logger.warning(
                "stage5_ontology_extraction_thinking_guided_decoding_conflict",
                extra=build_event_extra(
                    event="stage5_ontology_extraction_thinking_guided_decoding_conflict",
                    paper_id=paper_id,
                    run_id=run_id,
                ),
            )
        if extra_body:
            policy_kwargs["extra_body"] = extra_body
        response = llm.complete(model=ctx.model_name, messages=messages, **policy_kwargs)
        ctx.llm_audit_responses.append({
            "content": response.content,
            "model": response.model,
            "usage": response.usage.model_dump(),
            "finish_reason": response.finish_reason,
        })

    # ── Step 3: Parse KG (with internal audit retry) ──
    def _execute_parse_kg(ctx: OntologyOrchestrationContext) -> None:
        import json as json_lib
        import re as _re

        def _parse_json(content: str) -> dict:
            cleaned = content.strip()
            fence_match = _re.search(
                r"```(?:json)?\s*\n?(.*?)\n?```", cleaned, _re.DOTALL,
            )
            if fence_match:
                cleaned = fence_match.group(1).strip()
            return json_lib.loads(cleaned)

        def _try_parse(source_content: str, is_audit: bool) -> tuple[list[dict], list[dict]]:
            try:
                data = _parse_json(source_content)
            except json_lib.JSONDecodeError:
                raise StructureValidationError(
                    "LLM response is not valid JSON",
                    error_code="AUDIT_JSON_UNPARSEABLE" if is_audit else "EXTRACT_JSON_UNPARSEABLE",
                )
            if is_audit:
                corrected_kg_raw = data.get("corrected_kg")
                if not isinstance(corrected_kg_raw, dict):
                    raise StructureValidationError(
                        "Audit response missing or invalid 'corrected_kg' key",
                        error_code="AUDIT_CORRECTED_KG_MISSING",
                    )
                return (corrected_kg_raw.get("entities", []), corrected_kg_raw.get("relationships", []))
            else:
                return (data.get("entities", []), data.get("relationships", []))

        # Determine source
        if ctx.enable_audit and ctx.llm_audit_responses:
            source_content = ctx.llm_audit_responses[-1]["content"]
            is_audit = True
        elif ctx.llm_extract_response:
            source_content = ctx.llm_extract_response["content"]
            is_audit = False
        else:
            raise StructureValidationError(
                "No LLM response available for parsing",
                error_code="NO_LLM_RESPONSE",
            )

        # First parse attempt
        try:
            entities, relationships = _try_parse(source_content, is_audit)
        except StructureValidationError as first_error:
            import logging as _logging
            _logger = _logging.getLogger(__name__)
            _logger.warning(
                "stage5_ontology_extraction_audit_json_unparseable",
                extra=build_event_extra(
                    event="stage5_ontology_extraction_audit_json_unparseable",
                    paper_id=paper_id,
                    run_id=run_id,
                    error_code=first_error.error_code,
                    is_audit=is_audit,
                    audit_retry_count=ctx.audit_retry_count,
                ),
            )
            # Retry: only for audit, only if retries remain
            if not is_audit or ctx.audit_retry_count >= ctx.max_retries:
                raise
            # Retry LLM call
            _logger.warning(
                "stage5_ontology_extraction_audit_retry_attempted",
                extra=build_event_extra(
                    event="stage5_ontology_extraction_audit_retry_attempted",
                    paper_id=paper_id,
                    run_id=run_id,
                    audit_retry_count=ctx.audit_retry_count,
                ),
            )
            if ctx.llm_extract_response is None:  # type: ignore[unreachable]
                raise StructureValidationError(
                    "llm_extract must complete before parse_kg retry",
                    error_code="NO_LLM_RESPONSE",
                )
            extracted_json = ctx.llm_extract_response["content"]
            raw_messages = build_audit_messages(
                title=ctx.title, source_text=ctx.source_text,
                extracted_json=extracted_json, retry_note=True,
            )
            messages = [LlmMessage(role=m["role"], content=m["content"]) for m in raw_messages]  # type: ignore[arg-type]
            policy_kwargs = policy.to_complete_kwargs()
            extra_body = dict(policy_kwargs.pop("extra_body", {}) or {})
            if ctx.use_guided_decoding:
                policy_kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "ontology-audit", "schema": audit_schema},
                }
            ctk = dict(extra_body.get("chat_template_kwargs", {}))
            ctk["enable_thinking"] = ctx.enable_thinking
            extra_body["chat_template_kwargs"] = ctk
            if ctx.enable_thinking and ctx.use_guided_decoding:
                logger.warning(
                    "stage5_ontology_extraction_thinking_guided_decoding_conflict",
                    extra=build_event_extra(
                        event="stage5_ontology_extraction_thinking_guided_decoding_conflict",
                        paper_id=paper_id,
                        run_id=run_id,
                    ),
                )
            if extra_body:
                policy_kwargs["extra_body"] = extra_body
            response = llm.complete(model=ctx.model_name, messages=messages, **policy_kwargs)
            retry_response_data = {
                "content": response.content,
                "model": response.model,
                "usage": response.usage.model_dump(),
                "finish_reason": response.finish_reason,
            }
            ctx.llm_audit_responses.append(retry_response_data)
            ctx.audit_retry_count += 1

            # Extract token counts for logging (fail-soft if structure is unexpected)
            retry_usage = retry_response_data.get("usage")
            retry_prompt_tokens: int | None = None
            retry_completion_tokens: int | None = None
            if isinstance(retry_usage, dict):
                retry_prompt_tokens = retry_usage.get("prompt_tokens")
                retry_completion_tokens = retry_usage.get("completion_tokens")

            _logger.info(
                "stage5_ontology_extraction_step_llm_audit_retry_completed",
                extra=build_event_extra(
                    event="stage5_ontology_extraction_step_llm_audit_retry_completed",
                    paper_id=paper_id,
                    run_id=run_id,
                    prompt_tokens=retry_prompt_tokens,
                    completion_tokens=retry_completion_tokens,
                ),
            )
            # Second parse attempt
            retry_content = retry_response_data.get("content")
            if not isinstance(retry_content, str):
                raise StructureValidationError(
                    "Retry response content is not a string",
                    error_code="NO_LLM_RESPONSE",
                )
            try:
                entities, relationships = _try_parse(retry_content, is_audit=True)
            except StructureValidationError:
                raise

        ctx.parsed_entities = entities
        ctx.parsed_relationships = relationships

    # ── Step 4: Validate Structure ──
    def _execute_validate_structure(ctx: OntologyOrchestrationContext) -> None:
        result = validator.parse_and_check(
            entities_raw=ctx.parsed_entities,
            relationships_raw=ctx.parsed_relationships,
        )
        ctx.validation_errors = result.errors
        ctx.entity_count = result.valid_entity_count
        ctx.relationship_count = result.valid_relationship_count
        if ctx.validation_errors:
            import logging as _logging
            _logger = _logging.getLogger(__name__)
            _logger.warning(
                "stage5_ontology_extraction_validator_errors",
                extra=build_event_extra(
                    event="stage5_ontology_extraction_validator_errors",
                    paper_id=paper_id,
                    run_id=run_id,
                    error_count=len(ctx.validation_errors),
                    error_summary=[
                        {"layer": e["layer"], "message": e["message"]}
                        for e in ctx.validation_errors[:5]
                    ],
                ),
            )

    # ── Step 5: Map to Contracts ──
    def _execute_map_to_contracts(ctx: OntologyOrchestrationContext) -> None:
        from skg_pipeline.contracts.models.paper_blocks.semantics import (
            SemanticEntity, SemanticRelationship,
        )
        entities = []
        for e in ctx.parsed_entities:
            try:
                entity = SemanticEntity.model_validate(e)
                entities.append(entity.model_dump())
            except Exception:
                continue
        relationships = []
        for r in ctx.parsed_relationships:
            try:
                rel = SemanticRelationship.model_validate(r)
                relationships.append(rel.model_dump())
            except Exception:
                continue
        # Systemic failure check
        if not entities and not relationships and (ctx.parsed_entities or ctx.parsed_relationships):
            raise ContractMappingError(
                "All parsed entities and relationships failed Pydantic validation.",
            )
        ctx.extracted_data = {
            "entities": entities,
            "relationships": relationships,
        }

    # ── Assemble steps ──
    steps: list[Step[OntologyOrchestrationContext]] = [
        Step(name="llm_extract", execute=_execute_llm_extract),
        Step(name="llm_audit", execute=_execute_llm_audit, gate=_audit_gate),
        Step(name="parse_kg", execute=_execute_parse_kg),
        Step(name="validate_structure", execute=_execute_validate_structure),
        Step(name="map_to_contracts", execute=_execute_map_to_contracts,
             gate=_validation_passed_gate),
    ]

    hook = LoggingOrchestrationHook(paper_id=paper_id, run_id=run_id)
    return ExtractionOrchestrator(steps=steps, hooks=[hook])
