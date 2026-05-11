"""Task-agnostic experiment runner with configurable execution pipelines."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
import json
from typing import Any, Callable, Protocol, TypeVar
from uuid import uuid4

from skg_pipeline.infrastructure.base_clients.llm.port import LlmPort
from skg_pipeline.research.experiments.core.dataset import ExperimentSample

ParsedT = TypeVar("ParsedT")
ValidationErrorT = TypeVar("ValidationErrorT")


class ExperimentPromptBuilder(Protocol):
    """Render extraction and fix prompts for a task."""

    def render_extraction(
        self,
        *,
        content: str,
        title: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> list[Any]: ...

    def render_fix(
        self,
        *,
        title: str = "",
        original_markdown: str,
        invalid_json: str,
        validation_errors: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Any]: ...


class ExperimentValidator(Protocol[ParsedT, ValidationErrorT]):
    """Task-specific validator contract used by the runner."""

    def validate(self, content: str) -> tuple[ParsedT | None, list[ValidationErrorT]]: ...

    def format_errors_for_retry(self, errors: list[ValidationErrorT]) -> str: ...


class ExperimentMapper(Protocol[ParsedT]):
    """Map parsed object to task-specific output payload."""

    def __call__(self, parsed: ParsedT) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class ExperimentExecution:
    """Execution record for a single dataset sample."""

    sample_id: str
    prediction: dict[str, Any]
    schema_compliant: bool
    retry: dict[str, Any]
    run_metadata: dict[str, Any]
    validation_errors: list[dict[str, Any]]

    @property
    def extracted_data(self) -> dict[str, Any]:
        """Backward-compatible alias for legacy tests."""
        return self.prediction

    @property
    def raw_payload(self) -> dict[str, Any]:
        """Backward-compatible alias for legacy tests."""
        payload = dict(self.run_metadata)
        payload["validation_passed"] = self.schema_compliant
        payload["retry_count"] = int(self.retry.get("count", 0))
        payload["validation_errors"] = self.validation_errors
        return payload


@dataclass(frozen=True, slots=True)
class ExperimentRequestPayload:
    """Explicit request contract separating top-level params from provider extras."""

    mode: str
    top_level: dict[str, Any]
    extra_body: dict[str, Any] | None
    flags: dict[str, Any]

    def trace(self) -> dict[str, Any]:
        """Compact artifact-safe trace without embedding full guided schemas."""
        provider_options: dict[str, Any] = {}
        if self.extra_body:
            if "top_p" in self.extra_body:
                provider_options["top_p"] = self.extra_body["top_p"]
            if "structured_outputs" in self.extra_body:
                provider_options["structured_outputs"] = "json_schema"
            if "chat_template_kwargs" in self.extra_body:
                provider_options["chat_template_kwargs"] = dict(self.extra_body["chat_template_kwargs"])
        return {
            "mode": self.mode,
            "flags": dict(self.flags),
            "top_level": {
                "temperature": self.top_level["temperature"],
                "max_tokens": self.top_level["max_tokens"],
                "response_format": self.top_level.get("response_format"),
            },
            "provider_options": provider_options,
        }


StepPredicate = Callable[[dict[str, Any]], bool]
StepAction = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True, slots=True)
class PipelineStep:
    """Declarative unit of work in a task execution pipeline."""

    name: str
    step_type: str
    execute: StepAction | None = None
    when: StepPredicate = lambda _context: True


@dataclass(frozen=True, slots=True)
class TaskExecutionPipeline:
    """Per-task step graph encoded as an ordered conditional pipeline."""

    steps: list[PipelineStep]


class StepEngine:
    """Execute pipeline steps and honor per-step `when` branching."""

    def run_pipeline(
        self,
        pipeline: TaskExecutionPipeline,
        context: dict[str, Any],
        handlers: dict[str, StepAction] | None = None,
    ) -> dict[str, Any]:
        state = dict(context)
        step_handlers = handlers or {}
        executed_steps: list[str] = []
        skipped_steps: list[str] = []
        for step in pipeline.steps:
            if step.when(state):
                action = step.execute or step_handlers.get(step.step_type)
                if action is None:
                    raise ValueError(f"Missing handler for pipeline step_type '{step.step_type}'")
                updates = action(state)
                if updates:
                    state.update(updates)
                executed_steps.append(step.name)
            else:
                skipped_steps.append(step.name)
        state["executed_steps"] = executed_steps
        state["skipped_steps"] = skipped_steps
        return state


class ExperimentRunner:
    """Execute task-specific experiments with shared worker flow."""

    def __init__(
        self,
        *,
        llm: LlmPort,
        model_name: str,
        prompts: ExperimentPromptBuilder,
        validator: ExperimentValidator[Any, Any],
        mapper: ExperimentMapper[Any],
        max_retries: int = 1,
        use_guided_decoding: bool = False,
        guided_schema: dict[str, Any] | None = None,
        enable_thinking: bool = False,
        max_concurrency: int = 1,
        run_id: str | None = None,
        request_overrides: dict[str, Any] | None = None,
        request_top_level: dict[str, Any] | None = None,
        request_extra_body: dict[str, Any] | None = None,
        request_mode: str | None = None,
        request_flags: dict[str, Any] | None = None,
        pipeline: TaskExecutionPipeline | None = None,
        step_engine: StepEngine | None = None,
    ) -> None:
        self._llm = llm
        self._model_name = model_name
        self._prompts = prompts
        self._validator = validator
        self._mapper = mapper
        self._max_retries = max(0, int(max_retries))
        self._use_guided_decoding = use_guided_decoding
        self._guided_schema = guided_schema
        self._enable_thinking = enable_thinking
        self._max_concurrency = max(1, int(max_concurrency))
        self._run_id = run_id or str(uuid4())
        self._request_overrides = dict(request_overrides or {})
        self._request_payload = self._resolve_request_payload(
            request_top_level=request_top_level,
            request_extra_body=request_extra_body,
            request_mode=request_mode,
            request_flags=request_flags,
        )
        self._step_engine = step_engine or StepEngine()
        self._pipeline = pipeline or self._default_pipeline()
        self._step_handlers: dict[str, StepAction] = {
            "llm_call": self._step_extract,
            "validation": self._step_validate,
            "repair": self._step_fix,
            "postprocess": self._step_audit,
        }

    def run(self, samples: list[ExperimentSample]) -> list[ExperimentExecution]:
        """Run extraction for all provided samples."""
        if self._max_concurrency <= 1 or len(samples) <= 1:
            return [self.run_sample(sample) for sample in samples]
        with ThreadPoolExecutor(max_workers=self._max_concurrency) as executor:
            futures = [executor.submit(self.run_sample, sample) for sample in samples]
            return [future.result() for future in futures]

    def run_sample(self, sample: ExperimentSample) -> ExperimentExecution:
        """Run extraction for one sample through the configured step pipeline."""
        started_at = datetime.now(UTC).isoformat()
        initial_state = {
            "sample": sample,
            "parsed": None,
            "errors": [],
            "retry_count": 0,
            "response": None,
            "prediction": {},
            "should_retry": False,
        }
        final_state = self._step_engine.run_pipeline(
            self._pipeline,
            initial_state,
            handlers=self._step_handlers,
        )
        response = final_state.get("response")
        parsed = final_state.get("parsed")
        errors = final_state.get("errors") or []
        retry_count = int(final_state.get("retry_count", 0))
        prediction = final_state.get("prediction") or {}
        serialized_errors = [self._serialize_error(error) for error in errors]
        run_metadata = {
            "run_id": self._run_id,
            "model": getattr(response, "model", self._model_name),
            "latency_ms": getattr(response, "latency_ms", 0),
            "prompt_tokens": getattr(getattr(response, "usage", None), "prompt_tokens", 0),
            "completion_tokens": getattr(getattr(response, "usage", None), "completion_tokens", 0),
            "total_tokens": getattr(getattr(response, "usage", None), "total_tokens", 0),
            "finish_reason": getattr(response, "finish_reason", None),
            "timestamp_start": started_at,
            "timestamp_end": datetime.now(UTC).isoformat(),
            "executed_steps": list(final_state.get("executed_steps", [])),
            "skipped_steps": list(final_state.get("skipped_steps", [])),
            "request_trace": self._request_payload.trace(),
        }
        return ExperimentExecution(
            sample_id=sample.sample_id,
            prediction=prediction,
            schema_compliant=parsed is not None,
            retry={
                "attempted": retry_count > 0,
                "count": retry_count,
                "succeeded": retry_count > 0 and parsed is not None,
            },
            run_metadata=run_metadata,
            validation_errors=serialized_errors,
        )

    def _default_pipeline(self) -> TaskExecutionPipeline:
        return TaskExecutionPipeline(
            steps=[
                PipelineStep(name="extract", step_type="llm_call"),
                PipelineStep(name="validate", step_type="validation"),
                PipelineStep(
                    name="fix",
                    step_type="repair",
                    when=self._should_run_fix_step,
                ),
                PipelineStep(name="audit", step_type="postprocess"),
            ]
        )

    def _step_extract(self, context: dict[str, Any]) -> dict[str, Any]:
        sample = context["sample"]
        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
        title = metadata.get("title")
        title_text = title.strip() if isinstance(title, str) else ""
        messages = self._prompts.render_extraction(
            content=sample.content,
            title=title_text,
            metadata=metadata,
        )
        response = self._call_llm(messages=messages)
        try:
            parsed_prediction = json.loads(response.content)
        except Exception:
            parsed_prediction = {"raw_response": response.content}
        if not isinstance(parsed_prediction, dict):
            parsed_prediction = {"raw_response": response.content}
        return {
            "response": response,
            "parsed": parsed_prediction,
            "errors": [],
            "prediction": parsed_prediction,
            "should_retry": False,
        }

    def _step_validate(self, context: dict[str, Any]) -> dict[str, Any]:
        response = context["response"]
        parsed, errors = self._validator.validate(response.content)
        return {
            "parsed": parsed,
            "errors": errors,
            "should_retry": parsed is None and int(context.get("retry_count", 0)) < self._max_retries,
            "prediction": self._mapper(parsed) if parsed is not None else {},
        }

    def _should_run_fix_step(self, context: dict[str, Any]) -> bool:
        return bool(context.get("should_retry", False))

    def _step_fix(self, context: dict[str, Any]) -> dict[str, Any]:
        sample = context["sample"]
        response = context["response"]
        errors = context.get("errors") or []
        error_text = self._validator.format_errors_for_retry(errors)
        fix_messages = self._prompts.render_fix(
            original_markdown=sample.content,
            invalid_json=response.content,
            validation_errors=error_text,
        )
        fixed_response = self._call_llm(messages=fix_messages)
        parsed, fixed_errors = self._validator.validate(fixed_response.content)
        retry_count = int(context.get("retry_count", 0)) + 1
        return {
            "response": fixed_response,
            "retry_count": retry_count,
            "parsed": parsed,
            "errors": fixed_errors,
            "prediction": self._mapper(parsed) if parsed is not None else {},
            "should_retry": False,
        }

    def _step_audit(self, context: dict[str, Any]) -> dict[str, Any]:
        del context
        return {}

    def _call_llm(self, *, messages: list[Any]) -> Any:
        payload = self._request_payload
        return self._llm.complete(
            model=self._model_name,
            messages=messages,
            temperature=float(payload.top_level["temperature"]),
            max_tokens=int(payload.top_level["max_tokens"]),
            response_format=payload.top_level.get("response_format"),
            extra_body=(None if payload.extra_body is None else dict(payload.extra_body)),
        )

    def _resolve_request_payload(
        self,
        *,
        request_top_level: dict[str, Any] | None,
        request_extra_body: dict[str, Any] | None,
        request_mode: str | None,
        request_flags: dict[str, Any] | None,
    ) -> ExperimentRequestPayload:
        if request_top_level is not None or request_extra_body is not None:
            # Benchmark-framework owns request shaping. Runner only enforces
            # request-contract invariants that must hold for execution.
            return self._validate_explicit_request_payload(
                request_top_level=request_top_level,
                request_extra_body=request_extra_body,
                request_mode=request_mode or "explicit",
                request_flags=request_flags,
            )
        return self._build_request_payload_from_legacy_options()

    def _build_request_payload_from_legacy_options(self) -> ExperimentRequestPayload:
        top_level = {
            "temperature": float(self._request_overrides.get("temperature", 0.0)),
            "max_tokens": int(self._request_overrides.get("max_tokens", 2048)),
        }
        extra_body: dict[str, Any] = {}
        if "top_p" in self._request_overrides:
            extra_body["top_p"] = self._request_overrides["top_p"]
        if self._use_guided_decoding:
            if self._guided_schema is None:
                raise ValueError("guided_schema is required when use_guided_decoding=True")
            extra_body["structured_outputs"] = {"json": self._guided_schema}
            top_level["response_format"] = None
            mode = "structured_outputs_json"
        else:
            top_level["response_format"] = {"type": "json_object"}
            mode = "response_format_json_object"
        if self._enable_thinking:
            extra_body["chat_template_kwargs"] = {"enable_thinking": True}
        return self._validate_explicit_request_payload(
            request_top_level=top_level,
            request_extra_body=extra_body or None,
            request_mode=mode,
            request_flags={
                "use_guided_decoding": self._use_guided_decoding,
                "enable_thinking": self._enable_thinking,
            },
        )

    @staticmethod
    def _validate_explicit_request_payload(
        *,
        request_top_level: dict[str, Any] | None,
        request_extra_body: dict[str, Any] | None,
        request_mode: str,
        request_flags: dict[str, Any] | None,
    ) -> ExperimentRequestPayload:
        top_level = dict(request_top_level or {})
        extra_body = dict(request_extra_body or {})
        flags = dict(request_flags or {})
        allowed_top_level = {"temperature", "max_tokens", "response_format"}
        unknown_top_level = sorted(set(top_level) - allowed_top_level)
        if unknown_top_level:
            unknown = ", ".join(unknown_top_level)
            raise ValueError(f"Unknown top-level request param(s): {unknown}")
        response_format = top_level.get("response_format")
        if response_format is None and request_mode == "response_format_json_object":
            top_level["response_format"] = {"type": "json_object"}
            response_format = top_level["response_format"]
        if response_format is not None and not isinstance(response_format, dict):
            raise ValueError("response_format must be a dict when provided")
        if extra_body.get("structured_outputs") is not None and response_format is not None:
            raise ValueError(
                "Invalid benchmark request: structured_outputs cannot be combined with "
                "top-level response_format in the same LLM call."
            )
        # Note: enable_thinking is a user-controlled toggle and is intentionally
        # not restricted here. Any JSON parsing instability is handled by the
        # caller (task policy / evaluator), not by rewriting the request.
        top_level.setdefault("temperature", 0.0)
        top_level.setdefault("max_tokens", 2048)
        normalized_extra_body = extra_body or None
        return ExperimentRequestPayload(
            mode=request_mode,
            top_level=top_level,
            extra_body=normalized_extra_body,
            flags=flags,
        )

    @staticmethod
    def _serialize_error(error: Any) -> dict[str, Any]:
        if hasattr(error, "model_dump"):
            return error.model_dump(mode="json")
        if isinstance(error, dict):
            return error
        return {"message": str(error)}
