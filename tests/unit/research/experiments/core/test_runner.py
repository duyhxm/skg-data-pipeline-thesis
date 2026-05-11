from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from skg_pipeline.infrastructure.base_clients.llm.port import LlmResponse, LlmUsage
from skg_pipeline.research.experiments.core.dataset import ExperimentSample
from skg_pipeline.research.experiments.core.runner import (
    ExperimentRunner,
    PipelineStep,
    StepEngine,
    TaskExecutionPipeline,
)


class StubPrompts:
    def __init__(self) -> None:
        self.extraction_calls: list[dict[str, Any]] = []

    def render_extraction(
        self,
        *,
        content: str,
        title: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        self.extraction_calls.append(
            {
                "content": content,
                "title": title,
                "metadata": dict(metadata or {}),
            }
        )
        return [{"role": "user", "content": f"extract::{content}"}]

    def render_fix(
        self,
        *,
        title: str = "",
        original_markdown: str,
        invalid_json: str,
        validation_errors: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        del title, metadata
        return [
            {
                "role": "user",
                "content": (
                    "fix::"
                    f"{original_markdown}::"
                    f"{invalid_json}::"
                    f"{validation_errors}"
                ),
            }
        ]


@dataclass(slots=True)
class StubValidationError:
    code: str
    path: str
    message: str

    def model_dump(self, mode: str = "json") -> dict[str, Any]:
        return {"code": self.code, "path": self.path, "message": self.message}


class StubValidator:
    def __init__(self, outcomes: list[tuple[dict[str, Any] | None, list[StubValidationError]]]) -> None:
        self._outcomes = outcomes
        self.calls: list[str] = []

    def validate(self, content: str) -> tuple[dict[str, Any] | None, list[StubValidationError]]:
        self.calls.append(content)
        idx = len(self.calls) - 1
        return self._outcomes[idx]

    def format_errors_for_retry(self, errors: list[StubValidationError]) -> str:
        return "; ".join(f"{error.code}@{error.path}" for error in errors)


class StubLlm:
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
        return LlmResponse(
            content=self._responses[idx],
            model=model,
            usage=LlmUsage(prompt_tokens=10, completion_tokens=15, total_tokens=25),
            latency_ms=50,
            finish_reason="stop",
            metadata={},
        )


def _mapper(parsed: dict[str, Any]) -> dict[str, Any]:
    return {"mapped": parsed["value"]}


def test_runner_reuses_production_retry_flow() -> None:
    llm = StubLlm(responses=["invalid-json", '{"value":"ok"}'])
    validator = StubValidator(
        outcomes=[
            (None, [StubValidationError(code="SYNTAX_ERROR", path="$", message="bad json")]),
            ({"value": "ok"}, []),
        ]
    )
    sample = ExperimentSample(sample_id="s1", content="paper markdown")
    runner = ExperimentRunner(
        llm=llm,
        model_name="qwen3.6-27b",
        prompts=StubPrompts(),
        validator=validator,
        mapper=_mapper,
        max_retries=1,
    )

    result = runner.run_sample(sample)

    assert len(llm.calls) == 2
    assert llm.calls[0]["response_format"] == {"type": "json_object"}
    assert llm.calls[0]["extra_body"] is None
    assert llm.calls[1]["messages"][0]["content"].startswith("fix::paper markdown::invalid-json")
    assert result.prediction == {"mapped": "ok"}
    assert result.schema_compliant is True
    assert result.retry["count"] == 1
    assert result.validation_errors == []
    assert result.run_metadata["request_trace"]["mode"] == "response_format_json_object"


def test_runner_sets_guided_decoding_extra_body() -> None:
    llm = StubLlm(responses=['{"value":"ok"}'])
    validator = StubValidator(outcomes=[({"value": "ok"}, [])])
    sample = ExperimentSample(sample_id="s2", content="abc")
    runner = ExperimentRunner(
        llm=llm,
        model_name="qwen3.6-27b",
        prompts=StubPrompts(),
        validator=validator,
        mapper=_mapper,
        max_retries=0,
        use_guided_decoding=True,
        guided_schema={"type": "object"},
    )

    runner.run_sample(sample)

    assert llm.calls[0]["response_format"] is None
    assert llm.calls[0]["extra_body"] == {"structured_outputs": {"json": {"type": "object"}}}


def test_runner_requires_schema_when_guided_decoding_enabled() -> None:
    llm = StubLlm(responses=['{"value":"ok"}'])
    validator = StubValidator(outcomes=[({"value": "ok"}, [])])
    with pytest.raises(ValueError, match="guided_schema"):
        ExperimentRunner(
            llm=llm,
            model_name="qwen3.6-27b",
            prompts=StubPrompts(),
            validator=validator,
            mapper=_mapper,
            max_retries=0,
            use_guided_decoding=True,
            guided_schema=None,
        )


def test_runner_keeps_top_level_params_separate_from_extra_body() -> None:
    llm = StubLlm(responses=['{"value":"ok"}'])
    validator = StubValidator(outcomes=[({"value": "ok"}, [])])
    sample = ExperimentSample(sample_id="s_request", content="abc")
    runner = ExperimentRunner(
        llm=llm,
        model_name="qwen3.6-27b",
        prompts=StubPrompts(),
        validator=validator,
        mapper=_mapper,
        max_retries=0,
        request_top_level={
            "temperature": 0.3,
            "max_tokens": 512,
            "response_format": {"type": "json_object"},
        },
        request_extra_body={"top_p": 0.8},
        request_mode="response_format_json_object",
        request_flags={"use_guided_decoding": False, "enable_thinking": False},
    )

    result = runner.run_sample(sample)

    assert llm.calls[0]["temperature"] == 0.3
    assert llm.calls[0]["max_tokens"] == 512
    assert llm.calls[0]["response_format"] == {"type": "json_object"}
    assert llm.calls[0]["extra_body"] == {"top_p": 0.8}
    assert result.run_metadata["request_trace"]["provider_options"] == {"top_p": 0.8}


@pytest.mark.parametrize(
    ("request_top_level", "request_extra_body", "request_flags", "match"),
    [
        (
            {"temperature": 0.0, "max_tokens": 128, "response_format": {"type": "json_object"}},
            {"structured_outputs": {"json": {"type": "object"}}},
            {"use_guided_decoding": True, "enable_thinking": False},
            "structured_outputs cannot be combined",
        ),
    ],
)
def test_runner_fails_fast_for_invalid_request_mode_combinations(
    request_top_level: dict[str, Any],
    request_extra_body: dict[str, Any],
    request_flags: dict[str, Any],
    match: str,
) -> None:
    llm = StubLlm(responses=['{"value":"ok"}'])
    validator = StubValidator(outcomes=[({"value": "ok"}, [])])
    with pytest.raises(ValueError, match=match):
        ExperimentRunner(
            llm=llm,
            model_name="qwen3.6-27b",
            prompts=StubPrompts(),
            validator=validator,
            mapper=_mapper,
            max_retries=0,
            request_top_level=request_top_level,
            request_extra_body=request_extra_body,
            request_mode="invalid-test",
            request_flags=request_flags,
        )


def test_runner_allows_enable_thinking_in_explicit_request_payload() -> None:
    llm = StubLlm(responses=['{"value":"ok"}'])
    validator = StubValidator(outcomes=[({"value": "ok"}, [])])
    sample = ExperimentSample(sample_id="s_think", content="abc")
    runner = ExperimentRunner(
        llm=llm,
        model_name="qwen3.6-27b",
        prompts=StubPrompts(),
        validator=validator,
        mapper=_mapper,
        max_retries=0,
        request_top_level={
            "temperature": 0.0,
            "max_tokens": 128,
            "response_format": {"type": "json_object"},
        },
        request_extra_body={"chat_template_kwargs": {"enable_thinking": True}, "top_p": 1.0},
        request_mode="response_format_json_object",
        request_flags={"use_guided_decoding": False, "enable_thinking": True},
    )

    runner.run_sample(sample)
    assert llm.calls[0]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True


def test_runner_returns_empty_data_when_validation_fails() -> None:
    llm = StubLlm(responses=["bad", "still-bad"])
    validator = StubValidator(
        outcomes=[
            (None, [StubValidationError(code="TYPE_ERROR", path="authors", message="must be array")]),
            (None, [StubValidationError(code="TYPE_ERROR", path="authors", message="must be array")]),
        ]
    )
    sample = ExperimentSample(sample_id="s4", content="abc")
    runner = ExperimentRunner(
        llm=llm,
        model_name="qwen3.6-27b",
        prompts=StubPrompts(),
        validator=validator,
        mapper=_mapper,
        max_retries=1,
    )

    result = runner.run_sample(sample)

    assert result.prediction == {}
    assert result.schema_compliant is False
    assert result.retry["count"] == 1
    assert result.validation_errors[0]["code"] == "TYPE_ERROR"


def test_runner_uses_metadata_title_for_extraction_prompt_render() -> None:
    prompts = StubPrompts()
    llm = StubLlm(responses=['{"value":"ok"}'])
    validator = StubValidator(outcomes=[({"value": "ok"}, [])])
    sample = ExperimentSample(
        sample_id="s_meta",
        content="ontology abstract text",
        metadata={"title": "Knowledge Graph Paper"},
    )
    runner = ExperimentRunner(
        llm=llm,
        model_name="qwen3.6-27b",
        prompts=prompts,
        validator=validator,
        mapper=_mapper,
        max_retries=0,
    )

    runner.run_sample(sample)

    assert prompts.extraction_calls == [
        {
            "content": "ontology abstract text",
            "title": "Knowledge Graph Paper",
            "metadata": {"title": "Knowledge Graph Paper"},
        }
    ]


def test_step_engine_honors_when_branching() -> None:
    engine = StepEngine()
    pipeline = TaskExecutionPipeline(
        steps=[
            PipelineStep(
                name="first",
                step_type="a",
                execute=lambda _ctx: {"value": 1},
            ),
            PipelineStep(
                name="conditional",
                step_type="b",
                when=lambda ctx: ctx.get("enabled") is True,
                execute=lambda _ctx: {"conditional": "ran"},
            ),
        ]
    )

    disabled = engine.run_pipeline(pipeline, {"enabled": False})
    enabled = engine.run_pipeline(pipeline, {"enabled": True})

    assert disabled["value"] == 1
    assert "conditional" not in disabled
    assert disabled["executed_steps"] == ["first"]
    assert disabled["skipped_steps"] == ["conditional"]

    assert enabled["conditional"] == "ran"
    assert enabled["executed_steps"] == ["first", "conditional"]


def test_runner_executes_custom_pipeline_per_sample() -> None:
    llm = StubLlm(responses=['{"value":"ok"}'])
    validator = StubValidator(outcomes=[({"value": "ok"}, [])])
    sample = ExperimentSample(sample_id="s5", content="abc")
    custom_pipeline = TaskExecutionPipeline(
        steps=[
            PipelineStep(name="extract", step_type="llm_call"),
            PipelineStep(name="validate", step_type="validation"),
            PipelineStep(name="fix", step_type="repair", when=lambda _ctx: False),
            PipelineStep(name="audit", step_type="postprocess", when=lambda _ctx: True),
        ]
    )
    runner = ExperimentRunner(
        llm=llm,
        model_name="qwen3.6-27b",
        prompts=StubPrompts(),
        validator=validator,
        mapper=_mapper,
        max_retries=1,
        pipeline=custom_pipeline,
    )

    result = runner.run_sample(sample)

    assert result.schema_compliant is True
    assert result.retry["count"] == 0
    assert result.run_metadata["executed_steps"] == ["extract", "validate", "audit"]
    assert result.run_metadata["skipped_steps"] == ["fix"]


@pytest.mark.parametrize(
    ("should_fix", "enable_audit", "expected_executed", "expected_skipped"),
    [
        (False, False, ["extract", "validate"], ["fix", "audit"]),
        (True, False, ["extract", "validate", "fix"], ["audit"]),
        (False, True, ["extract", "validate", "audit"], ["fix"]),
        (True, True, ["extract", "validate", "fix", "audit"], []),
    ],
)
def test_step_engine_covers_fix_audit_branch_matrix(
    should_fix: bool,
    enable_audit: bool,
    expected_executed: list[str],
    expected_skipped: list[str],
) -> None:
    engine = StepEngine()
    pipeline = TaskExecutionPipeline(
        steps=[
            PipelineStep(name="extract", step_type="llm_call", execute=lambda _ctx: {"extracted": True}),
            PipelineStep(name="validate", step_type="validation", execute=lambda _ctx: {"validated": True}),
            PipelineStep(
                name="fix",
                step_type="repair",
                when=lambda ctx: bool(ctx.get("should_fix")),
                execute=lambda _ctx: {"fixed": True},
            ),
            PipelineStep(
                name="audit",
                step_type="postprocess",
                when=lambda ctx: bool(ctx.get("enable_audit")),
                execute=lambda _ctx: {"audited": True},
            ),
        ]
    )

    result = engine.run_pipeline(
        pipeline,
        {"should_fix": should_fix, "enable_audit": enable_audit},
    )

    assert result["executed_steps"] == expected_executed
    assert result["skipped_steps"] == expected_skipped
