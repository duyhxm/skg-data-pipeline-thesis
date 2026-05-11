"""Integration probing for LLM parameter compatibility.

These tests validate which policy-generated parameters are accepted by the
current LiteLLM -> vLLM route and store detailed artifacts for later review.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from skg_pipeline.infrastructure.base_clients.llm import LlmMessage
from skg_pipeline.infrastructure.base_clients.llm.errors import LlmError
from skg_pipeline.infrastructure.base_clients.llm.litellm_adapter import LiteLlmAdapter
from skg_pipeline.infrastructure.base_clients.llm.policy import INFERENCE_POLICIES

_API_BASE = os.environ.get("SKG_LLM_API_BASE")
_API_KEY = os.environ.get("SKG_LLM_API_KEY", "dummy")
_MODEL = os.environ.get("SKG_LLM_SMOKE_MODEL", "llm.vllm.qwen3.6-27b")
_RUN_ID = os.environ.get("SKG_LLM_PARAM_RUN_ID", "manual")
_ARTIFACT_ROOT = Path(".scratch") / "analysis" / "llm-param-validation" / "online" / _RUN_ID

pytestmark = pytest.mark.skipif(
    not _API_BASE,
    reason="SKG_LLM_API_BASE is not set; skipping parameter capability tests.",
)


@pytest.fixture
def adapter() -> LiteLlmAdapter:
    return LiteLlmAdapter(
        api_base=_API_BASE or "",
        api_key=_API_KEY,
        timeout_seconds=45.0,
        max_retries=1,
    )


def test_task_baseline_and_json_mode_matrix(adapter: LiteLlmAdapter) -> None:
    for task_name in ("affiliation_extraction", "ontology_extraction", "citation_extraction"):
        kwargs = INFERENCE_POLICIES[task_name].to_complete_kwargs()
        result = _run_case(
            adapter=adapter,
            task_name=task_name,
            case_id="task_policy_default",
            kwargs=kwargs,
        )
        _write_artifact(task_name=task_name, case_id="task_policy_default", result=result)
        assert result["ok"] is True


def test_thinking_mode_probe(adapter: LiteLlmAdapter) -> None:
    kwargs = INFERENCE_POLICIES["ontology_extraction"].to_complete_kwargs()
    result = _run_case(
        adapter=adapter,
        task_name="ontology_extraction",
        case_id="thinking_mode",
        kwargs=kwargs,
    )
    _write_artifact(task_name="ontology_extraction", case_id="thinking_mode", result=result)
    assert result["ok"] is True


def test_guided_decoding_probe(adapter: LiteLlmAdapter) -> None:
    schema = {
        "type": "object",
        "properties": {"status": {"type": "string"}, "value": {"type": "number"}},
        "required": ["status", "value"],
        "additionalProperties": False,
    }
    policy = INFERENCE_POLICIES["affiliation_extraction"].with_overrides(
        extra_body={"structured_outputs": {"json": schema}}
    )
    kwargs = policy.to_complete_kwargs()
    kwargs.pop("response_format", None)

    result = _run_case(
        adapter=adapter,
        task_name="affiliation_extraction",
        case_id="guided_decoding",
        kwargs=kwargs,
    )
    _write_artifact(task_name="affiliation_extraction", case_id="guided_decoding", result=result)
    assert result["ok"] is True


def _run_case(
    *,
    adapter: LiteLlmAdapter,
    task_name: str,
    case_id: str,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    messages = [
        LlmMessage(
            role="system",
            content="You are a strict JSON assistant.",
        ),
        LlmMessage(
            role="user",
            content=(
                f"Task={task_name}. Return a JSON object with keys status and case_id. "
                f"Set status='ok' and case_id='{case_id}'."
            ),
        ),
    ]

    payload = {
        "model": _MODEL,
        "messages": [message.model_dump(mode="json") for message in messages],
        **kwargs,
    }

    try:
        response = adapter.complete(model=_MODEL, messages=messages, **kwargs)
        parse_ok = False
        parsed: dict[str, Any] | None = None
        try:
            parsed = json.loads(response.content)
            parse_ok = isinstance(parsed, dict)
        except json.JSONDecodeError:
            parse_ok = False

        return {
            "ok": True,
            "task_name": task_name,
            "case_id": case_id,
            "request_payload": payload,
            "response": {
                "model": response.model,
                "content": response.content,
                "finish_reason": response.finish_reason,
                "latency_ms": response.latency_ms,
                "usage": response.usage.model_dump(mode="json"),
            },
            "validation": {
                "json_parse_ok": parse_ok,
                "parsed_preview": parsed,
            },
            "error": None,
        }
    except LlmError as exc:
        return {
            "ok": False,
            "task_name": task_name,
            "case_id": case_id,
            "request_payload": payload,
            "response": None,
            "validation": {"json_parse_ok": False, "parsed_preview": None},
            "error": {
                "error_class": exc.error_class,
                "error_message": exc.error_message,
            },
        }


def _write_artifact(*, task_name: str, case_id: str, result: dict[str, Any]) -> None:
    target_dir = _ARTIFACT_ROOT / task_name
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{case_id}.result.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
