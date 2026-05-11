from __future__ import annotations

from pathlib import Path

import pytest

from skg_pipeline.research.experiments.config_resolver import (
    BenchmarkLocalConfigResolver,
    BenchmarkLocalInferencePolicyResolver,
    benchmark_config_schema,
    benchmark_policy_base,
    build_benchmark_request_contract,
    task_policy_defaults,
)


def test_config_layering_precedence_uses_trial_over_run() -> None:
    resolver = BenchmarkLocalConfigResolver()
    merged = resolver.resolve(
        layers=[
            benchmark_policy_base(),
            task_policy_defaults("ontology-extraction"),
            {"max_retries": 2, "temperature": 0.4},
            {"max_retries": 3, "temperature": 0.7},
        ]
    )
    validated = resolver.validate(config=merged, schema=benchmark_config_schema())
    assert validated["max_retries"] == 3
    assert validated["temperature"] == 0.7


def test_config_layering_precedence_applies_base_task_run_trial_order() -> None:
    resolver = BenchmarkLocalConfigResolver()
    merged = resolver.resolve(
        layers=[
            benchmark_policy_base(),
            {"temperature": 0.1, "max_tokens": 1024},
            {"temperature": 0.2, "top_p": 0.9},
            {"temperature": 0.3},
        ]
    )
    validated = resolver.validate(config=merged, schema=benchmark_config_schema())
    assert validated["temperature"] == 0.3
    assert validated["top_p"] == 0.9
    assert validated["max_tokens"] == 1024


def test_guardrails_validate_schema_and_fail_fast_for_invalid_values() -> None:
    resolver = BenchmarkLocalConfigResolver()
    policy = BenchmarkLocalInferencePolicyResolver()
    with pytest.raises(ValueError, match="Unknown benchmark config key"):
        resolver.validate(
            config={**benchmark_policy_base(), "unknown_key": "x"},
            schema=benchmark_config_schema(),
        )

    for config, match in [
        ({**benchmark_policy_base(), "concurrency": 999}, "concurrency"),
        ({**benchmark_policy_base(), "max_tokens": 50000}, "max_tokens"),
        ({**benchmark_policy_base(), "temperature": -3}, "temperature"),
        ({**benchmark_policy_base(), "top_p": 9}, "top_p"),
    ]:
        with pytest.raises(ValueError, match=match):
            resolver.validate(config=config, schema=benchmark_config_schema())

    resolved = policy.resolve(task_name="affiliation-extraction", config=benchmark_policy_base())
    assert resolved["concurrency"] == 1
    assert resolved["max_tokens"] == 4096
    assert resolved["temperature"] == 0.0
    assert resolved["top_p"] == 1.0


def test_build_request_contract_uses_json_object_mode_when_guided_disabled() -> None:
    contract = build_benchmark_request_contract(
        task_name="ontology-extraction",
        config=benchmark_policy_base(),
        guided_schema=None,
    )

    assert contract.mode == "response_format_json_object"
    assert contract.top_level["response_format"] == {"type": "json_object"}
    assert contract.extra_body is not None
    assert contract.extra_body["top_p"] == 1.0
    assert contract.extra_body["chat_template_kwargs"] == {"enable_thinking": False}


def test_build_request_contract_uses_guided_json_schema_when_guided_enabled() -> None:
    contract = build_benchmark_request_contract(
        task_name="affiliation-extraction",
        config={**benchmark_policy_base(), "use_guided_decoding": True},
        guided_schema={"type": "object"},
    )

    assert contract.mode == "guided_json_schema"
    assert contract.top_level["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "affiliation_extraction", "schema": {"type": "object"}},
    }

    # extra_body must NOT contain legacy structured_outputs
    assert "structured_outputs" not in (contract.extra_body or {})


@pytest.mark.parametrize(
    ("task_name", "config", "guided_schema", "match"),
    [
        (
            "ontology-extraction",
            {**benchmark_policy_base(), "use_guided_decoding": True},
            None,
            "requires a task response schema",
        ),
    ],
)
def test_build_request_contract_rejects_invalid_capability_combinations(
    task_name: str,
    config: dict[str, object],
    guided_schema: dict[str, object] | None,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_benchmark_request_contract(
            task_name=task_name,
            config=config,
            guided_schema=guided_schema,
        )


def test_build_request_contract_injects_enable_thinking_when_true() -> None:
    contract = build_benchmark_request_contract(
        task_name="ontology-extraction",
        config={**benchmark_policy_base(), "enable_thinking": True},
        guided_schema=None,
    )
    assert contract.flags["enable_thinking"] is True
    assert contract.extra_body is not None
    assert contract.extra_body["chat_template_kwargs"] == {"enable_thinking": True}


def test_build_request_contract_injects_enable_thinking_when_false() -> None:
    contract = build_benchmark_request_contract(
        task_name="ontology-extraction",
        config={**benchmark_policy_base(), "enable_thinking": False},
        guided_schema=None,
    )
    assert contract.flags["enable_thinking"] is False
    assert contract.extra_body is not None
    assert contract.extra_body["chat_template_kwargs"] == {"enable_thinking": False}


def test_build_request_contract_thinking_with_guided_decoding_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    caplog.set_level(logging.WARNING)
    contract = build_benchmark_request_contract(
        task_name="affiliation-extraction",
        config={**benchmark_policy_base(), "use_guided_decoding": True, "enable_thinking": True},
        guided_schema={"type": "object", "properties": {}},
    )

    assert contract.mode == "guided_json_schema"
    assert contract.extra_body is not None
    assert contract.extra_body["chat_template_kwargs"] == {"enable_thinking": True}
    assert "benchmark_llm_thinking_guided_decoding_conflict" in caplog.text


def test_trace_contains_guided_decoding_flag() -> None:
    contract = build_benchmark_request_contract(
        task_name="affiliation-extraction",
        config={**benchmark_policy_base(), "use_guided_decoding": True},
        guided_schema={"type": "object"},
    )
    trace = contract.trace()
    assert "guided_decoding" in trace["provider_options"]
    assert trace["provider_options"]["guided_decoding"] is True

    contract_no_guided = build_benchmark_request_contract(
        task_name="affiliation-extraction",
        config=benchmark_policy_base(),
        guided_schema=None,
    )
    trace_no_guided = contract_no_guided.trace()
    assert trace_no_guided["provider_options"]["guided_decoding"] is False


# ── Dedicated tests for LLM config changes (T-21) ──────────────────────────


def test_guided_decoding_sets_response_format_json_schema() -> None:
    """use_guided_decoding=True → top_level['response_format']['type'] == 'json_schema'."""
    contract = build_benchmark_request_contract(
        task_name="ontology-extraction",
        config={**benchmark_policy_base(), "use_guided_decoding": True},
        guided_schema={"type": "object"},
    )
    assert contract.top_level["response_format"]["type"] == "json_schema"
    assert contract.mode == "guided_json_schema"


def test_non_guided_sets_response_format_json_object() -> None:
    """use_guided_decoding=False → top_level['response_format']['type'] == 'json_object'."""
    contract = build_benchmark_request_contract(
        task_name="ontology-extraction",
        config=benchmark_policy_base(),
        guided_schema=None,
    )
    assert contract.top_level["response_format"]["type"] == "json_object"
    assert contract.mode == "response_format_json_object"


def test_structured_outputs_not_in_contract() -> None:
    """extra_body does NOT contain legacy 'structured_outputs' key."""
    contract = build_benchmark_request_contract(
        task_name="ontology-extraction",
        config={**benchmark_policy_base(), "use_guided_decoding": True},
        guided_schema={"type": "object"},
    )
    assert "structured_outputs" not in (contract.extra_body or {})
    # Also verify no reference in trace
    trace = contract.trace()
    assert "structured_outputs" not in str(trace)


def test_benchmark_module_does_not_import_infra_policy_file() -> None:
    experiments_root = (
        Path(__file__).resolve().parents[4] / "src" / "skg_pipeline" / "research" / "experiments"
    )
    for file_path in experiments_root.rglob("*.py"):
        content = file_path.read_text(encoding="utf-8")
        assert "infrastructure.base_clients.llm.policy" not in content
