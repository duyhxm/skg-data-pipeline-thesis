"""Benchmark-local config and inference policy resolvers."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from skg_pipeline.research.experiments.contracts.ports import IConfigResolver, IInferencePolicyResolver

_BENCHMARK_POLICY_BASE: dict[str, Any] = {
    "max_retries": 1,
    "use_guided_decoding": False,
    "enable_thinking": False,
    "temperature": 0.0,
    "max_tokens": 4096,
    "top_p": 1.0,
    "concurrency": 1,
    "enable_audit": True,
}

_TASK_DEFAULTS: dict[str, dict[str, Any]] = {
    "ontology-extraction": {
        "max_retries": 0,
        "max_tokens": 4096,
        "temperature": 0.3,
        "top_p": 0.95,
    },
    "affiliation-extraction": {
        "max_retries": 1,
        "max_tokens": 5000,
        "seed": 42,
    },
    "citation-extraction": {
        "max_tokens": 5000,
        "seed": 42,
    },
}

_BENCHMARK_CONFIG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "max_retries",
        "use_guided_decoding",
        "enable_thinking",
        "temperature",
        "max_tokens",
        "top_p",
        "concurrency",
        "enable_audit",
    ],
    "properties": {
        "max_retries": {"type": "integer", "minimum": 0, "maximum": 5},
        "use_guided_decoding": {"type": "boolean"},
        "enable_thinking": {"type": "boolean"},
        "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0},
        "max_tokens": {"type": "integer", "minimum": 64, "maximum": 8192},
        "top_p": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "concurrency": {"type": "integer", "minimum": 1, "maximum": 64},
        "enable_audit": {"type": "boolean"},
        "seed": {"type": "integer", "minimum": 0, "maximum": 2**31 - 1},
    },
}


class BenchmarkLocalConfigResolver(IConfigResolver):
    """Resolve and validate benchmark-local layered config."""

    def resolve(self, *, layers: list[dict[str, Any]]) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for layer in layers:
            merged = _deep_merge(merged, layer)
        return merged

    def validate(self, *, config: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        additional_properties = bool(schema.get("additionalProperties", True))

        for key in required:
            if key not in config:
                raise ValueError(f"Missing required benchmark config key: {key}")

        if not additional_properties:
            unknown = [key for key in config.keys() if key not in properties]
            if unknown:
                raise ValueError(f"Unknown benchmark config key(s): {', '.join(sorted(unknown))}")

        validated: dict[str, Any] = {}
        for key, value in config.items():
            if key not in properties:
                validated[key] = value
                continue
            validated[key] = _validate_value(key=key, value=value, rules=properties[key])
        return validated


class BenchmarkLocalInferencePolicyResolver(IInferencePolicyResolver):
    """Resolve benchmark-local policy settings without silent fallback."""

    def resolve(self, *, task_name: str, config: dict[str, Any]) -> dict[str, Any]:
        del task_name
        resolved = dict(config)
        resolved["max_retries"] = int(resolved.get("max_retries", 0))
        resolved["concurrency"] = int(resolved.get("concurrency", 1))
        resolved["max_tokens"] = int(resolved.get("max_tokens", 2048))
        resolved["temperature"] = float(resolved.get("temperature", 0.0))
        resolved["top_p"] = float(resolved.get("top_p", 1.0))
        resolved["use_guided_decoding"] = bool(resolved.get("use_guided_decoding", False))
        resolved["enable_thinking"] = bool(resolved.get("enable_thinking", False))
        resolved["enable_audit"] = bool(resolved.get("enable_audit", True))
        if resolved.get("seed") is not None:
            resolved["seed"] = int(resolved["seed"])
        return resolved


@dataclass(frozen=True, slots=True)
class BenchmarkRequestContract:
    """Resolved LLM request contract for benchmark runs and tuning."""

    mode: str
    top_level: dict[str, Any]
    extra_body: dict[str, Any] | None
    flags: dict[str, Any]

    def trace(self) -> dict[str, Any]:
        provider_options: dict[str, Any] = {}
        if self.extra_body:
            if "top_p" in self.extra_body:
                provider_options["top_p"] = self.extra_body["top_p"]
            provider_options["guided_decoding"] = self.flags.get("use_guided_decoding", False)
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


def benchmark_policy_base() -> dict[str, Any]:
    return deepcopy(_BENCHMARK_POLICY_BASE)


def task_policy_defaults(task_name: str) -> dict[str, Any]:
    return deepcopy(_TASK_DEFAULTS.get(task_name, {}))


def benchmark_config_schema() -> dict[str, Any]:
    return deepcopy(_BENCHMARK_CONFIG_SCHEMA)


def build_benchmark_request_contract(
    *,
    task_name: str,
    config: dict[str, Any],
    guided_schema: dict[str, Any] | None,
) -> BenchmarkRequestContract:
    """Translate validated benchmark policy into an explicit LLM request contract."""
    use_guided_decoding = bool(config.get("use_guided_decoding", False))
    enable_thinking = bool(config.get("enable_thinking", False))
    top_level = {
        "temperature": float(config["temperature"]),
        "max_tokens": int(config["max_tokens"]),
    }
    extra_body: dict[str, Any] = {
        "top_p": float(config["top_p"]),
    }
    if config.get("seed") is not None:
        extra_body["seed"] = int(config["seed"])
    if use_guided_decoding:
        if guided_schema is None:
            raise ValueError(
                f"Invalid benchmark config for '{task_name}': use_guided_decoding=True requires a "
                "task response schema, but this task does not expose one."
            )
        top_level["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": task_name.replace("-", "_"), "schema": guided_schema},
        }
        mode = "guided_json_schema"
    else:
        mode = "response_format_json_object"
        top_level["response_format"] = {"type": "json_object"}

    ctk = dict(extra_body.get("chat_template_kwargs", {}))
    ctk["enable_thinking"] = enable_thinking
    extra_body["chat_template_kwargs"] = ctk
    if enable_thinking and use_guided_decoding:
        import logging

        logging.getLogger(__name__).warning(
            "benchmark_llm_thinking_guided_decoding_conflict",
            extra={"task": task_name, "enable_thinking": enable_thinking, "use_guided_decoding": use_guided_decoding},
        )
    return BenchmarkRequestContract(
        mode=mode,
        top_level=top_level,
        extra_body=extra_body or None,
        flags={
            "use_guided_decoding": use_guided_decoding,
            "enable_thinking": enable_thinking,
        },
    )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
            continue
        merged[key] = value
    return merged


def _validate_value(*, key: str, value: Any, rules: dict[str, Any]) -> Any:
    expected = rules.get("type")
    if expected == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"Config key '{key}' must be integer")
    elif expected == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"Config key '{key}' must be number")
    elif expected == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"Config key '{key}' must be boolean")

    minimum = rules.get("minimum")
    maximum = rules.get("maximum")
    if isinstance(value, (int, float)) and minimum is not None and value < minimum:
        raise ValueError(f"Config key '{key}' must be >= {minimum}")
    if isinstance(value, (int, float)) and maximum is not None and value > maximum:
        raise ValueError(f"Config key '{key}' must be <= {maximum}")
    return value

