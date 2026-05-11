"""Generate Docker Compose and LiteLLM config from models.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml
from jinja2 import (
    Environment,
    FileSystemLoader,
    StrictUndefined,
    TemplateNotFound,
    select_autoescape,
)

REQUIRED_MODEL_FIELDS: dict[str, type] = {
    "name": str,
    "hf_model": str,
    "port": int,
}

OPTIONAL_MODEL_FIELDS: dict[str, type] = {
    "precision": str,
    "gpu_memory_utilization": (int, float),
    "max_model_len": int,
    "gpu_count": int,
    "max_num_seqs": int,
    "max_num_batched_tokens": int,
    "swap_space_gb": (int, float),
    "extra_args": list,
}

DEFAULTS_FALLBACK = {
    "gpu_backend": "nvidia",
    "enabled": True,
    "precision": "fp8",
    "gpu_memory_utilization": 0.90,
    "max_model_len": 8192,
    "gpu_count": 1,
    "max_num_seqs": 16,
    "max_num_batched_tokens": 4096,
    "swap_space_gb": 0,
    "extra_args": [],
}

VALID_GPU_BACKENDS = {"nvidia", "rocm"}

VLLM_DTYPE_MAP = {
    "fp16": "float16",
    "bf16": "bfloat16",
    "fp32": "float32",
    "float16": "float16",
    "bfloat16": "bfloat16",
    "float32": "float32",
    "half": "half",
    "float": "float",
    "auto": "auto",
}


class ConfigError(ValueError):
    """Raised when models.yaml content is invalid."""


def _expect_type(value: Any, expected: type | tuple[type, ...], field_name: str) -> None:
    if not isinstance(value, expected):
        expected_name = (
            ", ".join(tp.__name__ for tp in expected)
            if isinstance(expected, tuple)
            else expected.__name__
        )
        raise ConfigError(
            f"Field '{field_name}' must be of type {expected_name}, got {type(value).__name__}."
        )


def _load_models_config(models_path: Path) -> list[dict[str, Any]]:
    if not models_path.exists():
        raise ConfigError(f"Models file not found: {models_path}")

    with models_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ConfigError("models.yaml root must be a mapping with keys: defaults, models.")

    defaults = data.get("defaults", {})
    if defaults is None:
        defaults = {}
    if not isinstance(defaults, dict):
        raise ConfigError("Field 'defaults' must be a mapping if provided.")

    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ConfigError("Field 'models' must be a non-empty list.")

    normalized: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    seen_ports: set[int] = set()

    for index, model in enumerate(models):
        if not isinstance(model, dict):
            raise ConfigError(f"models[{index}] must be a mapping.")

        merged = {**DEFAULTS_FALLBACK, **defaults, **model}
        for field, expected_type in REQUIRED_MODEL_FIELDS.items():
            if field not in merged:
                raise ConfigError(f"models[{index}] is missing required field '{field}'.")
            _expect_type(merged[field], expected_type, f"models[{index}].{field}")

        for field, expected_type in OPTIONAL_MODEL_FIELDS.items():
            _expect_type(merged[field], expected_type, f"models[{index}].{field}")

        if not merged["name"].strip():
            raise ConfigError(f"models[{index}].name must not be empty.")
        if merged["port"] <= 0:
            raise ConfigError(f"models[{index}].port must be > 0.")
        if merged["gpu_count"] <= 0:
            raise ConfigError(f"models[{index}].gpu_count must be > 0.")
        if not (0 < float(merged["gpu_memory_utilization"]) <= 1):
            raise ConfigError(
                f"models[{index}].gpu_memory_utilization must be between 0 and 1."
            )
        if merged["max_model_len"] <= 0:
            raise ConfigError(f"models[{index}].max_model_len must be > 0.")
        if merged["max_num_seqs"] <= 0:
            raise ConfigError(f"models[{index}].max_num_seqs must be > 0.")
        if merged["max_num_batched_tokens"] <= 0:
            raise ConfigError(f"models[{index}].max_num_batched_tokens must be > 0.")
        if float(merged["swap_space_gb"]) < 0:
            raise ConfigError(f"models[{index}].swap_space_gb must be >= 0.")

        extra_args = merged["extra_args"]
        if not all(isinstance(arg, str) for arg in extra_args):
            raise ConfigError(f"models[{index}].extra_args must contain only string values.")

        model_name = merged["name"]
        model_port = merged["port"]
        if model_name in seen_names:
            raise ConfigError(f"Duplicate model name detected: '{model_name}'.")
        if model_port in seen_ports:
            raise ConfigError(f"Duplicate model port detected: '{model_port}'.")

        seen_names.add(model_name)
        seen_ports.add(model_port)
        precision_normalized = str(merged["precision"]).strip().lower()
        merged["precision"] = precision_normalized
        merged["vllm_dtype"] = VLLM_DTYPE_MAP.get(precision_normalized, "auto")
        normalized.append(merged)

    return normalized


def _resolve_gpu_backend(cli_value: str | None, models_path: Path) -> str:
    """Resolve gpu_backend: CLI arg > models.yaml defaults > DEFAULTS_FALLBACK."""
    if cli_value is not None:
        return cli_value.lower()
    # Read gpu_backend from models.yaml defaults section.
    try:
        raw = yaml.safe_load(models_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            defaults = raw.get("defaults", {}) or {}
            yaml_val = defaults.get("gpu_backend", DEFAULTS_FALLBACK["gpu_backend"])
            return str(yaml_val).strip().lower()
    except Exception:
        pass
    return DEFAULTS_FALLBACK["gpu_backend"]


def _filter_models(
    models: list[dict[str, Any]], name_filter: list[str] | None
) -> list[dict[str, Any]]:
    """Filter models by CLI --model arg, else by enabled field.

    Priority:
      1. If ``--model`` is given on CLI, only those names are kept
         (``enabled`` field is ignored).
      2. Otherwise, only models with ``enabled: true`` are kept.
    """
    if name_filter:
        filtered = [m for m in models if m["name"] in name_filter]
        missing = set(name_filter) - {m["name"] for m in filtered}
        if missing:
            names = ", ".join(sorted(missing))
            raise ConfigError(f"Models from --model not found in config: {names}")
        if not filtered:
            raise ConfigError("No models matched the --model filter.")
        return filtered

    filtered = [
        m for m in models
        if m.get("enabled", DEFAULTS_FALLBACK["enabled"])
    ]
    if not filtered:
        raise ConfigError(
            "No enabled models found. Set enabled: true in models.yaml "
            "or use the --model CLI flag."
        )
    return filtered


def _validate_deployment(models: list[dict[str, Any]]) -> None:
    """Validate that the selected model set can be deployed together.

    Checks:
      - Sum of ``gpu_memory_utilization`` must be ≤ 1.0.
      - No duplicate ports.
    """
    total_util = sum(float(m["gpu_memory_utilization"]) for m in models)
    if total_util > 1.0:
        names = ", ".join(m["name"] for m in models)
        raise ConfigError(
            f"Deployment '{names}': total gpu_memory_utilization "
            f"({total_util:.2f}) exceeds 1.0. "
            "Reduce utilization or deploy fewer models."
        )

    ports = [m["port"] for m in models]
    if len(ports) != len(set(ports)):
        dupes = [p for p in set(ports) if ports.count(p) > 1]
        raise ConfigError(f"Duplicate ports among selected models: {dupes}")
        dupes = [p for p in set(ports) if ports.count(p) > 1]
        raise ConfigError(f"Duplicate ports among selected models: {dupes}")


def _render_template(
    env: Environment, template_name: str, context: dict[str, Any], output_path: Path
) -> None:
    try:
        template = env.get_template(template_name)
    except TemplateNotFound as exc:
        raise ConfigError(f"Template not found: {template_name}") from exc

    rendered = template.render(**context)
    output_path.write_text(rendered.rstrip() + "\n", encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    llm_server_dir = script_dir.parent

    parser = argparse.ArgumentParser(
        description="Generate docker-compose.yml and litellm_config.yaml from models.yaml."
    )
    parser.add_argument(
        "--models-file",
        type=Path,
        default=llm_server_dir / "models.yaml",
        help="Path to models.yaml (default: deploy/llm-server/models.yaml).",
    )
    parser.add_argument(
        "--docker-template",
        type=Path,
        default=llm_server_dir / "docker-compose.yml.j2",
        help="Path to docker-compose Jinja2 template.",
    )
    parser.add_argument(
        "--litellm-template",
        type=Path,
        default=llm_server_dir / "litellm_config.yaml.j2",
        help="Path to litellm config Jinja2 template.",
    )
    parser.add_argument(
        "--docker-output",
        type=Path,
        default=llm_server_dir / "docker-compose.yml",
        help="Path to rendered docker-compose.yml output.",
    )
    parser.add_argument(
        "--litellm-output",
        type=Path,
        default=llm_server_dir / "litellm_config.yaml",
        help="Path to rendered litellm_config.yaml output.",
    )
    parser.add_argument(
        "--gpu-backend",
        choices=["nvidia", "rocm"],
        default=None,
        help=(
            "GPU backend: nvidia (CUDA) or rocm (AMD). "
            "Overrides models.yaml defaults.gpu_backend if provided."
        ),
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="model_filter",
        default=None,
        help=(
            "Deploy only this model (can be repeated). "
            "Overrides the 'enabled' field. Example: --model qwen3.6-27b --model qwen3.6-35b-a3b"
        ),
    )
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    models = _load_models_config(args.models_file)
    gpu_backend = _resolve_gpu_backend(args.gpu_backend, args.models_file)
    if gpu_backend not in VALID_GPU_BACKENDS:
        raise ConfigError(f"Invalid gpu_backend '{gpu_backend}'. Must be 'nvidia' or 'rocm'.")

    # Apply model filter (CLI --model overrides enabled field)
    models = _filter_models(models, args.model_filter)
    _validate_deployment(models)

    env = Environment(
        loader=FileSystemLoader(str(args.docker_template.parent)),
        autoescape=select_autoescape(
            enabled_extensions=("html", "htm", "xml"),
            default_for_string=False,
            default=False,
        ),
        trim_blocks=True,
        lstrip_blocks=True,
        undefined=StrictUndefined,
    )

    context = {"models": models, "gpu_backend": gpu_backend}
    _render_template(
        env=env,
        template_name=args.docker_template.name,
        context=context,
        output_path=args.docker_output,
    )

    # Use a separate loader to support template paths outside the same directory.
    litellm_env = Environment(
        loader=FileSystemLoader(str(args.litellm_template.parent)),
        autoescape=select_autoescape(
            enabled_extensions=("html", "htm", "xml"),
            default_for_string=False,
            default=False,
        ),
        trim_blocks=True,
        lstrip_blocks=True,
        undefined=StrictUndefined,
    )
    _render_template(
        env=litellm_env,
        template_name=args.litellm_template.name,
        context=context,
        output_path=args.litellm_output,
    )

    print(f"Generated: {args.docker_output}")
    print(f"Generated: {args.litellm_output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ConfigError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
