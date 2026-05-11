"""Estimate required VRAM from declarative model registry."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

OVERHEAD_FACTOR = 1.15
PRECISION_BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "awq": 0.5,
    "gptq": 0.5,
}
MODEL_NAME_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*[bB]\b")
SMI_MEMORY_PATTERN = re.compile(r"(\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class ModelEstimate:
    name: str
    hf_model: str
    precision: str
    port: int
    estimate_gb: float
    estimate_source: str
    params_b: float | None = None
    gpu_count: int = 1


def _fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        _fail(f"Models file not found: {path}")
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        _fail(f"Malformed YAML in {path}: {exc}")
    if content is None:
        _fail(f"Empty YAML file: {path}")
    if not isinstance(content, dict):
        _fail(f"Top-level YAML structure must be a mapping in {path}")
    return content


def _coerce_positive_float(value: Any, field_name: str, model_name: str) -> float:
    if isinstance(value, bool):
        _fail(f"{field_name} for model '{model_name}' must be numeric, got boolean")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        _fail(f"{field_name} for model '{model_name}' must be numeric, got {value!r}")
    if parsed <= 0:
        _fail(f"{field_name} for model '{model_name}' must be > 0, got {parsed}")
    return parsed


def _coerce_positive_int(value: Any, field_name: str, model_name: str) -> int:
    if isinstance(value, bool):
        _fail(f"{field_name} for model '{model_name}' must be integer, got boolean")
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        _fail(f"{field_name} for model '{model_name}' must be integer, got {value!r}")
    if parsed <= 0:
        _fail(f"{field_name} for model '{model_name}' must be > 0, got {parsed}")
    return parsed


def _extract_params_b(hf_model: str, model_name: str) -> float:
    match = MODEL_NAME_PATTERN.search(hf_model)
    if match:
        return float(match.group(1))
    _fail(
        "Cannot infer parameter size from hf_model "
        f"'{hf_model}' for model '{model_name}'. "
        "Set explicit `vram_estimate_gb` in models.yaml."
    )
    return 0.0


def _estimate_from_formula(params_b: float, precision: str) -> float:
    bytes_per_param = PRECISION_BYTES_PER_PARAM[precision]
    return params_b * bytes_per_param * OVERHEAD_FACTOR


def _resolve_models(config: dict[str, Any]) -> list[ModelEstimate]:
    defaults = config.get("defaults", {})
    if defaults is None:
        defaults = {}
    if not isinstance(defaults, dict):
        _fail("`defaults` must be a mapping when present")

    models = config.get("models")
    if not isinstance(models, list) or not models:
        _fail("`models` must be a non-empty list")

    resolved: list[ModelEstimate] = []
    for index, model in enumerate(models):
        if not isinstance(model, dict):
            _fail(f"models[{index}] must be a mapping")

        name = model.get("name")
        hf_model = model.get("hf_model")
        port = model.get("port")
        if not isinstance(name, str) or not name.strip():
            _fail(f"models[{index}].name must be a non-empty string")
        if not isinstance(hf_model, str) or not hf_model.strip():
            _fail(f"models[{index}].hf_model must be a non-empty string")
        if port is None:
            _fail(f"models[{index}].port is required")
        port_int = _coerce_positive_int(port, "port", name)

        precision_raw = model.get("precision", defaults.get("precision", "fp16"))
        if not isinstance(precision_raw, str):
            _fail(f"precision for model '{name}' must be a string")
        precision = precision_raw.strip().lower()
        if precision not in PRECISION_BYTES_PER_PARAM:
            supported = ", ".join(sorted(PRECISION_BYTES_PER_PARAM))
            _fail(
                f"Unsupported precision '{precision_raw}' for model '{name}'. "
                f"Supported: {supported}"
            )

        gpu_count = _coerce_positive_int(
            model.get("gpu_count", defaults.get("gpu_count", 1)),
            "gpu_count",
            name,
        )
        explicit_estimate = model.get("vram_estimate_gb")
        if explicit_estimate is not None:
            estimate_gb = _coerce_positive_float(explicit_estimate, "vram_estimate_gb", name)
            resolved.append(
                ModelEstimate(
                    name=name,
                    hf_model=hf_model,
                    precision=precision,
                    port=port_int,
                    estimate_gb=estimate_gb,
                    estimate_source="explicit vram_estimate_gb",
                    params_b=None,
                    gpu_count=gpu_count,
                )
            )
            continue

        params_b = _extract_params_b(hf_model=hf_model, model_name=name)
        estimate_gb = _estimate_from_formula(params_b=params_b, precision=precision)
        resolved.append(
            ModelEstimate(
                name=name,
                hf_model=hf_model,
                precision=precision,
                port=port_int,
                estimate_gb=estimate_gb,
                estimate_source="formula (params x bytes_per_param x 1.15)",
                params_b=params_b,
                gpu_count=gpu_count,
            )
        )
    return resolved


def _parse_smi_text(raw_text: str, gpu_backend: str = "nvidia") -> float:
    """Parse SMI text and return available VRAM in GiB.

    For nvidia: input values are in MiB, divide by 1024.
    For rocm:   input values are in bytes, divide by 1073741824 (1024^3).
    """
    divisor = 1024.0 if gpu_backend == "nvidia" else 1073741824.0
    values: list[float] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = SMI_MEMORY_PATTERN.search(stripped)
        if match:
            values.append(float(match.group(1)))
    if not values:
        _fail(
            "Could not parse available VRAM from nvidia-smi text. "
            "Provide --available-vram-gb explicitly."
        )
    return sum(values) / divisor


def _format_model_line(model: ModelEstimate) -> str:
    suffix = ""
    if model.params_b is not None:
        suffix = f", params~{model.params_b:g}B"
    return (
        f"  - {model.name} ({model.precision.upper()}): ~{model.estimate_gb:.2f} GB "
        f"[source: {model.estimate_source}, gpu_count={model.gpu_count}{suffix}]"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate per-model and total VRAM requirements from deploy model registry."
        )
    )
    parser.add_argument(
        "models_file",
        help="Path to models.yaml",
    )
    parser.add_argument(
        "--available-vram-gb",
        type=float,
        default=None,
        help="Total available GPU VRAM (GB) to compare against requirement.",
    )
    parser.add_argument(
        "--nvidia-smi-text",
        default=None,
        help=(
            "Raw nvidia-smi query output text. Example: "
            "'24564\\n24564' for two 24GB GPUs."
        ),
    )
    parser.add_argument(
        "--nvidia-smi-file",
        default=None,
        help="Path to a text file containing nvidia-smi memory query output in MiB.",
    )
    parser.add_argument(
        "--gpu-backend",
        choices=["nvidia", "rocm"],
        default="nvidia",
        help="GPU backend: nvidia (MiB input) or rocm (bytes input). Default: nvidia.",
    )
    return parser


def _resolve_available_vram(args: argparse.Namespace) -> float | None:
    if args.available_vram_gb is not None:
        if args.available_vram_gb <= 0:
            _fail("--available-vram-gb must be > 0")
        return float(args.available_vram_gb)

    raw_text: str | None = None
    if args.nvidia_smi_text:
        raw_text = args.nvidia_smi_text
    elif args.nvidia_smi_file:
        smi_path = Path(args.nvidia_smi_file)
        if not smi_path.exists():
            _fail(f"--nvidia-smi-file not found: {smi_path}")
        raw_text = smi_path.read_text(encoding="utf-8")

    if raw_text is None:
        return None
    return _parse_smi_text(raw_text, gpu_backend=args.gpu_backend)


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    config = _load_yaml(Path(args.models_file))
    models = _resolve_models(config)
    total_required_gb = sum(model.estimate_gb for model in models)

    print("VRAM Requirement Summary")
    print("========================")
    print(f"Models file: {args.models_file}")
    print("Models requested:")
    for model in models:
        print(_format_model_line(model))
    print(f"Total required VRAM: ~{total_required_gb:.2f} GB")

    available_gb = _resolve_available_vram(args)
    if available_gb is None:
        print(
            "\nNo available VRAM provided. "
            "Use --available-vram-gb or --nvidia-smi-text/--nvidia-smi-file for comparison."
        )
        return 0

    print(f"Available VRAM: ~{available_gb:.2f} GB")
    if total_required_gb <= available_gb:
        headroom = available_gb - total_required_gb
        print(f"PASS: Estimated requirement fits. Headroom: ~{headroom:.2f} GB")
        return 0

    deficit = total_required_gb - available_gb
    print("\nERROR: Insufficient VRAM", file=sys.stderr)
    print(file=sys.stderr)
    print("Models requested:", file=sys.stderr)
    for model in models:
        print(
            f"  - {model.name} ({model.precision.upper()}): ~{model.estimate_gb:.2f} GB",
            file=sys.stderr,
        )
    print(f"  Total: ~{total_required_gb:.2f} GB", file=sys.stderr)
    print(file=sys.stderr)
    print(f"Available VRAM: ~{available_gb:.2f} GB", file=sys.stderr)
    print(f"Deficit: ~{deficit:.2f} GB", file=sys.stderr)
    print(file=sys.stderr)
    print("Suggestions:", file=sys.stderr)
    print("  1. Remove one or more models from deploy/llm-server/models.yaml", file=sys.stderr)
    print("  2. Switch to lower precision (e.g., fp8 -> awq/gptq)", file=sys.stderr)
    print("  3. Upgrade GPU VRAM or use multi-GPU strategy", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
