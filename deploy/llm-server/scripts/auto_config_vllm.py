#!/usr/bin/env python3
"""Auto-configure vLLM serving parameters (max_num_seqs, max_num_batched_tokens)
from available VRAM and model architecture (fetched via HuggingFace API).

Usage:
    uv run python scripts/auto_config_vllm.py \
        --models-file ../models.yaml \
        --vram-total-bytes 205822885888 \
        --gpu-backend rocm \
        --kv-cache-dtype fp8 \
        [--output-overrides ../models.auto.yaml]

Outputs a YAML snippet (to stdout or file) with overrides for each model:
    models:
      - name: qwen3.6-27b
        max_num_seqs: 72
        max_num_batched_tokens: 36864
        auto_config: true
        kv_pool_gb: 110.3
        model_weights_gb: 54.0
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import yaml

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DTYPE_BYTES: dict[str, int] = {
    "fp32": 4, "float32": 4,
    "fp16": 2, "float16": 2, "half": 2,
    "bf16": 2, "bfloat16": 2,
    "fp8": 1, "float8": 1,
}

KV_DTYPE_BYTES: dict[str, int] = {
    **DTYPE_BYTES,
}

# Safety margin: leave 20% headroom so KV cache never OOMs.
SAFETY_FACTOR: float = 0.80

# Average token budget per sequence used to derive max_num_batched_tokens.
# vLLM default is 256; we use 512 for better batching headroom.
TOKENS_PER_SEQ_FACTOR: int = 512

# Reserve a fixed VRAM overhead for Python runtime, CUDA graphs, etc. (GiB).
VRAM_OVERHEAD_GIB: float = 2.0

# Upper clamp to avoid absurdly high values on very large GPUs.
MAX_NUM_SEQS_UPPER: int = 256

# HF API timeout in seconds
HF_TIMEOUT_SEC: int = 10

# ---------------------------------------------------------------------------
# HF Config fetching
# ---------------------------------------------------------------------------

_HF_CONFIG_CACHE: dict[str, dict[str, Any] | None] = {}


def _fetch_hf_config(hf_model_name: str) -> dict[str, Any] | None:
    """Fetch ``config.json`` from HuggingFace model hub.

    Caches results so each model is fetched at most once per invocation.
    Returns ``None`` when the model is unreachable (no internet, private,
    or wrong name) — the caller falls back to heuristics.
    """
    if hf_model_name in _HF_CONFIG_CACHE:
        return _HF_CONFIG_CACHE[hf_model_name]

    url = f"https://huggingface.co/{hf_model_name}/raw/main/config.json"
    try:
        with urlopen(url, timeout=HF_TIMEOUT_SEC) as resp:
            data: dict[str, Any] = json.loads(resp.read().decode())
        _HF_CONFIG_CACHE[hf_model_name] = data
        return data
    except (URLError, json.JSONDecodeError, OSError):
        _HF_CONFIG_CACHE[hf_model_name] = None
        return None


# ---------------------------------------------------------------------------
# Parameter inference
# ---------------------------------------------------------------------------

_PARAM_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*[bB]\b")


def _infer_params_b(model_name: str, hf_model: str, hf_config: dict[str, Any] | None) -> float:
    """Infer trainable parameter count in billions.

    Priority: HF config → ``hf_model`` string → ``model_name`` string.
    """
    # 1. From HF config
    if hf_config:
        for key in ("num_parameters", "model_params", "n_params"):
            val = hf_config.get(key)
            if val is not None:
                return float(val) / 1e9

    # 2. From hf_model string (e.g. "Qwen/Qwen3.6-27B")
    match = _PARAM_PATTERN.search(hf_model)
    if match:
        return float(match.group(1))

    # 3. From model_name string (e.g. "qwen3.6-27b")
    match = _PARAM_PATTERN.search(model_name)
    if match:
        return float(match.group(1))

    raise ValueError(
        f"Cannot infer parameter size for '{model_name}' ({hf_model}). "
        "Set explicit 'vram_estimate_gb' in models.yaml."
    )


# ---------------------------------------------------------------------------
# KV cache calculation
# ---------------------------------------------------------------------------


def _resolve_cfg(hf_config: dict[str, Any]) -> dict[str, Any]:
    """Resolve the effective transformer-config dict.

    Some models (Qwen3.5, DeepSeek, etc.) nest their transformer params
    inside a ``text_config`` or ``transformer_config`` sub-key.  Flatten
    that here so the caller can always read top-level keys.
    """
    for nested_key in ("text_config", "transformer_config", "model_config"):
        nested = hf_config.get(nested_key)
        if isinstance(nested, dict):
            # Merge nested into root (nested wins)
            merged = {**hf_config, **nested}
            return merged
    return hf_config


def _calculate_kv_bytes_per_token(
    hf_config: dict[str, Any] | None,
    kv_dtype: str,
) -> float:
    """Return KV cache bytes consumed **per token** for one sequence.

    Formula (GQA):
        KV_bytes = 2 × num_layers × (hidden_size / num_heads) × num_kv_heads × dtype_bytes

    For MHA, ``num_key_value_heads == num_attention_heads`` (use ``get`` with fallback).

    If *hf_config* is unavailable, returns a conservative 0.16 MiB/token
    estimate covering typical 7–70B models.
    """
    kv_dtype_byte = KV_DTYPE_BYTES.get(kv_dtype, 2)

    if hf_config is None:
        return 0.16 * 1024 * 1024  # 0.16 MiB

    cfg = _resolve_cfg(hf_config)

    num_layers: int = (
        cfg.get("num_hidden_layers")
        or cfg.get("num_layers")
        or 64
    )
    hidden_size: int = cfg.get("hidden_size", 5120)
    num_heads: int = cfg.get("num_attention_heads", 40)
    num_kv_heads: int = cfg.get("num_key_value_heads", num_heads)
    head_dim: int = cfg.get("head_dim", 0) or (hidden_size // num_heads)

    kv_bytes_per_token = 2.0 * num_layers * head_dim * num_kv_heads * kv_dtype_byte
    return kv_bytes_per_token


# ---------------------------------------------------------------------------
# VRAM parsing
# ---------------------------------------------------------------------------


SMI_MEMORY_PATTERN = re.compile(r"(\d+(?:\.\d+)?)")


def parse_vram_from_smi_text(raw_text: str, gpu_backend: str = "nvidia") -> float:
    """Parse SMI text and return **total** VRAM in GiB.

    For nvidia: input values are in MiB → divide by 1024.
    For rocm:   input values are in bytes → divide by 1073741824 (1024^3).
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
        raise ValueError(
            "Could not parse VRAM from SMI text. "
            "Provide --vram-total-bytes explicitly."
        )
    return sum(values) / divisor


# ---------------------------------------------------------------------------
# Weight size calculation
# ---------------------------------------------------------------------------


def _model_weights_gib(params_b: float, precision: str) -> float:
    byte_count = params_b * 1e9 * DTYPE_BYTES.get(precision, 2)
    return byte_count / (1024**3)


# ---------------------------------------------------------------------------
# Main auto-configure
# ---------------------------------------------------------------------------


def auto_configure(
    vram_total_bytes: int,
    models_data: dict[str, Any],
    gpu_backend: str = "nvidia",
    kv_dtype: str = "fp8",
    *,
    safety_factor: float = SAFETY_FACTOR,
    tokens_per_seq: int = TOKENS_PER_SEQ_FACTOR,
    vram_overhead_gib: float = VRAM_OVERHEAD_GIB,
    max_seqs_upper: int = MAX_NUM_SEQS_UPPER,
) -> list[dict[str, Any]]:
    """Compute optimal vLLM parameters for every model in *models_data*.

    Returns a list of per-model override dicts with new keys:
    ``max_num_seqs``, ``max_num_batched_tokens``, ``auto_config``,
    ``auto_kv_pool_gib``, ``auto_model_weights_gib``, ``auto_params_b``.
    """
    models: list[dict[str, Any]] = models_data.get("models", [])
    defaults: dict[str, Any] = models_data.get("defaults", {}) or {}

    gpu_mem_util = float(defaults.get("gpu_memory_utilization", 0.90))
    total_vram_gib = vram_total_bytes / (1024**3)
    reserved_gib = total_vram_gib * gpu_mem_util

    overrides: list[dict[str, Any]] = []

    for idx, model in enumerate(models):
        name = str(model.get("name", f"model_{idx}"))
        hf_model = str(model.get("hf_model", ""))
        precision = str(model.get("precision", defaults.get("precision", "bf16")))
        max_model_len = int(model.get("max_model_len", defaults.get("max_model_len", 8192)))

        # ---- 1. Fetch architecture ----
        hf_config = _fetch_hf_config(hf_model)

        # ---- 2. Parameter count ----
        try:
            params_b = _infer_params_b(name, hf_model, hf_config)
        except ValueError:
            # Fall back to explicit vram_estimate_gb if available
            explicit = model.get("vram_estimate_gb")
            if explicit is not None:
                model_weights_gib = float(explicit)
                params_b = model_weights_gib / DTYPE_BYTES.get(precision, 2) * 0.85
            else:
                raise

        # ---- 3. Model weight size ----
        model_weights_gib = _model_weights_gib(params_b, precision)

        # ---- 4. KV pool ----
        kv_pool_gib = reserved_gib - model_weights_gib - vram_overhead_gib
        kv_pool_gib = max(kv_pool_gib, 1.0)  # at least 1 GiB

        # ---- 5. KV bytes per token ----
        kv_per_token_bytes = _calculate_kv_bytes_per_token(hf_config, kv_dtype)
        kv_per_seq_bytes = max_model_len * kv_per_token_bytes

        # ---- 6. max_num_seqs ----
        if kv_per_seq_bytes > 0:
            max_seqs = int(kv_pool_gib * (1024**3) / kv_per_seq_bytes * safety_factor)
            max_seqs = max(2, min(max_seqs, max_seqs_upper))
        else:
            max_seqs = 16

        # ---- 7. max_num_batched_tokens ----
        batched_tokens = max_seqs * tokens_per_seq
        batched_tokens = max(batched_tokens, 4096)

        # ---- Diagnostics ----
        hf_ok = hf_config is not None

        override: dict[str, Any] = {
            "name": name,
            "max_num_seqs": max_seqs,
            "max_num_batched_tokens": batched_tokens,
            "auto_config": True,
            "auto_kv_pool_gib": round(kv_pool_gib, 1),
            "auto_model_weights_gib": round(model_weights_gib, 1),
            "auto_params_b": round(params_b, 1),
            "auto_hf_config_loaded": hf_ok,
        }

        # Preserve existing keys not touched by auto-config
        for key in ("model_name", "port", "extra_args", "precision", "hf_model",
                     "gpu_count", "vram_estimate_gb"):
            if key in model:
                override[key] = model[key]

        overrides.append(override)

        _print_diag(name, hf_config, total_vram_gib, reserved_gib, kv_pool_gib,
                     model_weights_gib, kv_per_token_bytes, max_seqs, batched_tokens, hf_ok)

    return overrides


def _print_diag(
    name: str,
    hf_config: dict[str, Any] | None,
    total_vram: float,
    reserved: float,
    kv_pool: float,
    weights: float,
    kv_per_token: float,
    max_seqs: int,
    batched_tokens: int,
    hf_ok: bool,
) -> None:
    """Print a human-readable diagnostic block."""
    resolved = _resolve_cfg(hf_config) if hf_config else {}
    layers = (
        resolved.get("num_hidden_layers")
        or resolved.get("num_layers")
        or "?"
    ) if resolved else "?"
    kv_mb = kv_per_token / (1024 * 1024)

    print(f"\n  ── {name} ──")
    print(f"     HF config:          {'✅ loaded' if hf_ok else '⚠️  fallback (no network/private model)'}")
    print(f"     Architecture:       {layers} layers")
    print(f"     VRAM total:         {total_vram:.1f} GiB")
    print(f"     Reserved (×{reserved/total_vram:.0%}):   {reserved:.1f} GiB")
    print(f"     ─ Model weights:    {weights:.1f} GiB")
    print(f"     ─ Overhead:         {VRAM_OVERHEAD_GIB:.0f} GiB")
    print(f"     ─ KV pool:          {kv_pool:.1f} GiB")
    print(f"     KV per token:       {kv_mb:.3f} MiB")
    print(f"     KV per seq (8192):  {kv_per_token * 8192 / (1024**2):.1f} MiB")
    print(f"     ─────────────────────────────")
    print(f"     ✅ max_num_seqs:          {max_seqs}")
    print(f"     ✅ max_num_batched_tokens: {batched_tokens}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Auto-configure vLLM parameters from VRAM + HF model architecture.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--models-file",
        type=Path,
        required=True,
        help="Path to models.yaml",
    )
    parser.add_argument(
        "--vram-total-bytes",
        type=int,
        required=True,
        help="Total GPU VRAM in bytes (from nvidia-smi / rocm-smi).",
    )
    parser.add_argument(
        "--gpu-backend",
        choices=["nvidia", "rocm"],
        default="nvidia",
        help="GPU backend: nvidia or rocm (affects SMI parsing).",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        default="fp8",
        help="KV cache dtype (fp8, bf16, fp16, etc.). Default: fp8.",
    )
    parser.add_argument(
        "--output-overrides",
        type=Path,
        default=None,
        help=(
            "Write model override YAML to this path. "
            "If omitted, prints to stdout."
        ),
    )
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    # Load models.yaml
    if not args.models_file.exists():
        print(f"ERROR: models file not found: {args.models_file}", file=sys.stderr)
        return 1

    with open(args.models_file, encoding="utf-8") as f:
        models_data = yaml.safe_load(f)

    if not isinstance(models_data, dict):
        print("ERROR: models.yaml root must be a mapping.", file=sys.stderr)
        return 1

    # Compute overrides
    try:
        overrides = auto_configure(
            vram_total_bytes=args.vram_total_bytes,
            models_data=models_data,
            gpu_backend=args.gpu_backend,
            kv_dtype=args.kv_cache_dtype,
        )
    except (ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # Build output: preserve original defaults + merge auto-calculated fields into each model.
    # The output is a complete models.yaml compatible with generate_compose.py.
    output: dict[str, Any] = {
        "defaults": models_data.get("defaults", {}),
        "models": [],
    }

    # Build a lookup from original models
    original_by_name: dict[str, dict[str, Any]] = {}
    for m in models_data.get("models", []):
        original_by_name[str(m["name"])] = m

    for ov in overrides:
        name = str(ov["name"])
        merged: dict[str, Any] = dict(original_by_name.get(name, {}))
        # Override only the computed fields
        merged["max_num_seqs"] = ov["max_num_seqs"]
        merged["max_num_batched_tokens"] = ov["max_num_batched_tokens"]
        output["models"].append(merged)

    yaml_text = yaml.safe_dump(output, default_flow_style=False, sort_keys=False)

    if args.output_overrides:
        args.output_overrides.write_text(yaml_text, encoding="utf-8")
        print(f"\n✅ Auto-config written to: {args.output_overrides}")
    else:
        print(yaml_text)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(2)
