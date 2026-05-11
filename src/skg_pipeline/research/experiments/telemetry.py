"""Telemetry collection and aggregation for benchmark experiment runs."""

from __future__ import annotations

import math
import os
import subprocess
import threading
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import psutil


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percentile
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def _read_gpu_metrics() -> dict[str, Any]:
    """Read GPU metrics from the LLM server node.

    Resolution order:
    1. SSH to remote VPS (when SKG_VPS_HOST + SKG_VPS_USER are set)
    2. Local nvidia-smi (when benchmark runs on the GPU node itself)
    3. Graceful N/A when neither is available
    """
    vps_host = os.environ.get("SKG_VPS_HOST", "").strip()
    vps_user = os.environ.get("SKG_VPS_USER", "").strip()
    not_available: dict[str, Any] = {
        "gpu_available": False,
        "gpu_util_percent": None,
        "vram_used_mb": None,
        "vram_total_mb": None,
        "note": "GPU metrics not available: set SKG_VPS_HOST+SKG_VPS_USER or run locally",
    }

    # Strategy 1: SSH to remote VPS
    if vps_host and vps_user:
        try:
            ssh_cmd = [
                "ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes",
                f"{vps_user}@{vps_host}",
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ]
            completed = subprocess.run(
                ssh_cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            line = completed.stdout.strip().splitlines()[0] if completed.stdout.strip() else ""
            if line:
                parts = [part.strip() for part in line.split(",")]
                if len(parts) >= 3:
                    return {
                        "gpu_available": True,
                        "gpu_util_percent": _safe_float(parts[0]),
                        "vram_used_mb": _safe_float(parts[1]),
                        "vram_total_mb": _safe_float(parts[2]),
                        "source": f"ssh:{vps_host}",
                    }
        except Exception:
            pass

    # Strategy 2: Local nvidia-smi
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
        line = completed.stdout.strip().splitlines()[0] if completed.stdout.strip() else ""
        if line:
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 3:
                return {
                    "gpu_available": True,
                    "gpu_util_percent": _safe_float(parts[0]),
                    "vram_used_mb": _safe_float(parts[1]),
                    "vram_total_mb": _safe_float(parts[2]),
                    "source": "local",
                }
    except Exception:
        pass

    return not_available


class GpuMonitor:
    """Background GPU metrics collector using SSH (or local nvidia-smi).

    Samples GPU utilization and VRAM usage at regular intervals during
    benchmark execution. Results are available via ``samples`` after
    ``stop()`` is called.

    Usage::

        monitor = GpuMonitor(interval_seconds=5)
        monitor.start()
        # ... run benchmark ...
        monitor.stop()
        for sample in monitor.samples:
            print(sample["gpu_util_percent"])
    """

    def __init__(self, interval_seconds: int = 5) -> None:
        self._interval = interval_seconds
        self._samples: list[dict[str, Any]] = []
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the background collection thread."""
        if self._running:
            return
        self._running = True
        self._samples.clear()
        self._thread = threading.Thread(target=self._collect, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the background collection thread."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=15)

    @property
    def samples(self) -> list[dict[str, Any]]:
        return list(self._samples)

    def _collect(self) -> None:
        while self._running:
            sample = _read_gpu_metrics()
            sample["timestamp"] = datetime.now().isoformat()
            if sample.get("gpu_available"):
                self._samples.append(sample)
            time.sleep(self._interval)


class BenchmarkTelemetryCollector:
    """Builds run-level telemetry rows and summary aggregates."""

    def build_system_rows(
        self,
        *,
        run_id: str,
        executions: list[Any],
        started_at: str,
        completed_at: str,
        gpu_samples: Sequence[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        cpu_percent = _safe_float(psutil.cpu_percent(interval=0.1))
        memory = psutil.virtual_memory()
        process = psutil.Process(os.getpid())
        process_memory_mb = _safe_float(process.memory_info().rss) / (1024 * 1024)
        process_cpu_percent = _safe_float(process.cpu_percent(interval=0.1))
        gpu_metrics = _read_gpu_metrics()  # point-in-time snapshot at end

        rows: list[dict[str, Any]] = []
        for execution in executions:
            rows.append(
                {
                    "run_id": run_id,
                    "sample_id": execution.sample_id,
                    "timestamp_start": execution.run_metadata.get("timestamp_start", started_at),
                    "timestamp_end": execution.run_metadata.get("timestamp_end", completed_at),
                    "cpu_percent": cpu_percent,
                    "ram_used_mb": _safe_float(memory.used) / (1024 * 1024),
                    "ram_total_mb": _safe_float(memory.total) / (1024 * 1024),
                    "ram_percent": _safe_float(memory.percent),
                    "process_cpu_percent": process_cpu_percent,
                    "process_ram_mb": process_memory_mb,
                    "gpu_available": bool(gpu_metrics.get("gpu_available", False)),
                    "gpu_source": gpu_metrics.get("source"),
                    "gpu_note": gpu_metrics.get("note"),
                }
            )
        return rows

    def build_run_aggregates(
        self,
        *,
        executions: list[Any],
        system_rows: list[dict[str, Any]],
        started_at: str,
        completed_at: str,
        gpu_samples: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        latency_values = [_safe_float(item.run_metadata.get("latency_ms")) for item in executions]
        prompt_tokens_total = sum(int(_safe_float(item.run_metadata.get("prompt_tokens"))) for item in executions)
        completion_tokens_total = sum(
            int(_safe_float(item.run_metadata.get("completion_tokens"))) for item in executions
        )
        total_tokens_total = sum(int(_safe_float(item.run_metadata.get("total_tokens"))) for item in executions)
        wall_seconds = max(
            0.0,
            (datetime.fromisoformat(completed_at) - datetime.fromisoformat(started_at)).total_seconds(),
        )
        throughput = (len(executions) / wall_seconds) if wall_seconds > 0 else 0.0

        # GPU aggregates from real-time monitoring samples (not point-in-time snapshot)
        gpu_samples_list = list(gpu_samples) if gpu_samples else []
        gpu_utils = [_safe_float(s["gpu_util_percent"]) for s in gpu_samples_list if s.get("gpu_util_percent") is not None]
        vram_useds = [_safe_float(s["vram_used_mb"]) for s in gpu_samples_list if s.get("vram_used_mb") is not None]
        vram_totals = [_safe_float(s["vram_total_mb"]) for s in gpu_samples_list if s.get("vram_total_mb") is not None]
        gpu_source = gpu_samples_list[0].get("source") if gpu_samples_list else None

        return {
            "wall_time_seconds": wall_seconds,
            "throughput_samples_per_second": throughput,
            "latency_ms": {
                "p50": _percentile(latency_values, 0.5),
                "p95": _percentile(latency_values, 0.95),
                "p99": _percentile(latency_values, 0.99),
                "mean": (sum(latency_values) / len(latency_values)) if latency_values else 0.0,
            },
            "token_usage": {
                "prompt_total": prompt_tokens_total,
                "completion_total": completion_tokens_total,
                "all_tokens_total": total_tokens_total,
            },
            "system_usage": {
                "cpu_percent_avg": (
                    sum(_safe_float(row["cpu_percent"]) for row in system_rows) / len(system_rows)
                    if system_rows
                    else 0.0
                ),
                "cpu_percent_max": max((_safe_float(row["cpu_percent"]) for row in system_rows), default=0.0),
                "ram_used_mb_avg": (
                    sum(_safe_float(row["ram_used_mb"]) for row in system_rows) / len(system_rows)
                    if system_rows
                    else 0.0
                ),
                "ram_used_mb_max": max((_safe_float(row["ram_used_mb"]) for row in system_rows), default=0.0),
                "process_cpu_percent_avg": (
                    sum(_safe_float(row["process_cpu_percent"]) for row in system_rows) / len(system_rows)
                    if system_rows
                    else 0.0
                ),
                "process_ram_mb_avg": (
                    sum(_safe_float(row["process_ram_mb"]) for row in system_rows) / len(system_rows)
                    if system_rows
                    else 0.0
                ),
                # GPU metrics from real-time monitoring (multiple samples during inference)
                "gpu_available": len(gpu_utils) > 0,
                "gpu_samples_count": len(gpu_utils),
                "gpu_util_percent_avg": (sum(gpu_utils) / len(gpu_utils)) if gpu_utils else None,
                "gpu_util_percent_max": max(gpu_utils) if gpu_utils else None,
                "gpu_util_percent_min": min(gpu_utils) if gpu_utils else None,
                "vram_used_mb_avg": (sum(vram_useds) / len(vram_useds)) if vram_useds else None,
                "vram_used_mb_max": max(vram_useds) if vram_useds else None,
                "vram_total_mb": max(vram_totals) if vram_totals else None,
                "gpu_source": gpu_source,
            },
        }
