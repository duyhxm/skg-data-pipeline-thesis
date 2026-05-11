"""Artifact writing component for benchmark experiment runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class BenchmarkArtifactWriter:
    """Writes benchmark run artifacts using schema v1-compatible keys/layout."""

    def write_run_artifacts(
        self,
        *,
        output_root: Path,
        run_id: str,
        executions: list[Any],
        system_rows: list[dict[str, Any]],
        summary: dict[str, Any],
    ) -> dict[str, Path]:
        predictions_dir = output_root / "predictions"
        performance_dir = output_root / "performance"
        predictions_dir.mkdir(parents=True, exist_ok=True)
        performance_dir.mkdir(parents=True, exist_ok=True)

        predictions_path = predictions_dir / f"predictions-{run_id}.jsonl"
        sample_perf_path = performance_dir / f"sample-perf-{run_id}.jsonl"
        system_usage_path = performance_dir / f"system-usage-{run_id}.jsonl"
        summary_path = performance_dir / f"summary-{run_id}.json"

        with predictions_path.open("w", encoding="utf-8") as handle:
            for execution in executions:
                row = {
                    "sample_id": execution.sample_id,
                    "prediction": execution.prediction,
                    "schema_compliant": execution.schema_compliant,
                    "retry": execution.retry,
                    "run_metadata": execution.run_metadata,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        with sample_perf_path.open("w", encoding="utf-8") as handle:
            for execution in executions:
                row = {
                    "sample_id": execution.sample_id,
                    "latency_ms": execution.run_metadata.get("latency_ms"),
                    "prompt_tokens": execution.run_metadata.get("prompt_tokens"),
                    "completion_tokens": execution.run_metadata.get("completion_tokens"),
                    "total_tokens": execution.run_metadata.get("total_tokens"),
                    "schema_compliant": execution.schema_compliant,
                    "retry_count": execution.retry.get("count", 0),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        with system_usage_path.open("w", encoding="utf-8") as handle:
            for row in system_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "predictions_path": predictions_path,
            "sample_perf_path": sample_perf_path,
            "system_usage_path": system_usage_path,
            "summary_path": summary_path,
        }
