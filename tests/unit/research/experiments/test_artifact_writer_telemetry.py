from __future__ import annotations

import json
from pathlib import Path

from skg_pipeline.research.experiments.artifact_writer import BenchmarkArtifactWriter
from skg_pipeline.research.experiments.core.runner import ExperimentExecution
from skg_pipeline.research.experiments.telemetry import BenchmarkTelemetryCollector


def _execution() -> ExperimentExecution:
    return ExperimentExecution(
        sample_id="s1",
        prediction={"k": "v"},
        schema_compliant=True,
        retry={"attempted": False, "count": 0},
        run_metadata={
            "latency_ms": 10,
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "total_tokens": 3,
            "timestamp_start": "2026-01-01T00:00:00+00:00",
            "timestamp_end": "2026-01-01T00:00:01+00:00",
        },
        validation_errors=[],
    )


def test_artifact_writer_preserves_v1_layout_and_keys(tmp_path: Path) -> None:
    writer = BenchmarkArtifactWriter()
    run_id = "run-1"
    output_root = tmp_path / "output"
    summary = {"run_id": run_id, "predictions_path": "placeholder"}
    paths = writer.write_run_artifacts(
        output_root=output_root,
        run_id=run_id,
        executions=[_execution()],
        system_rows=[{"run_id": run_id, "sample_id": "s1"}],
        summary=summary,
    )
    assert paths["predictions_path"].name == "predictions-run-1.jsonl"
    assert paths["sample_perf_path"].name == "sample-perf-run-1.jsonl"
    assert paths["system_usage_path"].name == "system-usage-run-1.jsonl"
    assert paths["summary_path"].name == "summary-run-1.json"

    row = json.loads(paths["predictions_path"].read_text(encoding="utf-8").strip())
    assert set(row.keys()) == {"sample_id", "prediction", "schema_compliant", "retry", "run_metadata"}


def test_telemetry_collector_builds_summary_shape(monkeypatch) -> None:
    class _Memory:
        used = 1000
        total = 2000
        percent = 50.0

    class _Process:
        def memory_info(self):  # noqa: D401
            class _Info:
                rss = 2048

            return _Info()

        def cpu_percent(self, interval: float) -> float:  # noqa: ARG002
            return 12.0

    monkeypatch.setattr("skg_pipeline.research.experiments.telemetry.psutil.cpu_percent", lambda interval: 20.0)
    monkeypatch.setattr("skg_pipeline.research.experiments.telemetry.psutil.virtual_memory", lambda: _Memory())
    monkeypatch.setattr("skg_pipeline.research.experiments.telemetry.psutil.Process", lambda _pid: _Process())
    monkeypatch.setattr(
        "skg_pipeline.research.experiments.telemetry._read_gpu_metrics",
        lambda: {
            "gpu_available": True,
            "gpu_util_percent": 40.0,
            "vram_used_mb": 256.0,
            "vram_total_mb": 1024.0,
        },
    )

    collector = BenchmarkTelemetryCollector()
    executions = [_execution()]
    rows = collector.build_system_rows(
        run_id="run-1",
        executions=executions,
        started_at="2026-01-01T00:00:00+00:00",
        completed_at="2026-01-01T00:00:01+00:00",
    )
    summary = collector.build_run_aggregates(
        executions=executions,
        system_rows=rows,
        started_at="2026-01-01T00:00:00+00:00",
        completed_at="2026-01-01T00:00:01+00:00",
    )
    assert set(summary.keys()) == {
        "wall_time_seconds",
        "throughput_samples_per_second",
        "latency_ms",
        "token_usage",
        "system_usage",
    }
    assert summary["token_usage"]["all_tokens_total"] == 3
    # GPU availability is environment-dependent; only assert shape
    assert "gpu_available" in summary["system_usage"]
    assert "gpu_util_percent_avg" in summary["system_usage"]
    assert "gpu_samples_count" in summary["system_usage"]
    assert "vram_used_mb_avg" in summary["system_usage"]
