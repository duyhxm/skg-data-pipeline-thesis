from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.quality.experiments.pdf_benchmark import benchmark_runner
from scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness import (
    run_olmocr_evaluation,
)


def _raw_config_with_models(tmp_path: Path) -> dict[str, object]:
    return {
        "dataset": {
            "name": "olmOCR-Bench",
            "seed": 1,
            "id_field": "id",
            "manifest_dir": str(tmp_path / "manifests"),
            "tiers": {
                "local_debug": {
                    "split": "debug",
                    "max_files": 1,
                    "cache_dir": str(tmp_path / "cache"),
                    "pdf_dir": str(tmp_path / "pdfs"),
                    "markdown_dir": str(tmp_path / "markdown"),
                }
            },
        },
        "profiles": {
            "local_debug": {
                "device": "cpu",
                "max_files": 1,
                "models": ["marker_stub"],
            }
        },
    }


def test_olmocr_evaluator_returns_skipped_when_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown_dir = tmp_path / "markdown"
    pdf_dir = tmp_path / "pdfs"
    output_dir = tmp_path / "eval"
    markdown_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("shutil.which", lambda _: None)

    result = run_olmocr_evaluation(
        markdown_dir=markdown_dir,
        pdf_dir=pdf_dir,
        profile="local_debug",
        model="marker_stub",
        output_dir=output_dir,
    )

    assert result["status"] == "skipped"
    assert "not available" in str(result["reason"])

    artifact_path = Path(str(result["artifact_path"]))
    assert artifact_path.exists()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == "skipped"
    assert artifact["profile"] == "local_debug"


def test_runner_exports_summary_json_with_evaluation_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_dir = tmp_path / "pdfs"
    markdown_dir = tmp_path / "markdown"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    markdown_dir.mkdir(parents=True, exist_ok=True)

    (pdf_dir / "first.pdf").write_bytes(b"%PDF-1.4\n%stub\n")

    runtime_config = SimpleNamespace(
        config_path=tmp_path / "benchmark_config.yaml",
        selected_profile=SimpleNamespace(name="local_debug", device="cpu", max_files=1),
        execution_strategy="sequential",
        dataset_pdf_dir=pdf_dir,
        dataset_markdown_dir=markdown_dir,
    )

    raw_config = _raw_config_with_models(tmp_path)

    monkeypatch.setattr(benchmark_runner, "load_runtime_config", lambda *_: runtime_config)
    monkeypatch.setattr(benchmark_runner, "load_raw_config", lambda *_: raw_config)
    monkeypatch.setattr(
        benchmark_runner,
        "run_olmocr_evaluation",
        lambda **_: {
            "status": "skipped",
            "reason": "mocked evaluator unavailable",
            "artifact_path": str(tmp_path / "eval" / "olmocr-evaluation.json"),
        },
    )

    summary_path = tmp_path / "pdfmd-benchmark-summary.json"
    monkeypatch.setattr(benchmark_runner, "SUMMARY_REPORT_PATH", summary_path)

    exit_code = benchmark_runner.main(["--profile", "local_debug", "--evaluate"])

    assert exit_code == 0
    assert summary_path.exists()

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["profile"] == "local_debug"
    assert payload["model"] == "marker_stub"
    assert payload["processed"] == 1
    assert payload["failed"] == 0
    assert "total_seconds" in payload
    assert "generated_at_utc" in payload
    assert payload["evaluation"]["status"] == "skipped"
    assert payload["evaluation"]["reason"] == "mocked evaluator unavailable"
