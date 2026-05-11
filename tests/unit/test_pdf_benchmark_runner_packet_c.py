from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.quality.experiments.pdf_benchmark import benchmark_runner
from scripts.quality.experiments.pdf_benchmark.wrappers import get_wrapper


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
                },
                "vps_full": {
                    "split": "full",
                    "max_files": 100,
                    "cache_dir": str(tmp_path / "cache"),
                    "pdf_dir": str(tmp_path / "pdfs"),
                    "markdown_dir": str(tmp_path / "markdown"),
                },
            },
        },
        "profiles": {
            "local_debug": {
                "device": "cpu",
                "max_files": 1,
                "models": ["marker_stub"],
            },
            "vps_full": {
                "device": "cuda",
                "max_files": 100,
                "models": ["marker_stub"],
            },
        },
    }


def test_get_wrapper_marker_stub_returns_expected_wrapper(tmp_path: Path) -> None:
    wrapper = get_wrapper("marker_stub", markdown_dir=tmp_path / "markdown")
    assert wrapper.model_name == "marker_stub"


def test_get_wrapper_raises_for_unknown_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        get_wrapper("unknown_model", markdown_dir=tmp_path / "markdown")


def test_runner_executes_sequential_loop_with_marker_stub(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pdf_dir = tmp_path / "pdfs"
    markdown_dir = tmp_path / "markdown"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    markdown_dir.mkdir(parents=True, exist_ok=True)

    (pdf_dir / "first.pdf").write_bytes(b"%PDF-1.4\n%stub-first\n")
    (pdf_dir / "second.pdf").write_bytes(b"%PDF-1.4\n%stub-second\n")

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

    exit_code = benchmark_runner.main(["--profile", "local_debug"])

    assert exit_code == 0
    assert (markdown_dir / "first.md").exists()
    assert not (markdown_dir / "second.md").exists()

    stdout = capsys.readouterr().out
    assert "[1/1] status=ok file=first.pdf" in stdout
    assert "Benchmark summary:" in stdout
    assert '"model": "marker_stub"' in stdout


def test_runner_fails_fast_when_no_pdfs_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pdf_dir = tmp_path / "pdfs"
    markdown_dir = tmp_path / "markdown"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    markdown_dir.mkdir(parents=True, exist_ok=True)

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

    exit_code = benchmark_runner.main(["--profile", "local_debug"])

    assert exit_code == 1
    stderr = capsys.readouterr().err
    assert "No benchmark PDFs available" in stderr
