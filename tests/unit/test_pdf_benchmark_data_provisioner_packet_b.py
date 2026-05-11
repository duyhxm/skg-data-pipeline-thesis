from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.quality.experiments.pdf_benchmark import benchmark_runner, data_provisioner
from scripts.quality.experiments.pdf_benchmark.config_loader import load_runtime_config


def _write_config(tmp_path: Path) -> Path:
    content = f"""
execution:
  strategy: sequential

dataset:
  name: olmOCR-Bench
  seed: 123
  id_field: id
  manifest_dir: {tmp_path / 'manifests'}
  tiers:
    local_debug:
      split: debug
      max_files: 1
      cache_dir: {tmp_path / 'cache'}
      pdf_dir: {tmp_path / 'pdfs'}
      markdown_dir: {tmp_path / 'markdown'}
    vps_full:
      split: full
      max_files: 100
      cache_dir: {tmp_path / 'cache'}
      pdf_dir: {tmp_path / 'pdfs'}
      markdown_dir: {tmp_path / 'markdown'}

profiles:
  local_debug:
    device: cpu
    max_files: 1
  vps_full:
    device: cuda
    max_files: 100
""".strip()
    config_path = tmp_path / "benchmark_config.yaml"
    config_path.write_text(content + "\n", encoding="utf-8")
    return config_path


def _stable(seed: int, rid: str) -> str:
    return hashlib.sha256(f"{seed}:{rid}".encode("utf-8")).hexdigest()


def test_plan_dataset_selection_applies_profile_limit_override() -> None:
    raw = {
        "dataset": {
            "name": "olmOCR-Bench",
            "seed": 77,
            "id_field": "record_id",
            "manifest_dir": "data/06_benchmarks/olmocr_bench/manifests",
            "tiers": {
                "local_debug": {
                    "split": "debug",
                    "max_files": 1,
                    "cache_dir": "cache",
                    "pdf_dir": "pdf",
                    "markdown_dir": "md",
                },
                "vps_full": {
                    "split": "full",
                    "max_files": 100,
                    "cache_dir": "cache",
                    "pdf_dir": "pdf",
                    "markdown_dir": "md",
                },
            },
        }
    }

    local_plan = data_provisioner.plan_dataset_selection(raw, "local_debug", limit=50)
    full_plan = data_provisioner.plan_dataset_selection(raw, "vps_full", limit=2)

    assert local_plan.planned_files == 1
    assert full_plan.planned_files == 2


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        del exc_type, exc, tb
        return False

    def read(self) -> bytes:
        return self._payload


class _FakeDatasetsModule:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows
        self.calls: list[tuple[str, str]] = []

    def load_dataset(self, name: str, *, split: str) -> list[dict[str, object]]:
        self.calls.append((name, split))
        return list(self._rows)


def test_materialize_dataset_is_deterministic_and_writes_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _write_config(tmp_path)
    runtime_config = load_runtime_config(config_path, "vps_full")

    rows = [
        {"id": "gamma", "pdf_url": "https://example.invalid/gamma.pdf", "score": 3},
        {"id": "alpha", "pdf_url": "https://example.invalid/alpha.pdf", "score": 1},
        {"id": "beta", "pdf_url": "https://example.invalid/beta.pdf", "score": 2},
    ]
    fake_datasets = _FakeDatasetsModule(rows)

    real_import = data_provisioner.importlib.import_module

    def _import_module(name: str):
        if name == "datasets":
            return fake_datasets
        return real_import(name)

    monkeypatch.setattr(data_provisioner.importlib, "import_module", _import_module)
    monkeypatch.setattr(
        data_provisioner.urllib_request,
        "urlopen",
        lambda url: _FakeResponse(payload=f"PDF:{url}".encode("utf-8")),
    )

    summary = data_provisioner.materialize_dataset(
        runtime_config,
        profile_name="vps_full",
        limit_override=2,
    )

    ranked = sorted(
        ((row["id"], _stable(123, str(row["id"]))) for row in rows),
        key=lambda item: (item[1], item[0]),
    )
    expected_ids = [item[0] for item in ranked[:2]]

    assert fake_datasets.calls == [("olmOCR-Bench", "full")]
    assert summary["selected_count"] == 2
    assert summary["selected_ids"] == expected_ids

    manifest_path = Path(str(summary["manifest_path"]))
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["selected_ids"] == expected_ids
    assert manifest["selected_count"] == 2
    assert manifest["profile"] == "vps_full"

    for selected_id in expected_ids:
        assert (tmp_path / "pdfs" / f"{selected_id}.pdf").exists()


def test_materialize_dataset_fails_when_datasets_dependency_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _write_config(tmp_path)
    runtime_config = load_runtime_config(config_path, "local_debug")

    def _import_module(name: str):
        if name == "datasets":
            raise ModuleNotFoundError("datasets")
        return __import__(name)

    monkeypatch.setattr(data_provisioner.importlib, "import_module", _import_module)

    with pytest.raises(RuntimeError, match="Missing dependency 'datasets'"):
        data_provisioner.materialize_dataset(runtime_config, "local_debug", limit_override=1)


def test_benchmark_runner_prepare_data_prints_summary_and_keeps_dry_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runtime_config = SimpleNamespace(
        config_path=Path("config/runtime/experiments/benchmark_config.yaml"),
        selected_profile=SimpleNamespace(name="local_debug", device="cpu", max_files=1),
        execution_strategy="sequential",
    )

    raw_config = {
        "dataset": {
            "name": "olmOCR-Bench",
            "seed": 1,
            "id_field": "id",
            "manifest_dir": "data/06_benchmarks/olmocr_bench/manifests",
            "tiers": {
                "local_debug": {
                    "split": "debug",
                    "max_files": 1,
                    "cache_dir": "cache",
                    "pdf_dir": "pdf",
                    "markdown_dir": "markdown",
                },
                "vps_full": {
                    "split": "full",
                    "max_files": 100,
                    "cache_dir": "cache",
                    "pdf_dir": "pdf",
                    "markdown_dir": "markdown",
                },
            },
        }
    }

    monkeypatch.setattr(benchmark_runner, "load_runtime_config", lambda *_: runtime_config)
    monkeypatch.setattr(benchmark_runner, "load_raw_config", lambda *_: raw_config)
    monkeypatch.setattr(
        benchmark_runner,
        "materialize_dataset",
        lambda *_args, **_kwargs: {
            "selected_count": 1,
            "manifest_path": "data/06_benchmarks/olmocr_bench/manifests/local_debug_n1.json",
            "output_dirs": {
                "cache_dir": "cache",
                "pdf_dir": "pdf",
                "markdown_dir": "markdown",
                "manifest_dir": "manifests",
            },
        },
    )

    exit_code = benchmark_runner.main(["--profile", "local_debug", "--prepare-data", "--dry-run"])

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Data provisioning summary:" in stdout
    assert "selected_count=1" in stdout
    assert "Dry-run enabled: skipping model execution." in stdout
