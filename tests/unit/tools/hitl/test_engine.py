from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from skg_pipeline.tools.hitl.engine import HITLEngine


class _FakePaperRepo:
    def count_documents(self, query_filter: dict[str, Any] | None = None) -> int:
        del query_filter
        return 11


def _runtime_with_profile() -> Any:
    return SimpleNamespace(
        hitl=SimpleNamespace(
            profiles={
                "dev": SimpleNamespace(
                    workspace_root="/workspace",
                    dataset_key="dev_local",
                )
            }
        )
    )


def test_run_export_delegates_to_exporter_with_resolved_paths(monkeypatch) -> None:
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class _FakeExporter:
        def __init__(self, paper_repo: Any) -> None:
            calls.append(("exporter_init", (paper_repo,), {}))

        def export_to_file(
            self,
            output_path: Path,
            *,
            file_format: str,
            job_id: str | None = None,
            run_paths: Any = None,
            source_connection_fingerprint: str = "unknown",
            notes: str | None = None,
        ) -> int:
            del source_connection_fingerprint, notes
            calls.append(
                (
                    "export_to_file",
                    (output_path,),
                    {"file_format": file_format, "job_id": job_id, "run_paths": run_paths},
                )
            )
            return 7

    class _FakeImporter:
        def __init__(self, paper_repo: Any) -> None:
            del paper_repo

    class _RunPaths:
        run_id = "hitl_20260427_090000_deadbeef"
        default_export_csv_path = Path("/tmp/export-run/quarantined.csv")
        default_import_csv_path = Path("/tmp/import-run/reviewed.csv")
        default_export_jsonl_path = Path("/tmp/export-run/quarantined.jsonl")
        default_import_jsonl_path = Path("/tmp/import-run/reviewed.jsonl")
        import_run_dir = Path("/tmp/import-run")

        @staticmethod
        def default_export_path(file_format: str) -> Path:
            return Path("/tmp/export-run/quarantined.csv" if file_format == "csv" else "/tmp/export-run/quarantined.jsonl")

        @staticmethod
        def default_import_path(file_format: str) -> Path:
            return Path("/tmp/import-run/reviewed.csv" if file_format == "csv" else "/tmp/import-run/reviewed.jsonl")

    run_paths = _RunPaths()
    monkeypatch.setattr("skg_pipeline.tools.hitl.engine.HITLExporter", _FakeExporter)
    monkeypatch.setattr("skg_pipeline.tools.hitl.engine.HITLImporter", _FakeImporter)
    monkeypatch.setattr(
        "skg_pipeline.tools.hitl.engine.resolve_run_paths",
        lambda **kwargs: calls.append(("resolve_run_paths", (), kwargs)) or run_paths,
    )
    monkeypatch.setattr(
        "skg_pipeline.tools.hitl.engine.ensure_export_run_directory",
        lambda paths: calls.append(("ensure_export_run_directory", (paths,), {})),
    )
    monkeypatch.setattr(
        "skg_pipeline.tools.hitl.engine.ensure_import_run_directory",
        lambda paths: calls.append(("ensure_import_run_directory", (paths,), {})),
    )
    monkeypatch.setattr(
        "skg_pipeline.tools.hitl.engine.resolve_export_path",
        lambda paths, out_override, file_format: calls.append(
            ("resolve_export_path", (paths,), {"out_override": out_override, "file_format": file_format})
        )
        or Path("/tmp/override.csv"),
    )
    monkeypatch.setattr(
        "skg_pipeline.tools.hitl.engine.shutil.copy2",
        lambda src, dst: calls.append(("copy2", (src, dst), {})),
    )

    engine = HITLEngine(
        _FakePaperRepo(),  # type: ignore[arg-type]
        runtime_config=_runtime_with_profile(),
    )
    summary = engine.run_export(
        profile="dev",
        job_id="job-123",
        run_id="hitl_20260427_090000_deadbeef",
        out="/tmp/override.csv",
        file_format="csv",
    )

    assert summary["exported_count"] == 7
    assert summary["total_count"] == 11
    assert summary["file_format"] == "csv"
    assert ("resolve_run_paths", (), {"workspace_root": "/workspace", "dataset_key": "dev_local", "run_id": "hitl_20260427_090000_deadbeef"}) in calls
    assert ("ensure_export_run_directory", (run_paths,), {}) in calls
    assert ("ensure_import_run_directory", (run_paths,), {}) in calls
    assert ("resolve_export_path", (run_paths,), {"out_override": "/tmp/override.csv", "file_format": "csv"}) in calls
    assert (
        "export_to_file",
        (run_paths.default_export_csv_path,),
        {"file_format": "csv", "job_id": "job-123", "run_paths": run_paths},
    ) in calls
    assert ("copy2", (run_paths.default_export_csv_path, run_paths.default_import_csv_path), {}) in calls
    assert ("copy2", (run_paths.default_export_csv_path, Path("/tmp/override.csv")), {}) in calls


def test_run_import_delegates_to_importer_with_in_override(monkeypatch) -> None:
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class _FakeExporter:
        def __init__(self, paper_repo: Any) -> None:
            del paper_repo

    class _FakeImporter:
        def __init__(self, paper_repo: Any) -> None:
            calls.append(("importer_init", (paper_repo,), {}))

        def import_from_file(
            self,
            input_path: Path,
            reviewer: str,
            *,
            file_format: str,
            run_paths: Any | None = None,
        ) -> dict[str, int]:
            calls.append(
                (
                    "import_from_file",
                    (input_path,),
                    {"reviewer": reviewer, "file_format": file_format, "run_paths": run_paths},
                )
            )
            return {"patched_count": 1}

    class _RunPaths:
        run_id = "hitl_20260427_090000_deadbeef"
        import_run_dir = Path("/tmp/import-run")

    run_paths = _RunPaths()
    in_path = Path("/tmp/reviewed.csv")

    monkeypatch.setattr("skg_pipeline.tools.hitl.engine.HITLExporter", _FakeExporter)
    monkeypatch.setattr("skg_pipeline.tools.hitl.engine.HITLImporter", _FakeImporter)
    monkeypatch.setattr(
        "skg_pipeline.tools.hitl.engine.resolve_run_paths",
        lambda **kwargs: calls.append(("resolve_run_paths", (), kwargs)) or run_paths,
    )
    monkeypatch.setattr(
        "skg_pipeline.tools.hitl.engine.ensure_import_run_directory",
        lambda paths: calls.append(("ensure_import_run_directory", (paths,), {})),
    )
    monkeypatch.setattr(
        "skg_pipeline.tools.hitl.engine.resolve_import_path",
        lambda paths, in_override, file_format: calls.append(
            ("resolve_import_path", (paths,), {"in_override": in_override, "file_format": file_format})
        )
        or in_path,
    )

    engine = HITLEngine(
        _FakePaperRepo(),  # type: ignore[arg-type]
        runtime_config=_runtime_with_profile(),
    )
    summary = engine.run_import(
        profile="dev",
        reviewer="alice",
        run_id=None,
        input_path="/tmp/custom-reviewed.csv",
        file_format="csv",
    )

    assert summary == {"patched_count": 1}
    assert ("resolve_run_paths", (), {"workspace_root": "/workspace", "dataset_key": "dev_local", "run_id": None}) in calls
    assert ("ensure_import_run_directory", (run_paths,), {}) in calls
    assert ("resolve_import_path", (run_paths,), {"in_override": "/tmp/custom-reviewed.csv", "file_format": "csv"}) in calls
    assert (
        "import_from_file",
        (in_path,),
        {"reviewer": "alice", "file_format": "csv", "run_paths": run_paths},
    ) in calls
