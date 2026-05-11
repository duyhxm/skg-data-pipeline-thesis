from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from skg_pipeline.tools.hitl.workspace import (
    EXPORT_MANIFEST_FILE,
    IMPORT_SUMMARY_FILE,
    HitlRunPaths,
    ensure_export_run_directory,
    ensure_import_run_directory,
    resolve_export_csv_path,
    resolve_export_path,
    resolve_import_path,
    resolve_run_paths,
    write_export_manifest,
    write_import_summary,
)


def test_run_folder_layout_generation(tmp_path: Path) -> None:
    paths = resolve_run_paths(
        workspace_root=tmp_path,
        dataset_key="dev_local",
        run_id="hitl_20260427_120000_1a2b3c4d",
    )

    assert paths.export_run_dir == (
        tmp_path / "datasets" / "dev_local" / "exports" / "hitl_20260427_120000_1a2b3c4d"
    )
    assert paths.import_run_dir == (
        tmp_path / "datasets" / "dev_local" / "imports" / "hitl_20260427_120000_1a2b3c4d"
    )


def test_run_id_uniqueness_and_no_overwrite_behavior(tmp_path: Path) -> None:
    first = resolve_run_paths(
        workspace_root=tmp_path,
        dataset_key="dev_local",
        now=datetime(2026, 4, 27, 9, 0, 0, tzinfo=UTC),
        entropy_seed="seed-1",
    )
    second = resolve_run_paths(
        workspace_root=tmp_path,
        dataset_key="dev_local",
        now=datetime(2026, 4, 27, 9, 0, 0, tzinfo=UTC),
        entropy_seed="seed-2",
    )

    assert first.run_id != second.run_id

    ensure_export_run_directory(first)
    with pytest.raises(FileExistsError):
        ensure_export_run_directory(first)


def test_manifest_and_summary_writer_output_schema_basics(tmp_path: Path) -> None:
    paths = HitlRunPaths(
        workspace_root=tmp_path,
        dataset_key="dev_local",
        run_id="hitl_20260427_120000_1a2b3c4d",
    )
    ensure_export_run_directory(paths)
    ensure_import_run_directory(paths)

    manifest_path = write_export_manifest(
        paths,
        query_filter={"governance.state": "QUARANTINED"},
        record_count=12,
        columns_schema_version="v1",
        export_format="csv",
        source_export_path=paths.default_export_csv_path,
        source_connection_fingerprint="mongo_dev_local",
        source_artifact_sha256="abc123",
        notes="first run",
        exported_at=datetime(2026, 4, 27, 10, 0, 0, tzinfo=UTC),
    )
    summary_path = write_import_summary(
        paths,
        reviewer="alice",
        input_file=paths.default_import_csv_path,
        import_format="csv",
        patched_count=8,
        skipped_count=4,
        skipped_concurrency_count=1,
        skipped_validation_count=3,
        warnings=["row 5 invalid"],
        imported_at=datetime(2026, 4, 27, 11, 0, 0, tzinfo=UTC),
    )

    assert manifest_path.name == EXPORT_MANIFEST_FILE
    assert summary_path.name == IMPORT_SUMMARY_FILE

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert manifest["dataset_key"] == "dev_local"
    assert manifest["run_id"] == paths.run_id
    assert manifest["record_count"] == 12
    assert manifest["query_filter"] == {"governance.state": "QUARANTINED"}
    assert manifest["export_format"] == "csv"
    assert manifest["source_artifact_sha256"] == "abc123"
    assert "exported_at" in manifest

    assert summary["dataset_key"] == "dev_local"
    assert summary["run_id"] == paths.run_id
    assert summary["reviewer"] == "alice"
    assert summary["import_format"] == "csv"
    assert summary["patched_count"] == 8
    assert summary["warnings"] == ["row 5 invalid"]
    assert "imported_at" in summary


def test_out_override_keeps_standard_manifest_location(tmp_path: Path) -> None:
    paths = resolve_run_paths(
        workspace_root=tmp_path,
        dataset_key="dev_local",
        run_id="hitl_20260427_120000_1a2b3c4d",
    )
    ensure_export_run_directory(paths)

    override_csv = tmp_path / "custom" / "manual-export.csv"
    resolved_csv = resolve_export_csv_path(paths, out_override=override_csv)

    assert resolved_csv == override_csv.resolve()
    assert paths.export_manifest_path == paths.export_run_dir / EXPORT_MANIFEST_FILE


def test_jsonl_default_paths_and_resolvers(tmp_path: Path) -> None:
    paths = resolve_run_paths(
        workspace_root=tmp_path,
        dataset_key="dev_local",
        run_id="hitl_20260427_120000_1a2b3c4d",
    )
    assert paths.default_export_jsonl_path.name == "quarantined.jsonl"
    assert paths.default_import_jsonl_path.name == "reviewed.jsonl"
    assert resolve_export_path(paths, out_override=None, file_format="jsonl") == paths.default_export_jsonl_path
    assert resolve_import_path(paths, in_override=None, file_format="jsonl") == paths.default_import_jsonl_path

