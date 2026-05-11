"""Workspace and run metadata contract for HITL export/import."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

DEFAULT_WORKSPACE_ROOT = Path("data/pipeline/hitl")
EXPORT_DIRNAME = "exports"
IMPORT_DIRNAME = "imports"
DATASETS_DIRNAME = "datasets"
EXPORT_CSV_FILE = "quarantined.csv"
IMPORT_CSV_FILE = "reviewed.csv"
EXPORT_JSONL_FILE = "quarantined.jsonl"
IMPORT_JSONL_FILE = "reviewed.jsonl"
EXPORT_MANIFEST_FILE = "export_manifest.json"
IMPORT_SUMMARY_FILE = "import_summary.json"
HITL_FILE_FORMATS = {"csv", "jsonl"}

_RUN_ID_PATTERN = re.compile(r"^hitl_\d{8}_\d{6}_[a-f0-9]{8}$")


@dataclass(frozen=True, slots=True)
class HitlRunPaths:
    """Resolved canonical directories and metadata files for one HITL run."""

    workspace_root: Path
    dataset_key: str
    run_id: str

    @property
    def dataset_root(self) -> Path:
        return (
            self.workspace_root
            / DATASETS_DIRNAME
            / self.dataset_key
        )

    @property
    def export_run_dir(self) -> Path:
        return self.dataset_root / EXPORT_DIRNAME / self.run_id

    @property
    def import_run_dir(self) -> Path:
        return self.dataset_root / IMPORT_DIRNAME / self.run_id

    @property
    def export_manifest_path(self) -> Path:
        return self.export_run_dir / EXPORT_MANIFEST_FILE

    @property
    def import_summary_path(self) -> Path:
        return self.import_run_dir / IMPORT_SUMMARY_FILE

    @property
    def default_export_csv_path(self) -> Path:
        return self.export_run_dir / EXPORT_CSV_FILE

    @property
    def default_import_csv_path(self) -> Path:
        return self.import_run_dir / IMPORT_CSV_FILE

    @property
    def default_export_jsonl_path(self) -> Path:
        return self.export_run_dir / EXPORT_JSONL_FILE

    @property
    def default_import_jsonl_path(self) -> Path:
        return self.import_run_dir / IMPORT_JSONL_FILE

    def default_export_path(self, file_format: str) -> Path:
        normalized = normalize_file_format(file_format)
        if normalized == "csv":
            return self.default_export_csv_path
        return self.default_export_jsonl_path

    def default_import_path(self, file_format: str) -> Path:
        normalized = normalize_file_format(file_format)
        if normalized == "csv":
            return self.default_import_csv_path
        return self.default_import_jsonl_path


def normalize_file_format(file_format: str | None) -> str:
    normalized = str(file_format or "csv").strip().lower()
    if normalized not in HITL_FILE_FORMATS:
        raise ValueError(f"Unsupported HITL file format `{file_format}`. Supported: csv, jsonl.")
    return normalized


def resolve_workspace_root(workspace_root: str | Path | None = None) -> Path:
    """Resolve workspace root while preserving deterministic default location."""
    candidate = Path(workspace_root) if workspace_root else DEFAULT_WORKSPACE_ROOT
    return candidate.expanduser().resolve()


def resolve_dataset_key(
    dataset_key: str | None = None,
    *,
    source_connection_fingerprint: str | None = None,
) -> str:
    """Resolve a safe dataset namespace from override or fingerprint."""
    raw = (dataset_key or source_connection_fingerprint or "default").strip().lower()
    normalized = re.sub(r"[^a-z0-9._-]+", "_", raw)
    normalized = normalized.strip("._-")
    return normalized or "default"


def resolve_run_id(
    run_id: str | None = None,
    *,
    now: datetime | None = None,
    entropy_seed: str | None = None,
) -> str:
    """Resolve run_id by validating input or generating a deterministic format."""
    if run_id:
        if not _RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError(
                "run_id must match pattern: hitl_YYYYMMDD_HHMMSS_<8 hex chars>."
            )
        return run_id

    timestamp = (now or datetime.now(tz=UTC)).strftime("%Y%m%d_%H%M%S")
    entropy = entropy_seed or uuid4().hex
    short_hash = hashlib.sha1(entropy.encode("utf-8")).hexdigest()[:8]  # noqa: S324
    return f"hitl_{timestamp}_{short_hash}"


def resolve_import_run_id(
    *,
    run_id: str | None = None,
    input_csv_path: str | Path | None = None,
) -> str:
    """Resolve import run_id from explicit value or inferred standard path."""
    if run_id:
        return resolve_run_id(run_id)
    if input_csv_path is None:
        raise ValueError("run_id is required when input path is not provided.")

    csv_path = Path(input_csv_path)
    for part in csv_path.parts:
        if _RUN_ID_PATTERN.fullmatch(part):
            return part
    raise ValueError("Unable to infer run_id from input path.")


def resolve_run_paths(
    *,
    workspace_root: str | Path | None = None,
    dataset_key: str | None = None,
    source_connection_fingerprint: str | None = None,
    run_id: str | None = None,
    now: datetime | None = None,
    entropy_seed: str | None = None,
) -> HitlRunPaths:
    """Build canonical HITL run paths for export/import artifacts."""
    return HitlRunPaths(
        workspace_root=resolve_workspace_root(workspace_root),
        dataset_key=resolve_dataset_key(
            dataset_key,
            source_connection_fingerprint=source_connection_fingerprint,
        ),
        run_id=resolve_run_id(run_id, now=now, entropy_seed=entropy_seed),
    )


def ensure_export_run_directory(paths: HitlRunPaths) -> Path:
    """Create export run directory once; fail if run already exists."""
    run_dir = paths.export_run_dir
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=False)
    return run_dir


def ensure_import_run_directory(paths: HitlRunPaths) -> Path:
    """Create import run directory once; fail if run already exists."""
    run_dir = paths.import_run_dir
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=False)
    return run_dir


def resolve_export_csv_path(paths: HitlRunPaths, out_override: str | Path | None) -> Path:
    """Resolve export CSV location without changing canonical metadata location."""
    return resolve_export_path(paths, out_override=out_override, file_format="csv")


def resolve_export_path(
    paths: HitlRunPaths,
    *,
    out_override: str | Path | None,
    file_format: str,
) -> Path:
    """Resolve export artifact path for csv/jsonl without moving metadata location."""
    normalized = normalize_file_format(file_format)
    if out_override is None:
        return paths.default_export_path(normalized)
    return Path(out_override).expanduser().resolve()


def resolve_import_csv_path(paths: HitlRunPaths, in_override: str | Path | None) -> Path:
    """Resolve import CSV input while preserving canonical summary location."""
    return resolve_import_path(paths, in_override=in_override, file_format="csv")


def resolve_import_path(
    paths: HitlRunPaths,
    *,
    in_override: str | Path | None,
    file_format: str,
) -> Path:
    """Resolve import artifact path for csv/jsonl while preserving summary location."""
    normalized = normalize_file_format(file_format)
    if in_override is None:
        return paths.default_import_path(normalized)
    return Path(in_override).expanduser().resolve()


def write_export_manifest(
    paths: HitlRunPaths,
    *,
    query_filter: dict[str, Any],
    record_count: int,
    columns_schema_version: str,
    export_format: str,
    source_export_path: str | Path,
    source_connection_fingerprint: str,
    source_artifact_sha256: str,
    notes: str | None = None,
    exported_at: datetime | None = None,
) -> Path:
    """Write export manifest in canonical run folder without overwrite."""
    payload = {
        "dataset_key": paths.dataset_key,
        "run_id": paths.run_id,
        "exported_at": (exported_at or datetime.now(tz=UTC)).isoformat(),
        "query_filter": query_filter,
        "record_count": int(record_count),
        "columns_schema_version": columns_schema_version,
        "export_format": normalize_file_format(export_format),
        "source_export_path": str(source_export_path),
        "source_connection_fingerprint": source_connection_fingerprint,
        "source_artifact_sha256": source_artifact_sha256,
        "notes": notes or "",
    }
    return _write_json_once(paths.export_manifest_path, payload)


def write_import_summary(
    paths: HitlRunPaths,
    *,
    reviewer: str,
    input_file: str | Path,
    import_format: str,
    patched_count: int,
    skipped_count: int,
    skipped_concurrency_count: int,
    skipped_validation_count: int,
    warnings: list[str] | None = None,
    imported_at: datetime | None = None,
) -> Path:
    """Write import summary in canonical run folder without overwrite."""
    payload = {
        "dataset_key": paths.dataset_key,
        "run_id": paths.run_id,
        "imported_at": (imported_at or datetime.now(tz=UTC)).isoformat(),
        "reviewer": reviewer,
        "input_file": str(input_file),
        "import_format": normalize_file_format(import_format),
        "patched_count": int(patched_count),
        "skipped_count": int(skipped_count),
        "skipped_concurrency_count": int(skipped_concurrency_count),
        "skipped_validation_count": int(skipped_validation_count),
        "warnings": list(warnings or []),
    }
    return _write_json_once(paths.import_summary_path, payload)


def _write_json_once(path: Path, payload: dict[str, Any]) -> Path:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path

