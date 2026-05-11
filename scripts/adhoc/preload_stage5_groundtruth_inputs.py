#!/usr/bin/env python3
"""Acquire Stage 5 raw markdown inputs (p1/rest) from DB and storage."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from skg_pipeline.config import load_runtime_config, resolve_gdrive_storage_config  # noqa: E402
from skg_pipeline.config.secrets_resolver import build_secrets_resolver  # noqa: E402
from skg_pipeline.infrastructure.persistence.mongo_client import MongoClientFactory  # noqa: E402
from skg_pipeline.infrastructure.storage.adapters.gdrive import (  # noqa: E402
    GoogleDriveObjectStorageAdapter,
)
from skg_pipeline.infrastructure.storage.adapters.local import (  # noqa: E402
    LocalObjectStorageAdapter,
)
from skg_pipeline.infrastructure.storage.ports.object_storage import ObjectStoragePort  # noqa: E402


@dataclass(frozen=True)
class PaperRecord:
    openreview_id: str
    paper_id: str
    p1_uri: str | None
    rest_uri: str | None
    storage_location: str | None
    source_path: str | None
    title: str | None


def _read_ids_from_csv(
    *,
    csv_path: Path,
    limit: int | None,
    offset: int,
) -> list[str]:
    ids: list[str] = []
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            openreview_id = str(row.get("openreview_id") or "").strip()
            if openreview_id:
                ids.append(openreview_id)
    if offset > 0:
        ids = ids[offset:]
    if limit is not None:
        ids = ids[:limit]
    return ids


def _read_ids_from_file(path: Path) -> list[str]:
    ids: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if value and not value.startswith("#"):
            ids.append(value)
    return ids


def _build_storage_adapter() -> ObjectStoragePort:
    runtime_config = load_runtime_config()
    if runtime_config.storage.backend == "gdrive":
        gdrive_cfg = resolve_gdrive_storage_config(
            runtime_config.storage,
            runtime_config=runtime_config,
        )
        return GoogleDriveObjectStorageAdapter(
            oauth_client_secret_path=gdrive_cfg.oauth_client_secret_path,
            folder_id=gdrive_cfg.folder_id,
            token_path=gdrive_cfg.token_path,
            allow_interactive_auth=gdrive_cfg.allow_interactive_auth,
        )
    return LocalObjectStorageAdapter(base_dir=runtime_config.storage.local.root_dir)


def _build_database() -> Any:
    runtime_config = load_runtime_config()
    secrets_resolver = build_secrets_resolver(runtime_config=runtime_config)
    return MongoClientFactory(
        runtime_config=runtime_config,
        secrets_resolver=secrets_resolver,
    ).get_database()


def _load_paper_record(collection: Any, openreview_id: str) -> PaperRecord | None:
    doc = collection.find_one(
        {"source.openreview.openreview_id": openreview_id},
        projection={
            "_id": 0,
            "paper_id": 1,
            "source.openreview.openreview_id": 1,
            "core.title": 1,
            "artifacts.markdown.storage_location": 1,
            "artifacts.markdown.metadata.parsed_parts": 1,
            "artifacts.markdown.metadata.source_path": 1,
        },
    )
    if doc is None:
        return None
    markdown = ((doc.get("artifacts") or {}).get("markdown") or {}) if isinstance(doc, dict) else {}
    metadata = markdown.get("metadata") if isinstance(markdown, dict) else {}
    parsed_parts = metadata.get("parsed_parts") if isinstance(metadata, dict) else {}
    p1_uri = parsed_parts.get("p1") if isinstance(parsed_parts, dict) else None
    rest_uri = parsed_parts.get("rest") if isinstance(parsed_parts, dict) else None
    storage_location = markdown.get("storage_location") if isinstance(markdown, dict) else None
    if p1_uri is None:
        p1_uri = storage_location
    if rest_uri is None and isinstance(parsed_parts, dict):
        rest_uri = parsed_parts.get("full")
    core = doc.get("core") or {}
    return PaperRecord(
        openreview_id=openreview_id,
        paper_id=str(doc.get("paper_id") or ""),
        p1_uri=str(p1_uri) if isinstance(p1_uri, str) else None,
        rest_uri=str(rest_uri) if isinstance(rest_uri, str) else None,
        storage_location=str(storage_location) if isinstance(storage_location, str) else None,
        source_path=str(metadata.get("source_path")) if isinstance(metadata, dict) and metadata.get("source_path") else None,
        title=str(core.get("title")) if isinstance(core, dict) and core.get("title") else None,
    )


def _download_text(storage: ObjectStoragePort, uri_or_key: str) -> str:
    payload: bytes
    if uri_or_key.startswith("gdrive://"):
        downloader = getattr(storage, "download_by_uri", None)
        if not callable(downloader):
            raise ValueError("Configured storage adapter does not support gdrive URI download.")
        payload = downloader(uri=uri_or_key)
    else:
        payload = storage.download(key=uri_or_key)
    return payload.decode("utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Acquire raw markdown inputs for Stage 5 GT creation.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data/experiments/ontology-extraction/raw/input_data.csv",
        help="CSV containing openreview_id column.",
    )
    parser.add_argument(
        "--ids-file",
        type=Path,
        default=None,
        help="Optional newline-separated openreview_id file (overrides --csv).",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "data/experiments/stage5-groundtruth-raw",
    )
    parser.add_argument(
        "--reconcile-only",
        action="store_true",
        help="Do not download; only inspect existing raw files and update manifests/reports.",
    )
    parser.add_argument(
        "--overwrite-existing",
        action="store_true",
        help="Overwrite existing p1/rest files when downloading.",
    )
    args = parser.parse_args()

    if args.ids_file is not None:
        selected_ids = _read_ids_from_file(args.ids_file)
    else:
        selected_ids = _read_ids_from_csv(
            csv_path=args.csv,
            limit=args.limit,
            offset=max(0, int(args.offset)),
        )
    selected_ids = list(dict.fromkeys(selected_ids))

    output_root: Path = args.output_root
    papers_root = output_root / "papers"
    index_root = output_root / "index"
    reports_root = output_root / "reports"
    index_root.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)
    papers_root.mkdir(parents=True, exist_ok=True)

    runtime_config = load_runtime_config()
    database = _build_database()
    collection = database[runtime_config.mongodb.papers_collection]
    storage = _build_storage_adapter()

    manifest_rows: list[dict[str, Any]] = []
    counters = {
        "selected_ids": len(selected_ids),
        "found_in_db": 0,
        "missing_in_db": 0,
        "ready_for_packaging": 0,
        "missing_p1": 0,
        "missing_rest": 0,
        "download_errors": 0,
    }

    for openreview_id in selected_ids:
        record = _load_paper_record(collection, openreview_id)
        if record is None:
            counters["missing_in_db"] += 1
            manifest_rows.append(
                {
                    "openreview_id": openreview_id,
                    "status": "missing_in_db",
                    "paper_id": None,
                    "paths": {},
                    "errors": ["missing_in_db"],
                }
            )
            continue

        counters["found_in_db"] += 1
        paper_dir = papers_root / openreview_id
        paper_dir.mkdir(parents=True, exist_ok=True)
        p1_path = paper_dir / "p1.md"
        rest_path = paper_dir / "rest.md"
        meta_path = paper_dir / "meta.json"

        errors: list[str] = []
        downloaded = {"p1": False, "rest": False}
        existing_before = {"p1": p1_path.exists(), "rest": rest_path.exists()}

        if record.p1_uri is None:
            errors.append("missing_p1_uri")
        if record.rest_uri is None:
            errors.append("missing_rest_uri")

        if not args.reconcile_only:
            if record.p1_uri is not None and (args.overwrite_existing or not p1_path.exists()):
                try:
                    p1_path.write_text(_download_text(storage, record.p1_uri), encoding="utf-8")
                    downloaded["p1"] = True
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"p1_download_failed:{type(exc).__name__}")
                    counters["download_errors"] += 1
            if record.rest_uri is not None and (args.overwrite_existing or not rest_path.exists()):
                try:
                    rest_path.write_text(_download_text(storage, record.rest_uri), encoding="utf-8")
                    downloaded["rest"] = True
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"rest_download_failed:{type(exc).__name__}")
                    counters["download_errors"] += 1

        p1_exists = p1_path.exists()
        rest_exists = rest_path.exists()
        if not p1_exists:
            counters["missing_p1"] += 1
        if not rest_exists:
            counters["missing_rest"] += 1

        if p1_exists and rest_exists:
            status = "ready_for_packaging"
            counters["ready_for_packaging"] += 1
        elif p1_exists:
            status = "partial_missing_rest"
        elif rest_exists:
            status = "partial_missing_p1"
        else:
            status = "missing_raw_markdown"

        _write_json(
            meta_path,
            {
                "openreview_id": openreview_id,
                "paper_id": record.paper_id,
                "title": record.title,
                "source_path": record.source_path,
                "uris": {
                    "p1": record.p1_uri,
                    "rest": record.rest_uri,
                    "storage_location": record.storage_location,
                },
                "files": {
                    "p1": str(p1_path.relative_to(output_root)),
                    "rest": str(rest_path.relative_to(output_root)),
                },
            },
        )

        manifest_rows.append(
            {
                "openreview_id": openreview_id,
                "paper_id": record.paper_id,
                "status": status,
                "paths": {
                    "p1": str(p1_path.relative_to(output_root)) if p1_exists else None,
                    "rest": str(rest_path.relative_to(output_root)) if rest_exists else None,
                    "meta": str(meta_path.relative_to(output_root)),
                },
                "existing_before": existing_before,
                "downloaded": downloaded,
                "errors": errors,
            }
        )

    manifest_path = index_root / "papers.manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "mode": "reconcile_only" if args.reconcile_only else "acquire",
        "selected_ids": len(selected_ids),
        "counters": counters,
        "manifest_path": str(manifest_path),
        "output_root": str(output_root),
    }
    summary_path = reports_root / "acquisition-report.json"
    _write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
