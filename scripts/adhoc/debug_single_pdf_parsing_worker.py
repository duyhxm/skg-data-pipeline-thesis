#!/usr/bin/env python3
"""Debug helper to run PdfParsingWorker for a single paper_id.

This script bypasses orchestrator execution and invokes the stage4 pdf_parsing
worker directly with one paper projection loaded from MongoDB.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from typing import Any
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from skg_pipeline.config import load_runtime_config, resolve_gdrive_storage_config
from skg_pipeline.config.secrets_resolver import build_secrets_resolver
from skg_pipeline.infrastructure.persistence.mongo_client import MongoClientFactory
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.storage.adapters.gdrive import (
    GoogleDriveObjectStorageAdapter,
)
from skg_pipeline.infrastructure.storage.adapters.local import LocalObjectStorageAdapter
from skg_pipeline.infrastructure.storage.ports.object_storage import ObjectStoragePort
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.docling_adapter import (
    DoclingPdfParserAdapter,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.worker import (
    PdfParsingWorker,
)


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


def _projection_to_worker_payload(paper: dict[str, Any]) -> dict[str, Any]:
    core = paper.get("core") if isinstance(paper.get("core"), dict) else {}
    venue = core.get("venue") if isinstance(core.get("venue"), dict) else {}
    artifacts = paper.get("artifacts") if isinstance(paper.get("artifacts"), dict) else {}
    pdf = artifacts.get("pdf") if isinstance(artifacts.get("pdf"), dict) else {}
    metadata = pdf.get("metadata") if isinstance(pdf.get("metadata"), dict) else {}

    runtime_config = load_runtime_config()
    return {
        "paper_id": str(paper.get("paper_id") or ""),
        "primary_source": core.get("primary_source"),
        "venue_name": venue.get("name"),
        "venue_track": venue.get("track"),
        "publication_year": core.get("publication_year"),
        "split_mode": metadata.get("split_mode"),
        "database_name": runtime_config.mongodb.database,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run pdf_parsing worker directly for one paper.",
    )
    parser.add_argument("--job-id", required=True, help="Pipeline job_id.")
    parser.add_argument("--paper-id", required=True, help="Target paper_id.")
    args = parser.parse_args()

    runtime_config = load_runtime_config()
    secrets_resolver = build_secrets_resolver(runtime_config=runtime_config)
    database = MongoClientFactory(
        runtime_config=runtime_config,
        secrets_resolver=secrets_resolver,
    ).get_database()
    paper_repo = PaperRepository(database[runtime_config.mongodb.papers_collection])

    paper = paper_repo.collection.find_one(
        {"paper_id": args.paper_id, "audit.job_id": args.job_id},
        projection={
            "_id": 0,
            "paper_id": 1,
            "core.primary_source": 1,
            "core.venue.name": 1,
            "core.venue.track": 1,
            "core.publication_year": 1,
            "artifacts.pdf.metadata.split_mode": 1,
        },
    )
    if paper is None:
        print(
            f"Paper not found for paper_id={args.paper_id} and job_id={args.job_id}.",
        )
        return 2

    stage_cfg = runtime_config.stages.artifact.pdf_parsing.model_dump(exclude_none=True)
    parse_parts = [str(x) for x in stage_cfg.get("parse_parts", ["p1", "rest"])]
    do_ocr = bool(stage_cfg.get("do_ocr", False))
    do_table_structure = bool(stage_cfg.get("do_table_structure", True))
    storage_path_template = str(
        stage_cfg.get(
            "storage_path_template",
            "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}",
        )
    )

    projection = _projection_to_worker_payload(paper)
    print("Worker projection:")
    print(json.dumps(projection, indent=2, ensure_ascii=True))
    print("")
    print("Worker config:")
    print(
        json.dumps(
            {
                "parse_parts": parse_parts,
                "do_ocr": do_ocr,
                "do_table_structure": do_table_structure,
                "storage_path_template": storage_path_template,
            },
            indent=2,
            ensure_ascii=True,
        )
    )

    storage = _build_storage_adapter()
    parser_adapter = DoclingPdfParserAdapter(
        do_ocr=do_ocr,
        do_table_structure=do_table_structure,
    )
    worker = PdfParsingWorker(
        parser=parser_adapter,
        storage=storage,
        storage_path_template=storage_path_template,
        parse_parts=parse_parts,
    )

    print("")
    print("Running PdfParsingWorker.process_paper(...)")
    try:
        artifact_ref, raw_payload = worker.process_paper(projection=projection)
        print("SUCCESS")
        print("Artifact:")
        print(json.dumps(artifact_ref.model_dump(mode="json"), indent=2, ensure_ascii=True))
        print("Raw payload:")
        print(json.dumps(raw_payload, indent=2, ensure_ascii=True))
        return 0
    except Exception as exc:  # noqa: BLE001
        print("FAILED")
        print(f"{type(exc).__name__}: {exc}")
        print("")
        print("Traceback:")
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

