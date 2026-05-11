#!/usr/bin/env python3
"""Package Stage 5 raw markdown into annotation workspaces for subagents."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.locator import ReferenceLocator  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if payload:
                rows.append(json.loads(payload))
    return rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _affiliation_label_template(openreview_id: str) -> dict[str, Any]:
    return {
        "sample_id": openreview_id,
        "ground_truth": {
            "audit": {
                "confidence": "Medium",
                "audit_notes": None,
            },
            "affiliations": {},
            "authors": [],
        },
    }


def _citation_label_template(openreview_id: str, chunk_id: str, chunk_index: int) -> dict[str, Any]:
    return {
        "sample_id": f"{openreview_id}:{chunk_id}",
        "openreview_id": openreview_id,
        "chunk_id": chunk_id,
        "chunk_index": chunk_index,
        "ground_truth": {"extracted_references": []},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Package raw Stage 5 markdown for subagent annotation.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=PROJECT_ROOT / "data/experiments/stage5-groundtruth-raw",
    )
    parser.add_argument(
        "--aff-root",
        type=Path,
        default=PROJECT_ROOT / "data/experiments/affiliation-extraction/groundtruth-work",
    )
    parser.add_argument(
        "--cit-root",
        type=Path,
        default=PROJECT_ROOT / "data/experiments/citation-extraction/groundtruth-work",
    )
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest_path = args.raw_root / "index/papers.manifest.jsonl"
    manifest_rows = _read_jsonl(manifest_path)
    locator = ReferenceLocator()

    affiliation_manifest: list[dict[str, Any]] = []
    citation_manifest: list[dict[str, Any]] = []
    counters = {
        "papers_total": len(manifest_rows),
        "ready_papers": 0,
        "missing_raw_markdown": 0,
        "affiliation_items": 0,
        "citation_items": 0,
    }

    for row in manifest_rows:
        openreview_id = str(row.get("openreview_id") or "").strip()
        status = str(row.get("status") or "")
        if not openreview_id:
            continue

        p1_rel = (row.get("paths") or {}).get("p1")
        rest_rel = (row.get("paths") or {}).get("rest")
        p1_path = args.raw_root / str(p1_rel) if isinstance(p1_rel, str) else None
        rest_path = args.raw_root / str(rest_rel) if isinstance(rest_rel, str) else None
        has_p1 = p1_path is not None and p1_path.exists()
        has_rest = rest_path is not None and rest_path.exists()

        if has_p1 and has_rest:
            counters["ready_papers"] += 1
        else:
            counters["missing_raw_markdown"] += 1

        # Affiliation workspace uses p1.md
        aff_input_path = args.aff_root / "input" / f"{openreview_id}.md"
        aff_label_path = args.aff_root / "labels" / f"{openreview_id}.json"
        aff_item = {
            "openreview_id": openreview_id,
            "paper_status": status,
            "input_path": str(aff_input_path),
            "label_path": str(aff_label_path),
            "ready": has_p1,
            "annotation_status": "pending" if has_p1 else "blocked_missing_p1",
        }
        affiliation_manifest.append(aff_item)
        if has_p1 and p1_path is not None and not args.dry_run:
            aff_input_path.parent.mkdir(parents=True, exist_ok=True)
            aff_input_path.write_text(p1_path.read_text(encoding="utf-8"), encoding="utf-8")
            if not aff_label_path.exists():
                _write_json(aff_label_path, _affiliation_label_template(openreview_id))
            counters["affiliation_items"] += 1

        # Citation workspace uses rest.md + ReferenceLocator chunking
        chunks: list[str] = []
        if has_rest and rest_path is not None:
            rest_text = rest_path.read_text(encoding="utf-8")
            ref_block = locator.extract_reference_block(rest_text)
            if ref_block:
                chunks = locator.chunk_reference_block(ref_block, chunk_size=max(1, args.chunk_size))
        if has_rest and not chunks:
            # Preserve deterministic "no chunks" visibility for operators.
            citation_manifest.append(
                {
                    "openreview_id": openreview_id,
                    "chunk_id": None,
                    "chunk_index": None,
                    "input_path": None,
                    "label_path": None,
                    "ready": False,
                    "annotation_status": "blocked_no_reference_chunks",
                }
            )

        if has_rest and chunks and not args.dry_run:
            cit_input_dir = args.cit_root / "input" / openreview_id
            cit_label_dir = args.cit_root / "labels" / openreview_id
            if cit_input_dir.exists():
                shutil.rmtree(cit_input_dir)
            cit_input_dir.mkdir(parents=True, exist_ok=True)
            cit_label_dir.mkdir(parents=True, exist_ok=True)
            for idx, chunk_text in enumerate(chunks, start=1):
                chunk_id = f"chunk-{idx:04d}"
                chunk_input_path = cit_input_dir / f"{chunk_id}.md"
                chunk_label_path = cit_label_dir / f"{chunk_id}.json"
                chunk_input_path.write_text(chunk_text, encoding="utf-8")
                if not chunk_label_path.exists():
                    _write_json(chunk_label_path, _citation_label_template(openreview_id, chunk_id, idx))
                citation_manifest.append(
                    {
                        "openreview_id": openreview_id,
                        "chunk_id": chunk_id,
                        "chunk_index": idx,
                        "input_path": str(chunk_input_path),
                        "label_path": str(chunk_label_path),
                        "ready": True,
                        "annotation_status": "pending",
                    }
                )
                counters["citation_items"] += 1
        elif has_rest and chunks and args.dry_run:
            for idx, _chunk_text in enumerate(chunks, start=1):
                chunk_id = f"chunk-{idx:04d}"
                citation_manifest.append(
                    {
                        "openreview_id": openreview_id,
                        "chunk_id": chunk_id,
                        "chunk_index": idx,
                        "input_path": str(args.cit_root / "input" / openreview_id / f"{chunk_id}.md"),
                        "label_path": str(args.cit_root / "labels" / openreview_id / f"{chunk_id}.json"),
                        "ready": True,
                        "annotation_status": "pending",
                    }
                )
                counters["citation_items"] += 1
        elif not has_rest:
            citation_manifest.append(
                {
                    "openreview_id": openreview_id,
                    "chunk_id": None,
                    "chunk_index": None,
                    "input_path": None,
                    "label_path": None,
                    "ready": False,
                    "annotation_status": "blocked_missing_rest",
                }
            )

    aff_manifest_path = args.aff_root / "manifest.affiliation.jsonl"
    cit_manifest_path = args.cit_root / "manifest.citation.jsonl"
    reports_path = args.raw_root / "reports/packaging-report.json"

    if not args.dry_run:
        _write_jsonl(aff_manifest_path, affiliation_manifest)
        _write_jsonl(cit_manifest_path, citation_manifest)

    report = {
        "mode": "dry_run" if args.dry_run else "apply",
        "raw_manifest_path": str(manifest_path),
        "affiliation_manifest_path": str(aff_manifest_path),
        "citation_manifest_path": str(cit_manifest_path),
        "counters": counters,
    }
    _write_json(reports_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
