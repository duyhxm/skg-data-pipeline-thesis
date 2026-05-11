#!/usr/bin/env python3
"""Merge Stage 5 annotation labels into canonical benchmark datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _merge_affiliation(
    *,
    aff_root: Path,
    tag: str,
    dry_run: bool,
) -> tuple[dict[str, Any], list[str]]:
    manifest_path = aff_root / "manifest.affiliation.jsonl"
    rows = _read_jsonl(manifest_path)
    errors: list[str] = []
    samples_rows: list[dict[str, Any]] = []
    gt_rows: list[dict[str, Any]] = []

    for row in rows:
        openreview_id = str(row.get("openreview_id") or "").strip()
        ready = bool(row.get("ready"))
        input_path = Path(str(row.get("input_path") or ""))
        label_path = Path(str(row.get("label_path") or ""))
        if not openreview_id:
            errors.append("affiliation:missing_openreview_id_in_manifest")
            continue
        if not ready:
            continue
        if not input_path.exists():
            errors.append(f"affiliation:missing_input:{openreview_id}")
            continue
        if not label_path.exists():
            errors.append(f"affiliation:missing_label:{openreview_id}")
            continue
        label_payload = _read_json(label_path)
        gt_payload = label_payload.get("ground_truth")
        if not isinstance(gt_payload, dict):
            errors.append(f"affiliation:invalid_label_format:{openreview_id}")
            continue
        samples_rows.append(
            {
                "sample_id": openreview_id,
                "content": input_path.read_text(encoding="utf-8"),
                "metadata": {"openreview_id": openreview_id, "source": "groundtruth-work"},
            }
        )
        gt_rows.append({"sample_id": openreview_id, "ground_truth": gt_payload})

    samples_rows = sorted(samples_rows, key=lambda item: item["sample_id"])
    gt_rows = sorted(gt_rows, key=lambda item: item["sample_id"])

    output_input_path = PROJECT_ROOT / "data/experiments/affiliation-extraction/input" / f"samples.{tag}.jsonl"
    output_gt_path = (
        PROJECT_ROOT
        / "data/experiments/affiliation-extraction/output/ground-truths"
        / f"ground-truths.{tag}.jsonl"
    )
    if not dry_run and not errors:
        _write_jsonl(output_input_path, samples_rows)
        _write_jsonl(output_gt_path, gt_rows)

    summary = {
        "manifest_path": str(manifest_path),
        "samples_ready": len(samples_rows),
        "ground_truth_rows_ready": len(gt_rows),
        "output_input_path": str(output_input_path),
        "output_ground_truths_path": str(output_gt_path),
    }
    return summary, errors


def _merge_citation(
    *,
    cit_root: Path,
    tag: str,
    dry_run: bool,
) -> tuple[dict[str, Any], list[str]]:
    manifest_path = cit_root / "manifest.citation.jsonl"
    rows = _read_jsonl(manifest_path)
    errors: list[str] = []

    chunk_rows_by_paper: dict[str, list[dict[str, Any]]] = {}
    blocked_rows = 0
    for row in rows:
        openreview_id = str(row.get("openreview_id") or "").strip()
        ready = bool(row.get("ready"))
        chunk_id = row.get("chunk_id")
        if not openreview_id:
            errors.append("citation:missing_openreview_id_in_manifest")
            continue
        if not ready or chunk_id is None:
            blocked_rows += 1
            continue
        chunk_rows_by_paper.setdefault(openreview_id, []).append(row)

    samples_rows: list[dict[str, Any]] = []
    gt_rows: list[dict[str, Any]] = []
    for openreview_id, chunk_rows in sorted(chunk_rows_by_paper.items()):
        chunk_rows = sorted(chunk_rows, key=lambda item: int(item.get("chunk_index") or 0))
        extracted_references: list[dict[str, Any]] = []
        chunk_parts: list[str] = []
        labeled_chunk_count = 0
        for chunk in chunk_rows:
            input_path = Path(str(chunk.get("input_path")))
            label_path = Path(str(chunk.get("label_path")))
            chunk_id = str(chunk.get("chunk_id"))
            if not input_path.exists():
                errors.append(f"citation:missing_input:{openreview_id}:{chunk_id}")
                continue
            if not label_path.exists():
                errors.append(f"citation:missing_label:{openreview_id}:{chunk_id}")
                continue
            label_payload = _read_json(label_path)
            gt_payload = label_payload.get("ground_truth")
            if not isinstance(gt_payload, dict):
                errors.append(f"citation:invalid_label_format:{openreview_id}:{chunk_id}")
                continue
            chunk_refs = gt_payload.get("extracted_references")
            if not isinstance(chunk_refs, list):
                errors.append(f"citation:invalid_extracted_references:{openreview_id}:{chunk_id}")
                continue
            labeled_chunk_count += 1
            extracted_references.extend([item for item in chunk_refs if isinstance(item, dict)])
            chunk_parts.append(
                f"<!-- {chunk_id} -->\n" + input_path.read_text(encoding="utf-8").strip()
            )

        if labeled_chunk_count != len(chunk_rows):
            errors.append(
                f"citation:chunk_count_mismatch:{openreview_id}:expected={len(chunk_rows)}:actual={labeled_chunk_count}"
            )
            continue

        samples_rows.append(
            {
                "sample_id": openreview_id,
                "content": "\n\n".join(part for part in chunk_parts if part),
                "metadata": {
                    "openreview_id": openreview_id,
                    "source": "groundtruth-work",
                    "chunk_count": len(chunk_rows),
                },
            }
        )
        gt_rows.append(
            {
                "sample_id": openreview_id,
                "ground_truth": {"extracted_references": extracted_references},
            }
        )

    output_root = PROJECT_ROOT / "data/experiments/citation-extraction/dataset"
    output_input_path = output_root / "input" / f"samples.{tag}.jsonl"
    output_gt_path = output_root / "output/ground-truths" / f"ground-truths.{tag}.jsonl"
    if not dry_run and not errors:
        _write_jsonl(output_input_path, samples_rows)
        _write_jsonl(output_gt_path, gt_rows)

    summary = {
        "manifest_path": str(manifest_path),
        "samples_ready": len(samples_rows),
        "ground_truth_rows_ready": len(gt_rows),
        "blocked_manifest_rows": blocked_rows,
        "output_input_path": str(output_input_path),
        "output_ground_truths_path": str(output_gt_path),
    }
    return summary, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge Stage 5 ground-truth workspaces into canonical dataset files.")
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
    parser.add_argument("--tag", type=str, default="stage5-gt")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    aff_summary, aff_errors = _merge_affiliation(aff_root=args.aff_root, tag=args.tag, dry_run=args.dry_run)
    cit_summary, cit_errors = _merge_citation(cit_root=args.cit_root, tag=args.tag, dry_run=args.dry_run)

    errors = aff_errors + cit_errors
    summary = {
        "mode": "dry_run" if args.dry_run else "apply",
        "tag": args.tag,
        "has_errors": bool(errors),
        "errors": errors,
        "affiliation": aff_summary,
        "citation": cit_summary,
    }
    report_path = PROJECT_ROOT / "data/experiments/stage5-groundtruth-raw/reports/merge-report.json"
    _write_json(report_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
