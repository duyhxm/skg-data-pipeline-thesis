#!/usr/bin/env python3
"""Migrate ontology benchmark assets from legacy layout to canonical raw/dataset layout."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Paths:
    root: Path
    raw: Path
    dataset: Path
    source_base: Path
    source_csv: Path
    source_config: Path
    source_base_prompt: Path
    source_audit_prompt: Path
    source_gt_dir: Path


def _detect_paths(root: Path) -> Paths:
    raw = root / "raw"
    dataset = root / "dataset"
    source_base = raw if raw.exists() else root
    source_csv = source_base / "input_data.csv"
    source_config = source_base / "config.yaml"
    source_base_prompt = source_base / "base_prompt.txt"
    source_audit_prompt = source_base / "audit-prompt.txt"
    source_gt_dir = source_base / "output" / "ground_truths"
    return Paths(
        root=root,
        raw=raw,
        dataset=dataset,
        source_base=source_base,
        source_csv=source_csv,
        source_config=source_config,
        source_base_prompt=source_base_prompt,
        source_audit_prompt=source_audit_prompt,
        source_gt_dir=source_gt_dir,
    )


def _require_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def _load_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append({k: (v or "") for k, v in row.items()})
    return rows


def _load_ground_truths(gt_dir: Path) -> dict[str, dict[str, Any]]:
    gt_map: dict[str, dict[str, Any]] = {}
    for path in sorted(gt_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        sample_id = path.stem
        gt_map[sample_id] = payload
    return gt_map


def _build_canonical_rows(
    csv_rows: list[dict[str, str]],
    ground_truths: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    input_ids: list[str] = []
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    samples: list[dict[str, Any]] = []

    for row in csv_rows:
        sample_id = (row.get("openreview_id") or row.get("record_id") or row.get("paper_id") or "").strip()
        if not sample_id:
            continue
        input_ids.append(sample_id)
        if sample_id in seen_ids:
            duplicate_ids.append(sample_id)
            continue
        seen_ids.add(sample_id)
        samples.append(
            {
                "sample_id": sample_id,
                "content": row.get("abstract", ""),
                "metadata": {
                    "openreview_id": sample_id,
                    "title": row.get("title", ""),
                    "source": "ontology-extraction/raw/input_data.csv",
                },
            }
        )

    unique_input_ids = set(input_ids)
    gt_ids = set(ground_truths)
    missing_gt = sorted(unique_input_ids - gt_ids)
    extra_gt = sorted(gt_ids - unique_input_ids)

    gt_rows = [
        {"sample_id": sample_id, "ground_truth": ground_truths[sample_id]}
        for sample_id in sorted(unique_input_ids & gt_ids)
    ]
    samples = sorted(samples, key=lambda item: item["sample_id"])

    summary = {
        "input_rows_total": len(csv_rows),
        "input_ids_total": len(input_ids),
        "input_ids_unique": len(unique_input_ids),
        "ground_truth_files_total": len(ground_truths),
        "samples_rows_ready": len(samples),
        "ground_truth_rows_ready": len(gt_rows),
        "duplicate_ids": sorted(set(duplicate_ids)),
        "missing_ground_truth_ids": missing_gt,
        "extra_ground_truth_ids": extra_gt,
    }
    return samples, gt_rows, summary


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _copy_raw_tree(paths: Paths) -> None:
    if paths.source_base == paths.raw:
        return

    paths.raw.mkdir(parents=True, exist_ok=True)
    for file_name in ("input_data.csv", "config.yaml", "base_prompt.txt", "audit-prompt.txt"):
        src = paths.root / file_name
        if src.exists():
            shutil.copy2(src, paths.raw / file_name)

    root_output = paths.root / "output"
    raw_output = paths.raw / "output"
    if root_output.exists():
        shutil.copytree(root_output, raw_output, dirs_exist_ok=True)


def _write_dataset_readme(dataset_dir: Path) -> None:
    readme = dataset_dir / "README.md"
    readme.write_text(
        (
            "# Ontology Benchmark Canonical Dataset\n\n"
            "This directory contains canonical artifacts used directly for ontology benchmark runs.\n\n"
            "- `prompts/`: benchmark prompts (`extraction.prompt.md`, `audit.prompt.md`)\n"
            "- `input/samples.jsonl`: benchmark input rows\n"
            "- `output/ground-truths/*.jsonl`: canonical labels\n"
            "- `output/predictions/`: benchmark predictions\n"
            "- `output/performance/`: latency/token/system usage artifacts\n"
            "- `output/evaluation/`, `output/reports/`: evaluation outputs\n"
        ),
        encoding="utf-8",
    )


def migrate(root: Path, dry_run: bool) -> dict[str, Any]:
    paths = _detect_paths(root)
    _require_exists(paths.source_csv, "input CSV")
    _require_exists(paths.source_config, "config YAML")
    _require_exists(paths.source_base_prompt, "base prompt")
    _require_exists(paths.source_audit_prompt, "audit prompt")
    _require_exists(paths.source_gt_dir, "ground truth directory")

    csv_rows = _load_csv_rows(paths.source_csv)
    ground_truths = _load_ground_truths(paths.source_gt_dir)
    samples, gt_rows, summary = _build_canonical_rows(csv_rows, ground_truths)

    has_blockers = bool(
        summary["duplicate_ids"] or summary["missing_ground_truth_ids"] or summary["extra_ground_truth_ids"]
    )
    summary["has_blockers"] = has_blockers
    summary["mode"] = "dry-run" if dry_run else "apply"
    summary["source_base"] = str(paths.source_base)
    summary["root"] = str(paths.root)

    if dry_run:
        return summary

    if has_blockers:
        raise ValueError(
            "Migration blocked by dataset integrity issues: "
            f"duplicates={len(summary['duplicate_ids'])}, "
            f"missing_gt={len(summary['missing_ground_truth_ids'])}, "
            f"extra_gt={len(summary['extra_ground_truth_ids'])}"
        )

    _copy_raw_tree(paths)

    dataset_prompts = paths.dataset / "prompts"
    dataset_input = paths.dataset / "input" / "samples.jsonl"
    dataset_gt = paths.dataset / "output" / "ground-truths" / "ground-truths.v1.jsonl"
    (paths.dataset / "output" / "predictions").mkdir(parents=True, exist_ok=True)
    (paths.dataset / "output" / "performance").mkdir(parents=True, exist_ok=True)
    (paths.dataset / "output" / "evaluation").mkdir(parents=True, exist_ok=True)
    (paths.dataset / "output" / "reports").mkdir(parents=True, exist_ok=True)
    dataset_prompts.mkdir(parents=True, exist_ok=True)

    shutil.copy2(paths.raw / "base_prompt.txt", dataset_prompts / "extraction.prompt.md")
    shutil.copy2(paths.raw / "audit-prompt.txt", dataset_prompts / "audit.prompt.md")
    _write_jsonl(dataset_input, samples)
    _write_jsonl(dataset_gt, gt_rows)

    summary_path = paths.dataset / "migration-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_dataset_readme(paths.dataset)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate ontology benchmark dataset to canonical layout.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/experiments/ontology-extraction"),
        help="Ontology benchmark root directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print summary without writing files.",
    )
    args = parser.parse_args()

    summary = migrate(root=args.root, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
