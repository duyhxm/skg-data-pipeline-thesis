from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import yaml


def _load_run_sampling_module() -> ModuleType:
    project_root = Path(__file__).resolve().parents[3]
    script_path = (
        project_root
        / "scripts"
        / "quality"
        / "experiments"
        / "labeling_sampling"
        / "run_sampling.py"
    )
    spec = importlib.util.spec_from_file_location(
        "labeling_sampling_run_sampling",
        script_path,
    )
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for item in records:
            handle.write(json.dumps(item, ensure_ascii=True, sort_keys=True))
            handle.write("\n")


def test_run_sampling_cli_emits_packet_one_artifacts(tmp_path: Path, capsys) -> None:
    module = _load_run_sampling_module()
    config_root = tmp_path / "config"

    profile_dir = config_root / "runtime" / "experiments" / "labeling_sampling"
    schema_dir = (
        config_root / "schemas" / "runtime" / "experiments" / "labeling_sampling"
    )
    profile_dir.mkdir(parents=True, exist_ok=True)
    schema_dir.mkdir(parents=True, exist_ok=True)

    source_path = tmp_path / "records.jsonl"
    _write_jsonl(
        source_path,
        records=[
            {
                "id": "p1",
                "publication_year": 2021,
                "conference_track": "conference",
                "authors": ["a", "b"],
                "pdf_url": "https://example.org/p1.pdf",
                "title": "Paper 1",
            },
            {
                "id": "p2",
                "publication_year": 2022,
                "conference_track": "conference",
                "authors": ["a", "b", "c", "d", "e"],
                "pdf_url": "https://example.org/p2.pdf",
                "title": "Paper 2",
            },
            {
                "id": "p3",
                "publication_year": 2024,
                "conference_track": "datasets_and_benchmarks",
                "authors": ["a", "b", "c", "d", "e", "f", "g", "h"],
                "pdf_url": "https://example.org/p3.pdf",
                "title": "Paper 3",
            },
            {
                "id": "p4",
                "publication_year": 2020,
                "conference_track": "conference",
                "authors": ["a"],
                "pdf_url": "https://example.org/p4.pdf",
                "title": "Paper 4",
            },
            {
                "id": "p5",
                "publication_year": "invalid-year",
                "conference_track": "conference",
                "authors": ["a", "b"],
                "pdf_url": "https://example.org/p5.pdf",
                "title": "Paper 5",
            },
            {
                "id": "p6",
                "publication_year": 2023,
                "conference_track": "workshop",
                "authors": ["a", "b"],
                "pdf_url": "https://example.org/p6.pdf",
                "title": "Paper 6",
            },
        ],
    )

    profile_payload = {
        "profile_id": "packet_test",
        "description": "Integration test profile",
        "run": {
            "output_root": str(tmp_path / "out"),
            "random_seed": "7",
        },
        "source": {
            "adapter_id": "jsonl",
            "options": {
                "path": str(source_path),
            },
        },
        "sampling": {
            "primary_key_field": "id",
            "field_mapping": {
                "record_id": "id",
                "publication_year": "publication_year",
                "conference_track": "conference_track",
                "authors": "authors",
                "pdf_url": "pdf_url",
            },
            "field_types": {
                "publication_year": "integer",
                "conference_track": "string",
                "pdf_url": "string",
            },
            "allowed_values": {
                "conference_track": [
                    "conference",
                    "datasets_and_benchmarks",
                ]
            },
            "invalid_record_policy": "exclude_with_reason",
            "population_filters": [
                {
                    "field": "publication_year",
                    "op": "between",
                    "min": 2021,
                    "max": 2024,
                }
            ],
            "output_projection": [
                {
                    "column": "title",
                    "source_field": "title",
                }
            ],
            "sampling_parameters": {
                "confidence_level": 0.95,
                "margin_of_error": 0.4,
                "expected_proportion": 0.5,
                "round_step": 1,
                "seed": "7",
            },
            "complexity_buckets": [
                {
                    "label": "easy",
                    "min_authors": 1,
                    "max_authors": 3,
                },
                {
                    "label": "medium",
                    "min_authors": 4,
                    "max_authors": 7,
                },
                {
                    "label": "hard",
                    "min_authors": 8,
                    "max_authors": None,
                },
            ],
        },
    }
    (profile_dir / "packet_test.yaml").write_text(
        yaml.safe_dump(profile_payload, sort_keys=False),
        encoding="utf-8",
    )

    project_root = Path(__file__).resolve().parents[3]
    schema_source = (
        project_root
        / "config"
        / "schemas"
        / "runtime"
        / "experiments"
        / "labeling_sampling"
        / "profile.schema.json"
    )
    (schema_dir / "profile.schema.json").write_text(
        schema_source.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    exit_code = module.main(
        [
            "--config-root",
            str(config_root),
            "--profile",
            "packet_test",
            "--run-id",
            "run-001",
            "--summary-json",
        ]
    )
    assert exit_code == 0

    summary_payload = json.loads(capsys.readouterr().out)
    output_dir = Path(summary_payload["output_dir"])

    sampled_path = output_dir / "artifacts" / "sampled_records.csv"
    manifest_path = output_dir / "artifacts" / "sample_manifest.json"
    strata_path = output_dir / "artifacts" / "strata_allocation.csv"
    excluded_path = output_dir / "artifacts" / "excluded_records.csv"

    assert sampled_path.exists()
    assert manifest_path.exists()
    assert strata_path.exists()
    assert excluded_path.exists()

    with sampled_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert reader.fieldnames is not None
        assert reader.fieldnames == [
            "record_id",
            "pdf_url",
            "publication_year",
            "conference_track",
            "author_count",
            "complexity_bucket",
            "stratum_key",
            "title",
        ]
    assert len(rows) == 3

    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_payload["computed_sample_size"] == 3
    assert manifest_payload["excluded_count"] == 3
    assert manifest_payload["sampled_count"] == 3

    with excluded_path.open("r", encoding="utf-8", newline="") as handle:
        excluded_rows = list(csv.DictReader(handle))

    assert len(excluded_rows) == 3
    reason_codes = {row["reason_code"] for row in excluded_rows}
    assert "not_in_population_filter" in reason_codes
    assert "invalid_field_type" in reason_codes
    assert "invalid_allowed_value" in reason_codes
