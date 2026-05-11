from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from research.labeling_sampling.contracts import MANDATORY_SAMPLED_COLUMNS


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
        "labeling_sampling_run_sampling_acceptance",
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


@pytest.mark.parametrize("emit_visualizations", [False, True])
def test_cli_packet_acceptance_artifacts_and_projection_wiring(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    emit_visualizations: bool,
) -> None:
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
                "publication_year": 2023,
                "conference_track": "datasets_and_benchmarks",
                "authors": ["a", "b", "c", "d", "e", "f", "g", "h"],
                "pdf_url": "https://example.org/p3.pdf",
                "title": "Paper 3",
            },
            {
                "id": "p4",
                "publication_year": 2024,
                "conference_track": "conference",
                "authors": ["a", "b", "c", "d"],
                "pdf_url": "https://example.org/p4.pdf",
                "title": "Paper 4",
            },
        ],
    )

    profile_payload = {
        "profile_id": "acceptance_profile",
        "description": "Acceptance packet profile",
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
                },
                {
                    "column": "track_copy",
                    "source_field": "conference_track",
                },
            ],
            "sampling_parameters": {
                "confidence_level": 0.95,
                "margin_of_error": 0.4,
                "expected_proportion": 0.5,
                "round_step": 1,
                "seed": "7",
            },
            "eda_config": {
                "emit_visualizations": emit_visualizations,
            },
        },
    }
    (profile_dir / "acceptance_profile.yaml").write_text(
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
            "acceptance_profile",
            "--run-id",
            "run-acceptance",
            "--summary-json",
        ]
    )
    assert exit_code == 0

    summary_payload = json.loads(capsys.readouterr().out)
    artifact_paths = summary_payload["artifacts"]
    artifact_keys = set(artifact_paths)

    core_keys = {
        "sampled_records",
        "sample_manifest",
        "strata_allocation",
        "excluded_records",
    }
    mandatory_eda_keys = {
        "eda_population_summary",
        "eda_sample_summary",
        "eda_comparison_summary",
        "eda_comparison_strata_distribution",
        "eda_population_publication_year_distribution",
        "eda_sample_publication_year_distribution",
        "eda_population_track_distribution",
        "eda_sample_track_distribution",
    }
    visual_eda_keys = {
        "eda_population_author_count_histogram",
        "eda_sample_author_count_histogram",
        "eda_population_author_count_boxplot",
        "eda_sample_author_count_boxplot",
    }

    assert core_keys.issubset(artifact_keys)
    assert mandatory_eda_keys.issubset(artifact_keys)
    if emit_visualizations:
        assert visual_eda_keys.issubset(artifact_keys)
    else:
        assert visual_eda_keys.isdisjoint(artifact_keys)

    expected_present_keys = core_keys | mandatory_eda_keys
    if emit_visualizations:
        expected_present_keys |= visual_eda_keys
    for key in sorted(expected_present_keys):
        assert Path(artifact_paths[key]).exists()

    sampled_path = Path(artifact_paths["sampled_records"])
    with sampled_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert reader.fieldnames is not None
        assert reader.fieldnames == [
            *MANDATORY_SAMPLED_COLUMNS,
            "title",
            "track_copy",
        ]

    assert rows
    for row in rows:
        assert row["title"].startswith("Paper")
        assert row["track_copy"] == row["conference_track"]

    assert summary_payload["emit_visualizations"] is emit_visualizations
    assert summary_payload["computed_sample_size"] == summary_payload["sampled_count"]
