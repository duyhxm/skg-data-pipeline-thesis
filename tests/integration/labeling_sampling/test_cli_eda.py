from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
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
        "labeling_sampling_run_sampling_eda",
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


@pytest.mark.parametrize(
    ("emit_visualizations", "expect_visuals"),
    [
        (False, False),
        (True, True),
    ],
)
def test_run_sampling_cli_eda_policy(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    emit_visualizations: bool,
    expect_visuals: bool,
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
            },
            {
                "id": "p2",
                "publication_year": 2022,
                "conference_track": "conference",
                "authors": ["a", "b", "c", "d", "e"],
                "pdf_url": "https://example.org/p2.pdf",
            },
            {
                "id": "p3",
                "publication_year": 2024,
                "conference_track": "datasets_and_benchmarks",
                "authors": ["a", "b", "c", "d", "e", "f", "g", "h"],
                "pdf_url": "https://example.org/p3.pdf",
            },
        ],
    )

    profile_payload = {
        "profile_id": "eda_cli_test",
        "description": "EDA CLI integration test profile",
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
    (profile_dir / "eda_policy_test.yaml").write_text(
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
            "eda_policy_test",
            "--run-id",
            "run-eda-policy",
            "--summary-json",
        ]
    )
    assert exit_code == 0

    summary_payload = json.loads(capsys.readouterr().out)
    output_dir = Path(summary_payload["output_dir"])

    mandatory_summary_files = [
        "eda_population_summary.json",
        "eda_sample_summary.json",
        "eda_comparison_summary.json",
    ]
    for file_name in mandatory_summary_files:
        assert (
            output_dir / "eda" / "summaries" / file_name.replace("eda_", "")
        ).exists()

    mandatory_dist_files = [
        "eda_comparison_strata_distribution.csv",
        "eda_population_publication_year_distribution.csv",
        "eda_sample_publication_year_distribution.csv",
        "eda_population_track_distribution.csv",
        "eda_sample_track_distribution.csv",
    ]
    for file_name in mandatory_dist_files:
        assert (
            output_dir / "eda" / "distributions" / file_name.replace("eda_", "")
        ).exists()

    visual_files = [
        "eda_population_author_count_histogram.png",
        "eda_sample_author_count_histogram.png",
        "eda_population_author_count_boxplot.png",
        "eda_sample_author_count_boxplot.png",
    ]
    if expect_visuals:
        for file_name in visual_files:
            assert (
                output_dir / "eda" / "visualizations" / file_name.replace("eda_", "")
            ).exists()
    else:
        visual_dir = output_dir / "eda" / "visualizations"
        assert not visual_dir.exists() or not any(visual_dir.glob("*.png"))

    assert summary_payload["emit_visualizations"] is emit_visualizations
