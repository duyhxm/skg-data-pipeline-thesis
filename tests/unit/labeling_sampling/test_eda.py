from __future__ import annotations

import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from research.labeling_sampling.contracts import (
    CanonicalRecord,
    SampledRecord,
    SampleSizeComputation,
    SamplingRunResult,
    StratumAllocation,
    build_sampling_profile,
)
from research.labeling_sampling.eda import EDARequest, generate_eda_artifacts


def _build_run_result() -> SamplingRunResult:
    population_records = [
        CanonicalRecord(
            record_id="p1",
            publication_year=2021,
            conference_track="conference",
            author_count=2,
            pdf_url="https://example.org/p1.pdf",
        ),
        CanonicalRecord(
            record_id="p2",
            publication_year=2021,
            conference_track="conference",
            author_count=5,
            pdf_url="https://example.org/p2.pdf",
        ),
        CanonicalRecord(
            record_id="p3",
            publication_year=2022,
            conference_track="datasets_and_benchmarks",
            author_count=8,
            pdf_url="https://example.org/p3.pdf",
        ),
        CanonicalRecord(
            record_id="p4",
            publication_year=2022,
            conference_track="conference",
            author_count=3,
            pdf_url="https://example.org/p4.pdf",
        ),
        CanonicalRecord(
            record_id="p5",
            publication_year=2024,
            conference_track="conference",
            author_count=10,
            pdf_url="https://example.org/p5.pdf",
        ),
    ]
    sampled_records = [
        SampledRecord(
            record_id="p1",
            pdf_url="https://example.org/p1.pdf",
            publication_year=2021,
            conference_track="conference",
            author_count=2,
            complexity_bucket="easy",
            stratum_key="2021|conference|easy",
        ),
        SampledRecord(
            record_id="p3",
            pdf_url="https://example.org/p3.pdf",
            publication_year=2022,
            conference_track="datasets_and_benchmarks",
            author_count=8,
            complexity_bucket="hard",
            stratum_key="2022|datasets_and_benchmarks|hard",
        ),
        SampledRecord(
            record_id="p5",
            pdf_url="https://example.org/p5.pdf",
            publication_year=2024,
            conference_track="conference",
            author_count=10,
            complexity_bucket="hard",
            stratum_key="2024|conference|hard",
        ),
    ]
    return SamplingRunResult(
        population_size=5,
        population_records=population_records,
        sampled_records=sampled_records,
        excluded_records=[],
        strata_allocations=[
            StratumAllocation(
                stratum_key="2021|conference|easy",
                population_count=1,
                target_fractional=0.6,
                allocated_count=1,
                sampled_count=1,
            ),
            StratumAllocation(
                stratum_key="2021|conference|medium",
                population_count=1,
                target_fractional=0.6,
                allocated_count=0,
                sampled_count=0,
            ),
            StratumAllocation(
                stratum_key="2022|conference|easy",
                population_count=1,
                target_fractional=0.6,
                allocated_count=0,
                sampled_count=0,
            ),
            StratumAllocation(
                stratum_key="2022|datasets_and_benchmarks|hard",
                population_count=1,
                target_fractional=0.6,
                allocated_count=1,
                sampled_count=1,
            ),
            StratumAllocation(
                stratum_key="2024|conference|hard",
                population_count=1,
                target_fractional=0.6,
                allocated_count=1,
                sampled_count=1,
            ),
        ],
        sample_size=SampleSizeComputation(
            initial_cochran_size=3.2,
            finite_population_size=2.7,
            rounded_size=3,
            final_sample_size=3,
        ),
        seed="7",
        source_fingerprint="sample-fingerprint",
    )


def _build_profile_payload() -> dict[str, object]:
    return {
        "profile_id": "test-profile",
        "description": "EDA parse profile",
        "run": {
            "output_root": "data/07_experiments/labeling_sampling",
            "random_seed": "123",
        },
        "source": {
            "adapter_id": "jsonl",
            "options": {"path": "data/01_processed/neurips_arxiv_final.jsonl"},
        },
        "sampling": {
            "primary_key_field": "paper_id",
            "field_mapping": {
                "record_id": "paper_id",
                "publication_year": "publication_year",
                "conference_track": "conference_track",
                "authors": "authors",
                "pdf_url": "pdf_url",
            },
            "sampling_parameters": {
                "confidence_level": 0.95,
                "margin_of_error": 0.4,
                "expected_proportion": 0.5,
                "round_step": 1,
                "seed": "9",
            },
            "eda_config": {"emit_visualizations": True},
        },
    }


def test_generate_eda_outputs_without_visualizations(tmp_path: Path) -> None:
    artifact_paths = generate_eda_artifacts(
        EDARequest(
            output_dir=tmp_path,
            result=_build_run_result(),
            emit_visualizations=False,
        )
    )

    mandatory_keys = {
        "eda_population_summary",
        "eda_sample_summary",
        "eda_comparison_summary",
        "eda_comparison_strata_distribution",
        "eda_population_publication_year_distribution",
        "eda_sample_publication_year_distribution",
        "eda_population_track_distribution",
        "eda_sample_track_distribution",
    }
    assert mandatory_keys.issubset(set(artifact_paths))

    for key in mandatory_keys:
        assert artifact_paths[key].exists()

    assert not (
        tmp_path
        / "eda"
        / "visualizations"
        / "eda_population_author_count_histogram.png"
    ).exists()
    assert not (
        tmp_path / "eda" / "visualizations" / "eda_sample_author_count_histogram.png"
    ).exists()
    assert not (
        tmp_path / "eda" / "visualizations" / "eda_population_author_count_boxplot.png"
    ).exists()
    assert not (
        tmp_path / "eda" / "visualizations" / "eda_sample_author_count_boxplot.png"
    ).exists()

    comparison_summary = json.loads(
        (tmp_path / "eda" / "summaries" / "comparison_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert comparison_summary["population_size"] == 5
    assert comparison_summary["sample_size"] == 3
    assert comparison_summary["strata_count"] == 5

    with (
        tmp_path
        / "eda"
        / "distributions"
        / "population_publication_year_distribution.csv"
    ).open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))
    observed = {(int(row["publication_year"]), int(row["count"])) for row in rows}
    assert observed == {(2021, 2), (2022, 2), (2024, 1)}


def test_generate_eda_outputs_with_visualizations(tmp_path: Path) -> None:
    artifact_paths = generate_eda_artifacts(
        EDARequest(
            output_dir=tmp_path,
            result=_build_run_result(),
            emit_visualizations=True,
        )
    )

    visual_keys = {
        "eda_population_author_count_histogram",
        "eda_sample_author_count_histogram",
        "eda_population_author_count_boxplot",
        "eda_sample_author_count_boxplot",
    }
    assert visual_keys.issubset(set(artifact_paths))
    for key in visual_keys:
        assert artifact_paths[key].exists()


def test_build_sampling_profile_parses_eda_config() -> None:
    profile = build_sampling_profile(_build_profile_payload())
    assert profile.sampling.eda_config.emit_visualizations is True


def test_build_sampling_profile_rejects_non_boolean_eda_flag() -> None:
    payload = deepcopy(_build_profile_payload())
    sampling_payload = payload["sampling"]
    assert isinstance(sampling_payload, dict)
    sampling_payload["eda_config"] = {"emit_visualizations": "yes"}

    with pytest.raises(ValueError, match="sampling.eda_config.emit_visualizations"):
        build_sampling_profile(payload)


def test_baseline_yaml_config_loads_successfully() -> None:
    """Verify baseline.yaml config loads without errors and has all required fields."""
    baseline_path = Path("config/research/labeling_sampling/baseline.yaml")

    # Verify file exists
    assert baseline_path.exists(), f"baseline.yaml not found at {baseline_path}"

    # Load YAML
    with open(baseline_path) as f:
        config = yaml.safe_load(f)

    assert config is not None, "baseline.yaml is empty or invalid"

    # Verify top-level keys
    assert "profile_id" in config
    assert "source" in config
    assert "sampling" in config

    # Attempt to build profile
    profile = build_sampling_profile(config)

    # Verify profile loaded successfully
    assert profile.profile_id == "baseline"
    assert profile.source.adapter_id == "jsonl"
    assert profile.sampling.primary_key_field == "paper_id"

    # Verify required field mappings exist
    field_mapping = profile.sampling.field_mapping
    required_fields = ["publication_year", "conference_track", "authors", "pdf_url"]
    for field in required_fields:
        assert field in field_mapping, f"Missing required field mapping: {field}"

    # Verify population filters are parsed
    assert len(profile.sampling.population_filters) > 0, "No population filters defined"

    # Verify output projection is parsed
    assert len(profile.sampling.output_projection) > 0, "No output projection defined"

    # Verify complexity buckets are parsed
    assert len(profile.sampling.complexity_buckets) > 0, "No complexity buckets defined"

    # Verify EDA config is parsed
    assert profile.sampling.eda_config is not None, "EDA config not parsed"


def test_baseline_yaml_field_mapping_includes_all_required_canonical_fields() -> None:
    """Verify baseline.yaml maps all required canonical fields (authors, pdf_url, etc.)."""
    baseline_path = Path("config/research/labeling_sampling/baseline.yaml")

    with open(baseline_path) as f:
        config = yaml.safe_load(f)

    profile = build_sampling_profile(config)
    field_mapping = profile.sampling.field_mapping

    # The parser requires these specific canonical fields
    canonical_fields = {"publication_year", "conference_track", "authors", "pdf_url"}

    for canonical in canonical_fields:
        assert (
            canonical in field_mapping
        ), f"Missing canonical field '{canonical}' in field_mapping"
        source_field = field_mapping[canonical]
        assert source_field, f"Canonical field '{canonical}' maps to empty source field"
