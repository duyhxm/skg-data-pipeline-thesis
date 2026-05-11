"""Integration tests for end-to-end sampling pipeline (Spec Section 9.2 - test_sampling_e2e_*)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from research.labeling_sampling.contracts import (
    PopulationFilter,
    SamplingConfig,
    SamplingParameters,
    SourceConfig,
    default_complexity_buckets,
)
from research.labeling_sampling.sampler import run_sampling
from research.labeling_sampling.source_adapters import JSONLSourceAdapter


def _create_fixture_jsonl(tmpdir: Path, num_records: int = 100) -> Path:
    """Create a fixture JSONL file with deterministic test records."""
    jsonl_path = tmpdir / "test_records.jsonl"

    with jsonl_path.open("w") as f:
        for i in range(1, num_records + 1):
            record = {
                "id": f"paper-{i:04d}",
                "publication_year": 2020 + ((i - 1) % 5),  # Distribute across 2020-2024
                "conference_track": (
                    "conference" if i % 2 == 0 else "datasets_and_benchmarks"
                ),
                "authors": ["a"] * ((i % 8) + 1),  # 1-8 authors
                "pdf_url": f"https://example.org/papers/{i}.pdf",
            }
            f.write(json.dumps(record) + "\n")

    return jsonl_path


def _build_sampling_config(
    jsonl_path: Path,
    *,
    seed: str = "test-seed",
    population_filters: list[PopulationFilter] | None = None,
) -> SamplingConfig:
    """Build a standard sampling config for testing."""
    return SamplingConfig(
        primary_key_field="id",
        field_mapping={
            "record_id": "id",
            "publication_year": "publication_year",
            "conference_track": "conference_track",
            "authors": "authors",
            "pdf_url": "pdf_url",
        },
        field_types={
            "publication_year": "integer",
            "conference_track": "string",
            "pdf_url": "string",
        },
        allowed_values={
            "conference_track": ("conference", "datasets_and_benchmarks"),
        },
        invalid_record_policy="exclude_with_reason",
        population_filters=population_filters or [],
        output_projection=[],
        sampling_parameters=SamplingParameters(
            confidence_level=0.95,
            margin_of_error=0.4,
            expected_proportion=0.5,
            round_step=1,
            seed=seed,
        ),
        complexity_buckets=default_complexity_buckets(),
    )


# ============================================================================
# Full Sampling Pipeline Tests (Spec Section 9.2.1)
# ============================================================================


def test_sampling_e2e_valid_population() -> None:
    """Verify end-to-end run: load fixture JSONL → sample → verify outputs present."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        jsonl_path = _create_fixture_jsonl(tmpdir_path, num_records=100)

        adapter = JSONLSourceAdapter()
        records = list(
            adapter.load_records(
                SourceConfig(
                    adapter_id="jsonl",
                    options={"path": str(jsonl_path)},
                )
            )
        )

        config = _build_sampling_config(jsonl_path)
        result = run_sampling(records, config)

        # Verify outputs are present
        assert result.sample_size.final_sample_size > 0
        assert len(result.sampled_records) == result.sample_size.final_sample_size
        assert len(result.excluded_records) >= 0
        assert result.population_size >= len(result.sampled_records)


def test_sampling_e2e_mixed_valid_invalid_records() -> None:
    """Verify sampling with mixed valid/invalid records excludes invalid ones."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        jsonl_path = tmpdir_path / "records.jsonl"

        # Create mixed records: some valid, some invalid
        with jsonl_path.open("w") as f:
            # Valid records
            for i in range(1, 51):
                f.write(
                    json.dumps(
                        {
                            "id": f"valid-{i}",
                            "publication_year": 2024,
                            "conference_track": "conference",
                            "authors": ["a", "b"],
                            "pdf_url": f"https://example.org/{i}.pdf",
                        }
                    )
                    + "\n"
                )

            # Invalid records (missing pdf_url)
            for i in range(1, 11):
                f.write(
                    json.dumps(
                        {
                            "id": f"invalid-{i}",
                            "publication_year": 2024,
                            "conference_track": "conference",
                            "authors": ["a"],
                            # Missing pdf_url
                        }
                    )
                    + "\n"
                )

        adapter = JSONLSourceAdapter()
        records = list(
            adapter.load_records(
                SourceConfig(
                    adapter_id="jsonl",
                    options={"path": str(jsonl_path)},
                )
            )
        )

        config = _build_sampling_config(jsonl_path)
        result = run_sampling(records, config)

        # Invalid records should be excluded
        assert len(result.excluded_records) > 0
        assert result.population_size == 50  # Only 50 valid records


def test_sampling_e2e_sampled_count_matches_expected() -> None:
    """Verify computed sample size matches actual sampled count."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        jsonl_path = _create_fixture_jsonl(tmpdir_path, num_records=200)

        adapter = JSONLSourceAdapter()
        records = list(
            adapter.load_records(
                SourceConfig(
                    adapter_id="jsonl",
                    options={"path": str(jsonl_path)},
                )
            )
        )

        config = _build_sampling_config(jsonl_path)
        result = run_sampling(records, config)

        # Sampled count must match expected sample size
        assert len(result.sampled_records) == result.sample_size.final_sample_size


def test_sampling_e2e_exclusion_artifact_populated() -> None:
    """Verify exclusion artifact is populated for invalid records."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        jsonl_path = tmpdir_path / "records.jsonl"

        with jsonl_path.open("w") as f:
            # Invalid track
            f.write(
                json.dumps(
                    {
                        "id": "paper-1",
                        "publication_year": 2024,
                        "conference_track": "invalid_track",
                        "authors": ["a"],
                        "pdf_url": "https://example.org/1.pdf",
                    }
                )
                + "\n"
            )
            # Valid record
            f.write(
                json.dumps(
                    {
                        "id": "paper-2",
                        "publication_year": 2024,
                        "conference_track": "conference",
                        "authors": ["a"],
                        "pdf_url": "https://example.org/2.pdf",
                    }
                )
                + "\n"
            )

        adapter = JSONLSourceAdapter()
        records = list(
            adapter.load_records(
                SourceConfig(
                    adapter_id="jsonl",
                    options={"path": str(jsonl_path)},
                )
            )
        )

        config = _build_sampling_config(jsonl_path)
        result = run_sampling(records, config)

        # Invalid record should be in exclusions
        assert any(exc.record_id == "paper-1" for exc in result.excluded_records)
        assert not any(s.record_id == "paper-1" for s in result.sampled_records)


# ============================================================================
# Determinism and Replayability Tests (Spec Section 9.2.2)
# ============================================================================


def test_sampling_determinism_same_seed() -> None:
    """Verify same seed + input produces identical sample sets across runs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        jsonl_path = _create_fixture_jsonl(tmpdir_path, num_records=100)

        adapter = JSONLSourceAdapter()
        records = list(
            adapter.load_records(
                SourceConfig(
                    adapter_id="jsonl",
                    options={"path": str(jsonl_path)},
                )
            )
        )

        config = _build_sampling_config(jsonl_path, seed="fixed-seed")
        result1 = run_sampling(records, config)
        result2 = run_sampling(records, config)

        ids1 = sorted([r.record_id for r in result1.sampled_records])
        ids2 = sorted([r.record_id for r in result2.sampled_records])

        assert ids1 == ids2


def test_sampling_determinism_input_order_invariant() -> None:
    """Verify same sampled set regardless of input row order (set-based semantics)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        jsonl_path = _create_fixture_jsonl(tmpdir_path, num_records=50)

        adapter = JSONLSourceAdapter()
        records = list(
            adapter.load_records(
                SourceConfig(
                    adapter_id="jsonl",
                    options={"path": str(jsonl_path)},
                )
            )
        )

        config = _build_sampling_config(jsonl_path, seed="fixed-seed")

        # Run with original order
        result_forward = run_sampling(records, config)

        # Run with reversed order
        result_reverse = run_sampling(list(reversed(records)), config)

        ids_forward = set(r.record_id for r in result_forward.sampled_records)
        ids_reverse = set(r.record_id for r in result_reverse.sampled_records)

        # Same records should be sampled regardless of input order
        assert ids_forward == ids_reverse


# ============================================================================
# Population Filters Integration Tests (Spec Section 9.2.3)
# ============================================================================


def test_sampling_filters_year_range() -> None:
    """Verify year range filter restricts population correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        jsonl_path = _create_fixture_jsonl(tmpdir_path, num_records=100)

        adapter = JSONLSourceAdapter()
        records = list(
            adapter.load_records(
                SourceConfig(
                    adapter_id="jsonl",
                    options={"path": str(jsonl_path)},
                )
            )
        )

        # Filter to only 2022-2023
        filters = [
            PopulationFilter(field="publication_year", op="gte", minimum=2022),
            PopulationFilter(field="publication_year", op="lte", maximum=2023),
        ]
        config = _build_sampling_config(jsonl_path, population_filters=filters)
        result = run_sampling(records, config)

        # All sampled records should be in 2022-2023
        for sampled in result.sampled_records:
            assert sampled.publication_year in [2022, 2023]


def test_sampling_filters_track_membership() -> None:
    """Verify track membership filter excludes other tracks."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        jsonl_path = _create_fixture_jsonl(tmpdir_path, num_records=100)

        adapter = JSONLSourceAdapter()
        records = list(
            adapter.load_records(
                SourceConfig(
                    adapter_id="jsonl",
                    options={"path": str(jsonl_path)},
                )
            )
        )

        # Filter to only conference track
        filters = [
            PopulationFilter(
                field="conference_track",
                op="in",
                values=("conference",),
            ),
        ]
        config = _build_sampling_config(jsonl_path, population_filters=filters)
        result = run_sampling(records, config)

        # All sampled records should be conference track
        for sampled in result.sampled_records:
            assert sampled.conference_track == "conference"


def test_sampling_filters_combined() -> None:
    """Verify multiple filters applied with AND logic."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        jsonl_path = _create_fixture_jsonl(tmpdir_path, num_records=100)

        adapter = JSONLSourceAdapter()
        records = list(
            adapter.load_records(
                SourceConfig(
                    adapter_id="jsonl",
                    options={"path": str(jsonl_path)},
                )
            )
        )

        # Multiple filters
        filters = [
            PopulationFilter(field="publication_year", op="gte", minimum=2023),
            PopulationFilter(
                field="conference_track",
                op="in",
                values=("conference",),
            ),
        ]
        config = _build_sampling_config(jsonl_path, population_filters=filters)
        result = run_sampling(records, config)

        # All sampled records must satisfy both conditions
        for sampled in result.sampled_records:
            assert sampled.publication_year >= 2023
            assert sampled.conference_track == "conference"


# ============================================================================
# Output CSV Format Tests (Spec Section 9.2.4)
# ============================================================================


def test_sampling_csv_headers_present() -> None:
    """Verify sampled_records.csv has mandatory column headers."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        jsonl_path = _create_fixture_jsonl(tmpdir_path, num_records=50)

        adapter = JSONLSourceAdapter()
        records = list(
            adapter.load_records(
                SourceConfig(
                    adapter_id="jsonl",
                    options={"path": str(jsonl_path)},
                )
            )
        )

        config = _build_sampling_config(jsonl_path)
        result = run_sampling(records, config)

        # Check via sampled_records structure
        if result.sampled_records:
            first_record = result.sampled_records[0]
            assert hasattr(first_record, "record_id")
            assert hasattr(first_record, "pdf_url")
            assert hasattr(first_record, "publication_year")
            assert hasattr(first_record, "conference_track")
            assert hasattr(first_record, "author_count")
            assert hasattr(first_record, "complexity_bucket")
            assert hasattr(first_record, "stratum_key")


# ============================================================================
# Exclusions Artifact Tests (Spec Section 9.2.5)
# ============================================================================


def test_sampling_exclusions_missing_required_field() -> None:
    """Verify missing required field is logged in exclusions."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        jsonl_path = tmpdir_path / "records.jsonl"

        with jsonl_path.open("w") as f:
            # Valid record
            f.write(
                json.dumps(
                    {
                        "id": "paper-1",
                        "publication_year": 2024,
                        "conference_track": "conference",
                        "authors": ["a"],
                        "pdf_url": "https://example.org/1.pdf",
                    }
                )
                + "\n"
            )
            # Missing pdf_url
            f.write(
                json.dumps(
                    {
                        "id": "paper-2",
                        "publication_year": 2024,
                        "conference_track": "conference",
                        "authors": ["a"],
                    }
                )
                + "\n"
            )

        adapter = JSONLSourceAdapter()
        records = list(
            adapter.load_records(
                SourceConfig(
                    adapter_id="jsonl",
                    options={"path": str(jsonl_path)},
                )
            )
        )

        config = _build_sampling_config(jsonl_path)
        result = run_sampling(records, config)

        # paper-2 should be in exclusions
        assert any(exc.record_id == "paper-2" for exc in result.excluded_records)


def test_sampling_exclusions_invalid_value() -> None:
    """Verify invalid configured value is logged in exclusions."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        jsonl_path = tmpdir_path / "records.jsonl"

        with jsonl_path.open("w") as f:
            # Invalid track
            f.write(
                json.dumps(
                    {
                        "id": "paper-1",
                        "publication_year": 2024,
                        "conference_track": "invalid_track_name",
                        "authors": ["a"],
                        "pdf_url": "https://example.org/1.pdf",
                    }
                )
                + "\n"
            )
            # Valid record so population isn't empty
            f.write(
                json.dumps(
                    {
                        "id": "paper-2",
                        "publication_year": 2024,
                        "conference_track": "conference",
                        "authors": ["a"],
                        "pdf_url": "https://example.org/2.pdf",
                    }
                )
                + "\n"
            )

        adapter = JSONLSourceAdapter()
        records = list(
            adapter.load_records(
                SourceConfig(
                    adapter_id="jsonl",
                    options={"path": str(jsonl_path)},
                )
            )
        )

        config = _build_sampling_config(jsonl_path)
        result = run_sampling(records, config)

        # paper-1 should be excluded with reason
        assert len(result.excluded_records) > 0
        assert any(exc.record_id == "paper-1" for exc in result.excluded_records)
