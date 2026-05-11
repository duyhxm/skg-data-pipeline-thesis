from __future__ import annotations

import pytest

from research.labeling_sampling.contracts import (
    SamplingConfig,
    SamplingParameters,
    SourceConfig,
    default_complexity_buckets,
)
from research.labeling_sampling.sampler import (
    allocate_strata_proportionally,
    complexity_bucket_for_author_count,
    compute_cochran_sample_size,
    run_sampling,
)
from research.labeling_sampling.source_adapters import build_source_adapter


def _build_sampling_config(*, seed: str = "7") -> SamplingConfig:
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
        population_filters=[],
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


def test_compute_cochran_sample_size_rounds_up_to_next_hundred() -> None:
    result = compute_cochran_sample_size(
        13375,
        confidence_level=0.95,
        margin_of_error=0.05,
        expected_proportion=0.5,
        round_step=100,
    )

    assert result.final_sample_size == 400
    assert result.rounded_size == 400
    assert result.finite_population_size < result.initial_cochran_size


@pytest.mark.parametrize(
    ("author_count", "expected_bucket"),
    [
        (3, "easy"),
        (4, "medium"),
        (7, "medium"),
        (8, "hard"),
    ],
)
def test_complexity_bucket_boundaries(author_count: int, expected_bucket: str) -> None:
    bucket = complexity_bucket_for_author_count(
        author_count, default_complexity_buckets()
    )
    assert bucket == expected_bucket


def test_allocation_remainder_tie_break_uses_lexical_order() -> None:
    allocations = allocate_strata_proportionally(
        {
            "2024|conference|easy": 2,
            "2024|conference|hard": 1,
            "2024|conference|medium": 1,
        },
        sample_size=3,
    )

    assert allocations == {
        "2024|conference|easy": 1,
        "2024|conference|hard": 1,
        "2024|conference|medium": 1,
    }


def test_allocation_never_exceeds_strata_capacity() -> None:
    allocations = allocate_strata_proportionally(
        {
            "a": 1,
            "b": 2,
        },
        sample_size=10,
    )

    assert allocations == {"a": 1, "b": 2}


def test_sampling_is_stable_across_input_order() -> None:
    records = [
        {
            "id": f"paper-{index}",
            "publication_year": 2024,
            "conference_track": "conference",
            "authors": ["a", "b", "c"],
            "pdf_url": f"https://example.org/{index}.pdf",
        }
        for index in range(1, 9)
    ]

    config = _build_sampling_config(seed="fixed-seed")
    forward_result = run_sampling(records, config)
    reverse_result = run_sampling(list(reversed(records)), config)

    assert [item.record_id for item in forward_result.sampled_records] == [
        item.record_id for item in reverse_result.sampled_records
    ]
    assert forward_result.sample_size.final_sample_size == len(
        forward_result.sampled_records
    )


def test_duplicate_primary_keys_fail_fast() -> None:
    records = [
        {
            "id": "duplicate-id",
            "publication_year": 2024,
            "conference_track": "conference",
            "authors": ["a", "b"],
            "pdf_url": "https://example.org/1.pdf",
        },
        {
            "id": "duplicate-id",
            "publication_year": 2024,
            "conference_track": "conference",
            "authors": ["a", "b", "c"],
            "pdf_url": "https://example.org/2.pdf",
        },
    ]

    with pytest.raises(ValueError, match="Duplicate primary key"):
        run_sampling(records, _build_sampling_config())


def test_mongodb_adapter_scaffold_raises_not_implemented() -> None:
    adapter = build_source_adapter("mongodb")
    source_config = SourceConfig(
        adapter_id="mongodb",
        options={"database": "db", "collection": "papers"},
    )

    with pytest.raises(NotImplementedError, match="T-049.1"):
        list(adapter.load_records(source_config))


# ============================================================================
# Additional Cochran Calculation Tests (Spec Section 9.1.1)
# ============================================================================


def test_compute_cochran_sample_size_small_population() -> None:
    """Verify finite-population correction is applied for small N."""
    result = compute_cochran_sample_size(
        population_size=100,
        confidence_level=0.95,
        margin_of_error=0.05,
        expected_proportion=0.5,
        round_step=1,
    )

    # Finite-population correction should reduce size compared to initial
    assert result.finite_population_size < result.initial_cochran_size
    assert result.final_sample_size <= 100


def test_compute_cochran_sample_size_zero_population_raises_error() -> None:
    """Verify N=0 raises ValueError."""
    with pytest.raises(ValueError, match="Population size must be > 0"):
        compute_cochran_sample_size(
            population_size=0,
            confidence_level=0.95,
            margin_of_error=0.05,
            expected_proportion=0.5,
            round_step=100,
        )


def test_compute_cochran_sample_size_all_population_required() -> None:
    """Verify sample_size is capped at population_size."""
    result = compute_cochran_sample_size(
        population_size=50,
        confidence_level=0.95,
        margin_of_error=0.05,
        expected_proportion=0.5,
        round_step=100,
    )

    assert result.final_sample_size == 50


def test_compute_cochran_sample_size_custom_rounding_steps() -> None:
    """Verify custom round_step is applied correctly."""
    result_50 = compute_cochran_sample_size(
        population_size=10000,
        confidence_level=0.95,
        margin_of_error=0.05,
        expected_proportion=0.5,
        round_step=50,
    )

    # Should round up to next multiple of 50
    assert result_50.rounded_size % 50 == 0
    assert result_50.rounded_size >= result_50.finite_population_size


def test_compute_cochran_sample_size_invalid_confidence_level() -> None:
    """Verify confidence_level must be in (0, 1)."""
    with pytest.raises(ValueError, match="confidence_level must be in"):
        compute_cochran_sample_size(
            population_size=1000,
            confidence_level=1.5,
            margin_of_error=0.05,
            expected_proportion=0.5,
            round_step=100,
        )


def test_compute_cochran_sample_size_invalid_margin_of_error() -> None:
    """Verify margin_of_error must be > 0."""
    with pytest.raises(ValueError, match="margin_of_error must be > 0"):
        compute_cochran_sample_size(
            population_size=1000,
            confidence_level=0.95,
            margin_of_error=-0.05,
            expected_proportion=0.5,
            round_step=100,
        )


# ============================================================================
# Additional Complexity Bucket Tests (Spec Section 9.1.2)
# ============================================================================


@pytest.mark.parametrize(
    ("author_count", "expected_bucket"),
    [
        (1, "easy"),
        (3, "easy"),
        (4, "medium"),
        (7, "medium"),
        (8, "hard"),
        (20, "hard"),
    ],
)
def test_complexity_bucket_all_boundaries(
    author_count: int, expected_bucket: str
) -> None:
    """Verify all boundary conditions for complexity buckets."""
    bucket = complexity_bucket_for_author_count(
        author_count, default_complexity_buckets()
    )
    assert bucket == expected_bucket


def test_complexity_bucket_custom_config() -> None:
    """Verify custom bucket configuration is applied."""
    from research.labeling_sampling.contracts import ComplexityBucket

    custom_buckets = [
        ComplexityBucket(label="low", min_authors=1, max_authors=2),
        ComplexityBucket(label="high", min_authors=3, max_authors=None),
    ]

    assert complexity_bucket_for_author_count(1, custom_buckets) == "low"
    assert complexity_bucket_for_author_count(2, custom_buckets) == "low"
    assert complexity_bucket_for_author_count(3, custom_buckets) == "high"
    assert complexity_bucket_for_author_count(10, custom_buckets) == "high"


# ============================================================================
# Additional Proportional Allocation Tests (Spec Section 9.1.3)
# ============================================================================


def test_allocate_strata_simple_equal_division() -> None:
    """Verify equal allocation for equal-sized strata."""
    allocations = allocate_strata_proportionally(
        {
            "stratum_1": 100,
            "stratum_2": 100,
            "stratum_3": 100,
            "stratum_4": 100,
        },
        sample_size=400,
    )

    assert allocations == {
        "stratum_1": 100,
        "stratum_2": 100,
        "stratum_3": 100,
        "stratum_4": 100,
    }


def test_allocate_strata_with_fractional_remainders() -> None:
    """Verify fractional remainder distribution is deterministic."""
    allocations = allocate_strata_proportionally(
        {
            "a": 100,
            "b": 50,
            "c": 50,
        },
        sample_size=100,
    )

    # Total should equal sample_size
    assert sum(allocations.values()) == 100
    # Proportional allocation with remainder handling
    assert allocations["a"] > allocations["b"]


def test_allocate_strata_zero_sample_size() -> None:
    """Verify zero sample_size results in zero allocations."""
    allocations = allocate_strata_proportionally(
        {
            "stratum_1": 100,
            "stratum_2": 100,
        },
        sample_size=0,
    )

    assert allocations == {"stratum_1": 0, "stratum_2": 0}


def test_allocate_strata_small_strata_redistribution() -> None:
    """Verify redistribution when stratum is too small for its target."""
    allocations = allocate_strata_proportionally(
        {
            "large": 1000,
            "tiny": 1,
        },
        sample_size=500,
    )

    # tiny cannot get 0.5 records, should be handled
    assert allocations["tiny"] in [0, 1]
    assert sum(allocations.values()) == 500


# ============================================================================
# Field Validation Tests (Spec Section 9.1.6)
# ============================================================================


def test_field_mapping_projection_canonical_shape() -> None:
    """Verify raw records are projected to canonical shape via field_mapping."""
    records = [
        {
            "id": "paper-1",
            "year": 2024,
            "track": "conference",
            "author_list": ["a", "b", "c"],
            "url": "https://example.org/1.pdf",
        }
    ]

    config = SamplingConfig(
        primary_key_field="id",
        field_mapping={
            "record_id": "id",
            "publication_year": "year",
            "conference_track": "track",
            "authors": "author_list",
            "pdf_url": "url",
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
        population_filters=[],
        output_projection=[],
        sampling_parameters=SamplingParameters(seed="test"),
        complexity_buckets=default_complexity_buckets(),
    )

    result = run_sampling(records, config)
    assert len(result.sampled_records) == 1
    assert result.sampled_records[0].record_id == "paper-1"
    assert result.sampled_records[0].publication_year == 2024


def test_field_validation_missing_required_field() -> None:
    """Verify missing required field results in exclusion."""
    records = [
        {
            "id": "paper-1",
            "publication_year": 2024,
            "conference_track": "conference",
            "authors": ["a", "b"],
            "pdf_url": "https://example.org/1.pdf",
        },
        {
            "id": "paper-2",
            "publication_year": 2024,
            "conference_track": "conference",
            "authors": ["a", "b"],
            # Missing pdf_url
        },
    ]

    config = _build_sampling_config()
    result = run_sampling(records, config)

    # paper-2 should be excluded
    assert len(result.excluded_records) >= 1
    assert any(exc.record_id == "paper-2" for exc in result.excluded_records)


def test_field_validation_invalid_allowed_value() -> None:
    """Verify values outside allowed_values are excluded."""
    records = [
        {
            "id": "paper-1",
            "publication_year": 2024,
            "conference_track": "conference",
            "authors": ["a", "b"],
            "pdf_url": "https://example.org/1.pdf",
        },
        {
            "id": "paper-2",
            "publication_year": 2024,
            "conference_track": "unknown_track",  # Not in allowed_values
            "authors": ["a", "b"],
            "pdf_url": "https://example.org/2.pdf",
        },
    ]

    config = _build_sampling_config()
    result = run_sampling(records, config)

    # paper-2 should be excluded
    assert any(exc.record_id == "paper-2" for exc in result.excluded_records)


def test_primary_key_uniqueness_check() -> None:
    """Verify duplicate primary keys fail fast."""
    records = [
        {
            "id": "same-id",
            "publication_year": 2024,
            "conference_track": "conference",
            "authors": ["a"],
            "pdf_url": "https://example.org/1.pdf",
        },
        {
            "id": "same-id",  # Duplicate!
            "publication_year": 2024,
            "conference_track": "conference",
            "authors": ["b"],
            "pdf_url": "https://example.org/2.pdf",
        },
    ]

    config = _build_sampling_config()
    with pytest.raises(ValueError, match="Duplicate primary key"):
        run_sampling(records, config)


# ============================================================================
# Determinism and Reproducibility Tests (Spec Section 9.1.5)
# ============================================================================


def test_determinism_same_seed_same_output() -> None:
    """Verify identical seed produces identical sample sets."""
    records = [
        {
            "id": f"paper-{i}",
            "publication_year": 2024,
            "conference_track": "conference",
            "authors": ["a", "b", "c"],
            "pdf_url": f"https://example.org/{i}.pdf",
        }
        for i in range(1, 101)
    ]

    config_seed42 = _build_sampling_config(seed="42")
    result1 = run_sampling(records, config_seed42)
    result2 = run_sampling(records, config_seed42)

    ids1 = sorted([r.record_id for r in result1.sampled_records])
    ids2 = sorted([r.record_id for r in result2.sampled_records])

    assert ids1 == ids2


def test_determinism_different_seed_different_output() -> None:
    """Verify different seeds produce different sample sets."""
    records = [
        {
            "id": f"paper-{i}",
            "publication_year": 2024,
            "conference_track": "conference",
            "authors": ["a", "b", "c"],
            "pdf_url": f"https://example.org/{i}.pdf",
        }
        for i in range(1, 101)
    ]

    config_seed42 = _build_sampling_config(seed="42")
    config_seed99 = _build_sampling_config(seed="99")

    result1 = run_sampling(records, config_seed42)
    result2 = run_sampling(records, config_seed99)

    ids1 = set(r.record_id for r in result1.sampled_records)
    ids2 = set(r.record_id for r in result2.sampled_records)

    # With different seeds, samples should differ (high probability)
    assert ids1 != ids2
