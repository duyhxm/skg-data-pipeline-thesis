from __future__ import annotations

import pytest

from research.labeling_sampling.contracts import (
    OutputProjection,
    PopulationFilter,
    SamplingConfig,
    SamplingParameters,
    default_complexity_buckets,
)
from research.labeling_sampling.sampler import run_sampling


def _build_sampling_config(
    *,
    seed: str = "quality-seed",
    population_filters: list[PopulationFilter] | None = None,
    output_projection: list[OutputProjection] | None = None,
) -> SamplingConfig:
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
        allowed_values={},
        invalid_record_policy="exclude_with_reason",
        population_filters=list(population_filters or []),
        output_projection=list(output_projection or []),
        sampling_parameters=SamplingParameters(
            confidence_level=0.95,
            margin_of_error=0.4,
            expected_proportion=0.5,
            round_step=1,
            seed=seed,
        ),
        complexity_buckets=default_complexity_buckets(),
    )


def _build_filter_records() -> list[dict[str, object]]:
    return [
        {
            "id": "p2020",
            "publication_year": 2020,
            "conference_track": "workshop",
            "authors": ["a", "b"],
            "pdf_url": "https://example.org/p2020.pdf",
        },
        {
            "id": "p2021",
            "publication_year": 2021,
            "conference_track": "conference",
            "authors": ["a", "b", "c"],
            "pdf_url": "https://example.org/p2021.pdf",
        },
        {
            "id": "p2022",
            "publication_year": 2022,
            "conference_track": "conference",
            "authors": ["a", "b", "c", "d"],
            "pdf_url": "https://example.org/p2022.pdf",
        },
        {
            "id": "p2023",
            "publication_year": 2023,
            "conference_track": "datasets_and_benchmarks",
            "authors": ["a", "b", "c", "d", "e"],
            "pdf_url": "https://example.org/p2023.pdf",
        },
        {
            "id": "p2024",
            "publication_year": 2024,
            "conference_track": "conference",
            "authors": ["a", "b", "c", "d", "e", "f"],
            "pdf_url": "https://example.org/p2024.pdf",
        },
    ]


def test_sampling_is_stable_across_repeated_runs_with_same_seed() -> None:
    records = [
        {
            "id": f"paper-{index:02d}",
            "publication_year": 2024,
            "conference_track": "conference",
            "authors": ["a", "b", "c", "d"],
            "pdf_url": f"https://example.org/{index:02d}.pdf",
        }
        for index in range(1, 15)
    ]
    config = _build_sampling_config(seed="repeatable-seed")

    first_result = run_sampling(records, config)
    second_result = run_sampling(records, config)

    assert [item.record_id for item in first_result.sampled_records] == [
        item.record_id for item in second_result.sampled_records
    ]
    assert first_result.source_fingerprint == second_result.source_fingerprint
    assert first_result.sample_size.final_sample_size == len(
        first_result.sampled_records
    )


@pytest.mark.parametrize(
    ("population_filter", "expected_population_ids"),
    [
        (
            PopulationFilter(
                field="conference_track",
                op="equals",
                value="conference",
            ),
            ["p2021", "p2022", "p2024"],
        ),
        (
            PopulationFilter(
                field="conference_track",
                op="in",
                values=("conference", "workshop"),
            ),
            ["p2020", "p2021", "p2022", "p2024"],
        ),
        (
            PopulationFilter(
                field="publication_year",
                op="gte",
                minimum=2023,
            ),
            ["p2023", "p2024"],
        ),
        (
            PopulationFilter(
                field="publication_year",
                op="lte",
                maximum=2021,
            ),
            ["p2020", "p2021"],
        ),
        (
            PopulationFilter(
                field="publication_year",
                op="between",
                minimum=2021,
                maximum=2023,
            ),
            ["p2021", "p2022", "p2023"],
        ),
    ],
)
def test_population_filters_apply_expected_boundaries(
    population_filter: PopulationFilter,
    expected_population_ids: list[str],
) -> None:
    records = _build_filter_records()
    config = _build_sampling_config(population_filters=[population_filter])

    result = run_sampling(records, config)

    assert [
        item.record_id for item in result.population_records
    ] == expected_population_ids
    excluded = [
        item
        for item in result.excluded_records
        if item.reason_code == "not_in_population_filter"
    ]
    assert len(excluded) == len(records) - len(expected_population_ids)
    assert {item.field_path for item in excluded} == {population_filter.field}


def test_output_projection_fails_when_source_field_never_resolves() -> None:
    config = _build_sampling_config(
        output_projection=[
            OutputProjection(
                column="missing_projection",
                source_field="metadata.title",
            )
        ]
    )

    with pytest.raises(
        ValueError,
        match="output_projection contains fields that were not resolved",
    ):
        run_sampling(_build_filter_records(), config)
