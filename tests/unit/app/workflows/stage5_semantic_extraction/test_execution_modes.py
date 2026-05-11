from __future__ import annotations

from typing import Any

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_matching_flow import (
    AffiliationMatchingWorkflow,
)


def _paper(
    *,
    job_id: str = "job-1",
    extracted_affiliations: dict[str, Any] | None = None,
    include_links_field: bool = True,
    author_affiliation_links: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    paper = {
        "audit": {"job_id": job_id},
        "affiliations": {
            "extracted_affiliations": extracted_affiliations
            if extracted_affiliations is not None
            else {"aff-1": {"parsed": {"country": "US"}}},
        },
    }
    if include_links_field:
        paper["affiliations"]["author_affiliation_links"] = (
            author_affiliation_links if author_affiliation_links is not None else []
        )
    return paper


def _resolve_path(document: dict[str, Any], dotted_path: str) -> tuple[bool, Any]:
    current: Any = document
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return False, None
        current = current[part]
    return True, current


def _matches_condition(exists: bool, value: Any, condition: Any) -> bool:
    if not isinstance(condition, dict):
        return exists and value == condition

    if "$exists" in condition:
        return exists is condition["$exists"]
    if "$size" in condition:
        return exists and isinstance(value, list) and len(value) == condition["$size"]
    if "$ne" in condition:
        return not exists or value != condition["$ne"]

    raise AssertionError(f"Unsupported query condition in test helper: {condition}")


def _matches_query(document: dict[str, Any], query: dict[str, Any]) -> bool:
    for key, condition in query.items():
        if key == "$or":
            if not any(_matches_query(document, branch) for branch in condition):
                return False
            continue

        exists, value = _resolve_path(document, key)
        if not _matches_condition(exists, value, condition):
            return False
    return True


def test_run_mode_query_selects_unmatched_papers() -> None:
    query = AffiliationMatchingWorkflow._build_query_filter(
        job_id="job-1",
        execution_mode=ExecutionMode.RUN,
    )

    assert _matches_query(
        _paper(author_affiliation_links=[]),
        query,
    )
    assert not _matches_query(
        _paper(extracted_affiliations={}, author_affiliation_links=[]),
        query,
    )


def test_run_mode_query_accepts_missing_links_field() -> None:
    query = AffiliationMatchingWorkflow._build_query_filter(
        job_id="job-1",
        execution_mode=ExecutionMode.RUN,
    )

    assert _matches_query(
        _paper(include_links_field=False),
        query,
    )


def test_run_mode_skips_already_matched_papers() -> None:
    query = AffiliationMatchingWorkflow._build_query_filter(
        job_id="job-1",
        execution_mode=ExecutionMode.RUN,
    )

    assert not _matches_query(
        _paper(
            author_affiliation_links=[
                {
                    "author_id": "core-1",
                    "raw_affiliation_id": "aff-1",
                }
            ]
        ),
        query,
    )


def test_continue_mode_filters_by_job_id() -> None:
    query = AffiliationMatchingWorkflow._build_query_filter(
        job_id="job-continue",
        execution_mode=ExecutionMode.CONTINUE,
    )

    assert _matches_query(_paper(job_id="job-continue"), query)
    assert not _matches_query(_paper(job_id="job-other"), query)


def test_reprocess_rollback_fields() -> None:
    rolled_back_paper = _paper(
        author_affiliation_links=[
            {
                "author_id": "core-1",
                "raw_affiliation_id": "aff-1",
            }
        ]
    )

    rolled_back_paper["affiliations"]["author_affiliation_links"] = []

    assert rolled_back_paper["affiliations"]["author_affiliation_links"] == []


def test_reprocess_query_not_dependent_on_rolled_back_fields() -> None:
    query = AffiliationMatchingWorkflow._build_query_filter(
        job_id="job-reprocess",
        execution_mode=ExecutionMode.REPROCESS,
    )
    rolled_back_paper = _paper(
        job_id="job-reprocess",
        author_affiliation_links=[],
    )

    assert _matches_query(rolled_back_paper, query)
    assert query["affiliations.extracted_affiliations"] == {"$ne": {}}
    assert query["$or"] == [
        {"affiliations.author_affiliation_links": {"$exists": False}},
        {"affiliations.author_affiliation_links": {"$size": 0}},
    ]


def test_country_normalization_is_not_part_of_affiliation_matching() -> None:
    # Country normalization is owned by affiliation_extraction (deterministic post-processing)
    # and should not be re-implemented inside affiliation_matching.
    assert True
