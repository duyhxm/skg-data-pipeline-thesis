from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from typing import Any
from unittest.mock import MagicMock

import pytest

from skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_matching_flow import (
    AffiliationMatchingWorkflow,
)
from skg_pipeline.contracts.models.paper_blocks.affiliations import (
    AuthorAffiliationLink,
)

WORKFLOW_LOGGER = (
    "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_matching_flow"
)
WORKER_LOGGER = (
    "skg_pipeline.modules.stage5_semantic_extraction.affiliation_matching.worker"
)


def _make_runtime_config() -> MagicMock:
    runtime_config = MagicMock()
    runtime_config.stages.semantic.affiliation_matching.model_dump.return_value = {
        "fuzzy_threshold": 0.85,
        "positional_confidence": 0.6,
        "positional_min_similarity": 0.5,
        "batch_size": 100,
    }
    return runtime_config


def _author(
    name: str,
    *,
    author_id: str | None = None,
    affiliation_id_refs: list[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": name}
    if author_id is not None:
        payload["author_id"] = author_id
    if affiliation_id_refs is not None:
        payload["affiliation_id_refs"] = affiliation_id_refs
    return payload


def _affiliation(country: str | None, institution: str) -> dict[str, Any]:
    return {
        "raw_string": f"{institution}, {country}" if country else institution,
        "parsed": {
            "institution": institution,
            "department": None,
            "laboratory": None,
            "city": None,
            "country": country,
            "state_region": None,
        },
    }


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


def _set_dotted_path(document: dict[str, Any], dotted_path: str, value: Any) -> None:
    current = document
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = value


def _project_document(document: dict[str, Any], fields: list[str]) -> dict[str, Any]:
    projected: dict[str, Any] = {}
    for field in fields:
        exists, value = _resolve_path(document, field)
        if exists:
            _set_dotted_path(projected, field, deepcopy(value))
    return projected


class InMemoryPaperRepo:
    def __init__(self, papers: list[dict[str, Any]]) -> None:
        self._papers = {paper["paper_id"]: deepcopy(paper) for paper in papers}
        self.find_queries: list[dict[str, Any]] = []
        self.patch_calls: list[list[dict[str, Any]]] = []

    def find_projections(
        self,
        *,
        query_filter: dict[str, Any],
        fields: list[str],
        batch_size: int,
    ) -> list[dict[str, Any]]:
        self.find_queries.append(
            {
                "query_filter": deepcopy(query_filter),
                "fields": list(fields),
                "batch_size": batch_size,
            }
        )
        return [
            _project_document(paper, fields)
            for paper in self._papers.values()
            if _matches_query(paper, query_filter)
        ]

    def bulk_patch_blocks(self, patches: list[dict[str, Any]]) -> None:
        self.patch_calls.append(deepcopy(patches))
        for patch in patches:
            paper = self._papers[patch["paper_id"]]
            for dotted_path, value in patch["blocks"].items():
                _set_dotted_path(paper, dotted_path, deepcopy(value))

    def get_paper(self, paper_id: str) -> dict[str, Any]:
        return deepcopy(self._papers[paper_id])


@pytest.mark.integration
def test_affiliation_matching_workflow_smoke_runs_query_match_normalize_patch_and_audit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    paper_repo = InMemoryPaperRepo(
        [
            {
                "paper_id": "paper-smoke",
                "audit": {"job_id": "job-1"},
                "core": {
                    "authors": [
                        _author("Alice Johnson", author_id="core-1"),
                        _author("John Smith", author_id="core-2"),
                        _author("Mary Ann Lee", author_id="core-3"),
                    ]
                },
                "affiliations": {
                    "extracted_authors": [
                        _author("Alice Johnson", affiliation_id_refs=["aff-1"]),
                        _author("John Smyth", affiliation_id_refs=["aff-2"]),
                        _author("M. Lee", affiliation_id_refs=["aff-3"]),
                    ],
                    "extracted_affiliations": {
                        "aff-1": _affiliation("US", "Example University"),
                        "aff-2": _affiliation("Canada", "North Lab"),
                        "aff-3": _affiliation("USA", "Seoul AI Center"),
                    },
                },
            }
        ]
    )
    workflow = AffiliationMatchingWorkflow(
        runtime_config=_make_runtime_config(),
        paper_repo=paper_repo,
    )

    with caplog.at_level("INFO", logger=WORKFLOW_LOGGER), caplog.at_level(
        "INFO", logger=WORKER_LOGGER
    ):
        result = workflow.execute(
            job_id="job-1",
            run_id="run-1",
            config={"execution_mode": "run"},
        )

    assert result == {
        "processed_count": 1,
        "failed_count": 0,
        "message": "Completed affiliation_matching: processed=1, failed=0",
    }
    assert paper_repo.find_queries == [
        {
            "query_filter": {
                "audit.job_id": "job-1",
                "affiliations.extracted_affiliations": {"$ne": {}},
                "$or": [
                    {"affiliations.author_affiliation_links": {"$exists": False}},
                    {"affiliations.author_affiliation_links": {"$size": 0}},
                ],
            },
            "fields": [
                "paper_id",
                "core.authors",
                "affiliations.extracted_affiliations",
                "affiliations.extracted_authors",
                "affiliations.author_affiliation_links",
            ],
            "batch_size": 100,
        }
    ]

    assert len(paper_repo.patch_calls) == 1
    patch_payload = paper_repo.patch_calls[0][0]
    assert patch_payload["paper_id"] == "paper-smoke"
    assert patch_payload["blocks"]["audit.last_updated_by_run_id"] == "run-1"
    assert "audit.last_updated_at" in patch_payload["blocks"]

    saved_paper = paper_repo.get_paper("paper-smoke")
    saved_links = saved_paper["affiliations"]["author_affiliation_links"]
    assert [link["author_matching_strategy"] for link in saved_links] == [
        "exact_match",
        "fuzzy_match",
        "positional_heuristic",
    ]
    # Country normalization is owned by affiliation_extraction; affiliation_matching should not mutate it.
    assert saved_paper["affiliations"]["extracted_affiliations"]["aff-1"]["parsed"][
        "country"
    ] == "US"
    assert saved_paper["affiliations"]["extracted_affiliations"]["aff-3"]["parsed"][
        "country"
    ] == "USA"
    assert saved_paper["audit"]["last_updated_by_run_id"] == "run-1"
    datetime.fromisoformat(saved_paper["audit"]["last_updated_at"])
    assert "raw_references" not in saved_paper.get("affiliations", {})

    for link in saved_links:
        AuthorAffiliationLink.model_validate(link)

    strategy_counts = {
        getattr(record, "event", None): getattr(record, "matched_count", None)
        for record in caplog.records
        if getattr(record, "event", "").endswith("_applied")
    }
    assert strategy_counts == {
        "stage5_affiliation_matching_exact_applied": 1,
        "stage5_affiliation_matching_fuzzy_applied": 1,
        "stage5_affiliation_matching_positional_applied": 1,
    }


@pytest.mark.integration
def test_affiliation_matching_workflow_handles_empty_extracted_authors() -> None:
    paper_repo = InMemoryPaperRepo(
        [
            {
                "paper_id": "paper-empty",
                "audit": {"job_id": "job-1"},
                "core": {"authors": [_author("Alice Example", author_id="core-1")]},
                "affiliations": {
                    "extracted_authors": [],
                    "extracted_affiliations": {
                        "aff-1": _affiliation("US", "Example University")
                    },
                    "author_affiliation_links": [],
                },
            }
        ]
    )
    workflow = AffiliationMatchingWorkflow(
        runtime_config=_make_runtime_config(),
        paper_repo=paper_repo,
    )

    result = workflow.execute(job_id="job-1", run_id="run-2", config={})

    assert result["processed_count"] == 1
    assert result["failed_count"] == 0
    saved_paper = paper_repo.get_paper("paper-empty")
    assert saved_paper["affiliations"]["author_affiliation_links"] == []
    assert saved_paper["audit"]["last_updated_by_run_id"] == "run-2"


@pytest.mark.integration
def test_affiliation_matching_workflow_all_exact_matches_produce_full_confidence() -> None:
    paper_repo = InMemoryPaperRepo(
        [
            {
                "paper_id": "paper-exact",
                "audit": {"job_id": "job-1"},
                "core": {
                    "authors": [
                        _author("Alice Example", author_id="core-1"),
                        _author("Bob Example", author_id="core-2"),
                    ]
                },
                "affiliations": {
                    "extracted_authors": [
                        _author("Alice Example", affiliation_id_refs=["aff-1"]),
                        _author("Bob Example", affiliation_id_refs=["aff-2"]),
                    ],
                    "extracted_affiliations": {
                        "aff-1": _affiliation("France", "Example University"),
                        "aff-2": _affiliation("Germany", "Example Institute"),
                    },
                    "author_affiliation_links": [],
                },
            }
        ]
    )
    workflow = AffiliationMatchingWorkflow(
        runtime_config=_make_runtime_config(),
        paper_repo=paper_repo,
    )

    workflow.execute(job_id="job-1", run_id="run-3", config={})

    saved_links = paper_repo.get_paper("paper-exact")["affiliations"][
        "author_affiliation_links"
    ]
    assert len(saved_links) == 2
    assert {link["author_match_confidence"] for link in saved_links} == {1.0}
    assert {link["author_matching_strategy"] for link in saved_links} == {
        "exact_match"
    }
    for link in saved_links:
        AuthorAffiliationLink.model_validate(link)


@pytest.mark.integration
def test_affiliation_matching_workflow_logs_unmatched_authors_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    paper_repo = InMemoryPaperRepo(
        [
            {
                "paper_id": "paper-unmatched",
                "audit": {"job_id": "job-1"},
                "core": {"authors": [_author("Alice Example", author_id="core-1")]},
                "affiliations": {
                    "extracted_authors": [
                        _author("Alice Example", affiliation_id_refs=["aff-1"]),
                        _author("Ghost Writer", affiliation_id_refs=["aff-2"]),
                    ],
                    "extracted_affiliations": {
                        "aff-1": _affiliation("US", "Example University"),
                        "aff-2": _affiliation("Canada", "Phantom Lab"),
                    },
                    "author_affiliation_links": [],
                },
            }
        ]
    )
    workflow = AffiliationMatchingWorkflow(
        runtime_config=_make_runtime_config(),
        paper_repo=paper_repo,
    )

    with caplog.at_level("INFO", logger=WORKER_LOGGER):
        result = workflow.execute(job_id="job-1", run_id="run-4", config={})

    assert result["processed_count"] == 1
    saved_links = paper_repo.get_paper("paper-unmatched")["affiliations"][
        "author_affiliation_links"
    ]
    assert len(saved_links) == 1
    AuthorAffiliationLink.model_validate(saved_links[0])

    unmatched_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None)
        == "stage5_affiliation_matching_unmatched_authors"
    )
    assert unmatched_event.paper_id == "paper-unmatched"
    assert unmatched_event.unmatched_names == ["Ghost Writer"]
