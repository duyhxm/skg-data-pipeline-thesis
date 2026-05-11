from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_matching_flow import (
    AffiliationMatchingWorkflow,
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


def _paper(
    paper_id: str,
    *,
    extracted_country: str = "US",
) -> dict:
    return {
        "paper_id": paper_id,
        "core": {
            "authors": [{"name": "Alice Example", "author_id": "core-1"}],
        },
        "affiliations": {
            "extracted_authors": [
                {"name": "Alice Example", "affiliation_id_refs": ["aff-1"]}
            ],
            "extracted_affiliations": {
                "aff-1": {"parsed": {"country": extracted_country}}
            },
        },
    }


def test_workflow_query_projection_and_patch_payload() -> None:
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    paper_repo.find_projections.return_value = [_paper("paper-1")]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_matching_flow.AffiliationMatchingWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.match.return_value = [
            {
                "author_id": "core-1",
                "raw_affiliation_id": "aff-1",
                "author_match_confidence": 1.0,
                "author_matching_strategy": "exact_match",
                "matched_at": "2026-04-28T00:00:00+00:00",
            }
        ]

        workflow = AffiliationMatchingWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
        )
        result = workflow.execute(
            job_id="job-1",
            run_id="run-1",
            config={},
        )

    find_call = paper_repo.find_projections.call_args.kwargs
    assert find_call["query_filter"] == {
        "audit.job_id": "job-1",
        "affiliations.extracted_affiliations": {"$ne": {}},
        "$or": [
            {"affiliations.author_affiliation_links": {"$exists": False}},
            {"affiliations.author_affiliation_links": {"$size": 0}},
        ],
    }
    assert find_call["fields"] == [
        "paper_id",
        "core.authors",
        "affiliations.extracted_affiliations",
        "affiliations.extracted_authors",
        "affiliations.author_affiliation_links",
    ]
    assert find_call["batch_size"] == 100

    mock_worker_cls.assert_called_once_with(
        fuzzy_threshold=0.85,
        positional_confidence=0.6,
        positional_min_similarity=0.5,
    )
    mock_worker.match.assert_called_once()

    paper_repo.bulk_patch_blocks.assert_called_once()
    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["paper_id"] == "paper-1"
    assert (
        patch_payload["blocks"]["affiliations.author_affiliation_links"]
        == mock_worker.match.return_value
    )
    assert patch_payload["blocks"]["audit.last_updated_by_run_id"] == "run-1"
    assert "audit.last_updated_at" in patch_payload["blocks"]
    # T-08: governance.state must NOT be set by workflow (engine bulk update)
    assert "governance.state" not in patch_payload["blocks"]

    assert result == {
        "processed_count": 1,
        "failed_count": 0,
        "message": "Completed affiliation_matching: processed=1, failed=0",
    }


@pytest.mark.parametrize("execution_mode", ["run", "continue", "reprocess"])
def test_workflow_uses_explicit_execution_mode_from_effective_config(
    execution_mode: str,
) -> None:
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    paper_repo.find_projections.return_value = []

    workflow = AffiliationMatchingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
    )
    workflow.execute(
        job_id="job-1",
        run_id="run-1",
        config={"execution_mode": execution_mode},
    )

    find_call = paper_repo.find_projections.call_args.kwargs
    assert find_call["query_filter"] == {
        "audit.job_id": "job-1",
        "affiliations.extracted_affiliations": {"$ne": {}},
        "$or": [
            {"affiliations.author_affiliation_links": {"$exists": False}},
            {"affiliations.author_affiliation_links": {"$size": 0}},
        ],
    }


def test_build_query_filter_tolerates_missing_links_field() -> None:
    query = AffiliationMatchingWorkflow._build_query_filter(
        job_id="job-1",
        execution_mode=ExecutionMode.RUN,
    )

    assert query["$or"] == [
        {"affiliations.author_affiliation_links": {"$exists": False}},
        {"affiliations.author_affiliation_links": {"$size": 0}},
    ]


def test_workflow_continues_processing_when_one_paper_fails() -> None:
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    paper_repo.find_projections.return_value = [_paper("paper-1"), _paper("paper-2")]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_matching_flow.AffiliationMatchingWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.match.side_effect = [
            RuntimeError("boom"),
            [
                {
                    "author_id": "core-1",
                    "raw_affiliation_id": "aff-1",
                    "author_match_confidence": 1.0,
                    "author_matching_strategy": "exact_match",
                    "matched_at": "2026-04-28T00:00:00+00:00",
                }
            ],
        ]

        workflow = AffiliationMatchingWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
        )
        result = workflow.execute(job_id="job-1", run_id="run-1", config={})

    assert paper_repo.bulk_patch_blocks.call_count == 1
    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["paper_id"] == "paper-2"
    assert result == {
        "processed_count": 1,
        "failed_count": 1,
        "message": "Completed affiliation_matching: processed=1, failed=1",
    }
