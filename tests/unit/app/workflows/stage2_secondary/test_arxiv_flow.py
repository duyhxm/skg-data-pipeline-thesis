from datetime import datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pydantic
import pymongo
import pytest

from skg_pipeline.app.orchestrators.error_taxonomy import FatalPipelineError
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.app.workflows.stage2_secondary.arxiv_flow import (
    ArxivEnrichmentWorkflow,
)
from skg_pipeline.config.models import APIRateLimitConfig, APIRetryConfig
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType
from skg_pipeline.modules.stage2_secondary.arxiv_enrichment.client import (
    ArxivRateLimitExceededError,
)


def test_arxiv_workflow_integrates_with_db():
    runtime_config = MagicMock()
    runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "matching": {
            "title_weight": 0.7,
            "author_weight": 0.3,
            "title_min_threshold": 0.6,
            "author_min_threshold": 0.5,
            "final_score_threshold": 0.6,
            "early_stop_threshold": 0.85,
            "ambiguous_margin": 0.03,
        },
    }
    runtime_config.resolve_api_policy.return_value = SimpleNamespace(
        retry=APIRetryConfig(),
        rate_limit=APIRateLimitConfig(),
    )

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = [
        [
            {
                "_id": 1,
                "paper_id": "paper_1",
                "core": {"title": "T1", "authors": []},
                "audit": {},
            },
            {
                "_id": 2,
                "paper_id": "paper_2",
                "core": {"title": "T2", "authors": []},
                "audit": {},
            },
        ],
        [],
    ]

    workflow = ArxivEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    batch_1 = {
        "domain_data": [
            {"paper_id": "paper_1", "blocks": {"source": {}, "audit": {}}},
            {"paper_id": "paper_2", "blocks": {"source": {}, "audit": {}}},
        ],
        "raw_responses": [
            SimpleNamespace(response_payload={"match_result": {"match_status": "MATCHED"}}),
            SimpleNamespace(response_payload={"match_result": {"match_status": "NOT_FOUND"}}),
        ],
    }
    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.arxiv_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch_1])

        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"batch_size": 10},
        )

    find_projection_kwargs = paper_repo.find_projection_page.call_args_list[0].kwargs
    assert find_projection_kwargs["query_filter"] == {
        "audit.job_id": "job_1",
        "$or": [
            {
                "governance.module_completion.arxiv_enrichment": {"$exists": True, "$ne": True},
                "governance.module_failures.arxiv_enrichment.error_type": {"$ne": "TERMINAL"},
            },
            {
                "governance.module_completion.arxiv_enrichment": {"$exists": False},
                "source.arxiv": {"$exists": False},
            },
        ],
    }
    assert find_projection_kwargs["fields"] == [
        "paper_id",
        "core.title",
        "core.authors",
        "source.raw_references",
        "governance.module_completion.arxiv_enrichment",
        "governance.module_failures.arxiv_enrichment",
    ]

    assert paper_repo.bulk_patch_blocks.call_count == 1
    assert raw_repo.insert_responses.call_count == 1
    # Verify governance completion patches were applied to domain_data
    patched_payload = paper_repo.bulk_patch_blocks.call_args_list[0][0][0]
    for item in patched_payload:
        gov = item["blocks"].get("governance", {})
        assert gov.get("module_completion.arxiv_enrichment") is True
    assert raw_repo.insert_responses.call_args_list[0][0][0] == batch_1["raw_responses"]

    process_kwargs = mock_process_batch.call_args.kwargs
    assert process_kwargs["job_id"] == "job_1"
    assert process_kwargs["batch_size"] == 10
    assert process_kwargs["limit"] == 2
    assert isinstance(process_kwargs["matching_config"], dict)
    assert process_kwargs["matching_config"]["title_weight"] == 0.7
    assert process_kwargs["matching_config"]["ambiguous_margin"] == 0.03

    assert result["processed_count"] == 2
    assert result["matched_count"] == 1
    assert result["not_found_count"] == 1
    assert result["failed_count"] == 0


def test_arxiv_workflow_emits_lifecycle_events(caplog):
    runtime_config = MagicMock()
    runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
        "batch_size": 20,
        "limit": None,
        "matching": {},
    }
    runtime_config.resolve_api_policy.return_value = SimpleNamespace(
        retry=APIRetryConfig(),
        rate_limit=APIRateLimitConfig(),
    )
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = [[],]

    workflow = ArxivEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with caplog.at_level(
        "INFO", logger="skg_pipeline.app.workflows.stage2_secondary.arxiv_flow"
    ):
        workflow.execute(job_id="job_1", run_id="run_1", config={})

    events = [getattr(record, "event", None) for record in caplog.records]
    assert "stage2_arxiv_enrichment_workflow_started" in events
    assert "stage2_arxiv_enrichment_query_filter_resolved" in events
    assert "stage2_arxiv_enrichment_workflow_completed" in events


def test_arxiv_query_filter_run_uses_pessm_filter():
    runtime_config = MagicMock()
    runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
        "batch_size": 20,
        "limit": None,
        "matching": {},
    }
    runtime_config.resolve_api_policy.return_value = SimpleNamespace(
        retry=APIRetryConfig(),
        rate_limit=APIRateLimitConfig(),
    )

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.return_value = []

    workflow = ArxivEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.arxiv_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([])
        workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={},
        )

    find_projection_kwargs = paper_repo.find_projection_page.call_args.kwargs
    assert find_projection_kwargs["query_filter"] == {
        "audit.job_id": "job_1",
        "$or": [
            {
                "governance.module_completion.arxiv_enrichment": {"$exists": True, "$ne": True},
                "governance.module_failures.arxiv_enrichment.error_type": {"$ne": "TERMINAL"},
            },
            {
                "governance.module_completion.arxiv_enrichment": {"$exists": False},
                "source.arxiv": {"$exists": False},
            },
        ],
    }


def test_arxiv_query_filter_uses_sparse_model_convention():
    assert ArxivEnrichmentWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=ExecutionMode.RUN,
    ) == {
        "audit.job_id": "job_1",
        "$or": [
            {
                "governance.module_completion.arxiv_enrichment": {"$exists": True, "$ne": True},
                "governance.module_failures.arxiv_enrichment.error_type": {"$ne": "TERMINAL"},
            },
            {
                "governance.module_completion.arxiv_enrichment": {"$exists": False},
                "source.arxiv": {"$exists": False},
            },
        ],
    }


def test_arxiv_query_filter_reprocess_uses_job_scope_only():
    assert ArxivEnrichmentWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=ExecutionMode.REPROCESS,
    ) == {"audit.job_id": "job_1"}


@pytest.mark.parametrize("execution_mode", ["run", "continue"])
def test_arxiv_query_filter_continue_matches_run_policy(execution_mode):
    mode = ExecutionMode(execution_mode)
    assert ArxivEnrichmentWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=mode,
    ) == {
        "audit.job_id": "job_1",
        "$or": [
            {
                "governance.module_completion.arxiv_enrichment": {"$exists": True, "$ne": True},
                "governance.module_failures.arxiv_enrichment.error_type": {"$ne": "TERMINAL"},
            },
            {
                "governance.module_completion.arxiv_enrichment": {"$exists": False},
                "source.arxiv": {"$exists": False},
            },
        ],
    }


def test_arxiv_mode_policy_labels_are_explicit():
    assert (
        ArxivEnrichmentWorkflow._mode_policy_label(ExecutionMode.RUN)
        == "forward_pending_enrichment"
    )
    assert (
        ArxivEnrichmentWorkflow._mode_policy_label(ExecutionMode.CONTINUE)
        == "forward_pending_enrichment"
    )
    assert (
        ArxivEnrichmentWorkflow._mode_policy_label(ExecutionMode.REPROCESS)
        == "reprocess_job_scope_only"
    )


def test_arxiv_workflow_applies_dynamic_governance_promotion():
    runtime_config = MagicMock()
    runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
        "batch_size": 20,
        "limit": None,
        "matching": {},
    }
    runtime_config.resolve_api_policy.return_value = SimpleNamespace(
        retry=APIRetryConfig(),
        rate_limit=APIRateLimitConfig(),
    )

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = [
        [{"_id": 1, "paper_id": "paper_1", "core": {"title": "T1", "authors": []}, "audit": {}}],
        [],
    ]
    workflow = ArxivEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )
    batch = {
        "domain_data": [{"paper_id": "paper_1", "blocks": {"source": {}, "audit": {}}}],
        "raw_responses": [],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.arxiv_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch])
        workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={},
        )

    patched_payload = paper_repo.bulk_patch_blocks.call_args.args[0]
    # T-08: governance.state must NOT be set by workflow (engine bulk update)
    assert "state" not in patched_payload[0]["blocks"]["governance"]


def test_arxiv_workflow_pages_with_checkpoint_and_global_limit():
    runtime_config = MagicMock()
    runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
        "batch_size": 2,
        "limit": None,
        "matching": {},
    }
    runtime_config.resolve_api_policy.return_value = SimpleNamespace(
        retry=APIRetryConfig(),
        rate_limit=APIRateLimitConfig(),
    )

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = [
        [
            {"_id": 1, "paper_id": "paper_1", "core": {"title": "T1", "authors": []}},
            {"_id": 2, "paper_id": "paper_2", "core": {"title": "T2", "authors": []}},
        ],
        [
            {"_id": 3, "paper_id": "paper_3", "core": {"title": "T3", "authors": []}},
            {"_id": 4, "paper_id": "paper_4", "core": {"title": "T4", "authors": []}},
        ],
    ]

    workflow = ArxivEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )
    batch_1 = {
        "domain_data": [
            {"paper_id": "paper_1", "blocks": {"source": {}, "audit": {}}},
            {"paper_id": "paper_2", "blocks": {"source": {}, "audit": {}}},
        ],
        "raw_responses": [
            SimpleNamespace(response_payload={"match_result": {"match_status": "MATCHED"}}),
            SimpleNamespace(response_payload={"match_result": {"match_status": "NOT_FOUND"}}),
        ],
    }
    batch_2 = {
        "domain_data": [{"paper_id": "paper_3", "blocks": {"source": {}, "audit": {}}}],
        "raw_responses": [
            SimpleNamespace(response_payload={"match_result": {"match_status": "MATCHED"}})
        ],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.arxiv_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.side_effect = [iter([batch_1]), iter([batch_2])]
        workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"limit": 3},
        )

    first_call = paper_repo.find_projection_page.call_args_list[0].kwargs
    second_call = paper_repo.find_projection_page.call_args_list[1].kwargs
    assert first_call["last_seen_id"] is None
    assert second_call["last_seen_id"] == 2

    first_worker_call = mock_process_batch.call_args_list[0].kwargs
    second_worker_call = mock_process_batch.call_args_list[1].kwargs
    assert first_worker_call["limit"] == 2
    assert second_worker_call["limit"] == 1


def test_arxiv_workflow_raises_when_worker_interrupts_partial_page():
    runtime_config = MagicMock()
    runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
        "batch_size": 10,
        "limit": None,
        "matching": {},
    }
    runtime_config.resolve_api_policy.return_value = SimpleNamespace(
        retry=APIRetryConfig(),
        rate_limit=APIRateLimitConfig(),
    )

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = [
        [
            {"_id": 1, "paper_id": "paper_1", "core": {"title": "T1", "authors": []}},
            {"_id": 2, "paper_id": "paper_2", "core": {"title": "T2", "authors": []}},
            {"_id": 3, "paper_id": "paper_3", "core": {"title": "T3", "authors": []}},
        ],
    ]

    workflow = ArxivEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )
    partial_batch = {
        "domain_data": [
            {"paper_id": "paper_1", "blocks": {"source": {}, "audit": {}}},
            {"paper_id": "paper_2", "blocks": {"source": {}, "audit": {}}},
        ],
        "raw_responses": [
            SimpleNamespace(response_payload={"match_result": {"match_status": "MATCHED"}}),
            SimpleNamespace(response_payload={"match_result": {"match_status": "NOT_FOUND"}}),
        ],
        "interrupted": True,
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.arxiv_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([partial_batch])
        with pytest.raises(FatalPipelineError) as exc:
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={},
            )

    assert exc.value.error_code == "MODULE_INTERRUPTED"
    assert paper_repo.bulk_patch_blocks.call_count == 1
    assert raw_repo.insert_responses.call_count == 1


def test_arxiv_workflow_returns_interrupted_when_shutdown_requested_before_page_load():
    runtime_config = MagicMock()
    runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
        "batch_size": 10,
        "limit": None,
        "matching": {},
    }
    runtime_config.resolve_api_policy.return_value = SimpleNamespace(
        retry=APIRetryConfig(),
        rate_limit=APIRateLimitConfig(),
    )

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    shutdown = ShutdownCoordinator()
    shutdown.request_shutdown("SIGINT")

    workflow = ArxivEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        shutdown=shutdown,
    )

    result = workflow.execute(job_id="job_1", run_id="run_1", config={})
    assert result["interrupted"] is True
    assert result["processed_count"] == 0
    assert result["shutdown_reason"] == "SIGINT"
    assert paper_repo.find_projection_page.call_count == 0


def test_arxiv_worker_interrupt_maps_to_cooperative_interrupt_when_shutdown_requested():
    runtime_config = MagicMock()
    runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
        "batch_size": 10,
        "limit": None,
        "matching": {},
    }
    runtime_config.resolve_api_policy.return_value = SimpleNamespace(
        retry=APIRetryConfig(),
        rate_limit=APIRateLimitConfig(),
    )

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = [
        [
            {"_id": 1, "paper_id": "paper_1", "core": {"title": "T1", "authors": []}},
            {"_id": 2, "paper_id": "paper_2", "core": {"title": "T2", "authors": []}},
        ],
        [],
    ]
    shutdown = ShutdownCoordinator()
    paper_repo.bulk_patch_blocks.side_effect = lambda *_args, **_kwargs: shutdown.request_shutdown(
        "SIGTERM"
    )

    workflow = ArxivEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        shutdown=shutdown,
    )
    partial_batch = {
        "domain_data": [
            {"paper_id": "paper_1", "blocks": {"source": {}, "audit": {}}},
        ],
        "raw_responses": [
            SimpleNamespace(response_payload={"match_result": {"match_status": "MATCHED"}}),
        ],
        "interrupted": True,
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.arxiv_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([partial_batch])
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    assert result["interrupted"] is True
    assert result["processed_count"] == 1
    assert result["shutdown_reason"] == "SIGTERM"


# ---------------------------------------------------------------------------
# Control-plane write tests (T-03)
# ---------------------------------------------------------------------------


class TestPatchControlPlane:
    """Unit tests for _patch_control_plane static method."""

    def test_patch_control_plane_success(self):
        result = ArxivEnrichmentWorkflow._patch_control_plane(
            paper_id="paper_1",
            status="success",
        )
        assert result == {"module_completion.arxiv_enrichment": True}

    def test_patch_control_plane_transient(self):
        result = ArxivEnrichmentWorkflow._patch_control_plane(
            paper_id="paper_1",
            status="transient",
            error_details={
                "error_code": "ARXIV_RATE_LIMIT",
                "message": "Too many requests",
                "attempt_count": 2,
            },
        )
        assert result["module_completion.arxiv_enrichment"] is False
        assert result["module_failures.arxiv_enrichment.error_type"] == "TRANSIENT"
        assert result["module_failures.arxiv_enrichment.error_code"] == "ARXIV_RATE_LIMIT"
        assert result["module_failures.arxiv_enrichment.message"] == "Too many requests"
        assert result["module_failures.arxiv_enrichment.attempt_count"] == 2
        assert "module_failures.arxiv_enrichment.failed_at" in result
        assert isinstance(result["module_failures.arxiv_enrichment.failed_at"], datetime)

    def test_patch_control_plane_terminal(self):
        result = ArxivEnrichmentWorkflow._patch_control_plane(
            paper_id="paper_1",
            status="terminal",
            error_details={
                "error_code": "MAPPER_VALIDATION",
                "message": "Invalid data",
                "attempt_count": 1,
            },
        )
        assert result["module_completion.arxiv_enrichment"] is True
        assert result["module_failures.arxiv_enrichment.error_type"] == "TERMINAL"
        assert result["module_failures.arxiv_enrichment.error_code"] == "MAPPER_VALIDATION"
        assert result["module_failures.arxiv_enrichment.message"] == "Invalid data"
        assert result["module_failures.arxiv_enrichment.attempt_count"] == 1
        assert "module_failures.arxiv_enrichment.failed_at" in result
        assert isinstance(result["module_failures.arxiv_enrichment.failed_at"], datetime)

    def test_patch_control_plane_terminal_missing_error_details_defaults(self):
        """Verify sensible defaults when error_details is None for terminal."""
        result = ArxivEnrichmentWorkflow._patch_control_plane(
            paper_id="paper_1",
            status="terminal",
        )
        assert result["module_completion.arxiv_enrichment"] is True
        assert result["module_failures.arxiv_enrichment.error_type"] == "TERMINAL"
        assert result["module_failures.arxiv_enrichment.error_code"] == "UNKNOWN"
        assert result["module_failures.arxiv_enrichment.attempt_count"] == 1

    def test_patch_control_plane_dot_notation_keys_only(self):
        """Verify NO nested dicts — only dot-notation keys. See §6.3.5."""
        result = ArxivEnrichmentWorkflow._patch_control_plane(
            paper_id="paper_1",
            status="success",
        )
        for key in result:
            assert "." in key, f"Key '{key}' is not dot-notation!"


class TestModuleCompletionWrites:
    """Integration tests for control-plane writes during execute()."""

    def test_module_completion_written_on_success(self):
        """Processed papers should have module_completion.arxiv_enrichment=True."""
        runtime_config = MagicMock()
        runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
            "batch_size": 50,
            "limit": None,
            "matching": {},
        }
        runtime_config.resolve_api_policy.return_value = SimpleNamespace(
            retry=APIRetryConfig(),
            rate_limit=APIRateLimitConfig(),
        )
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        paper_repo.find_projection_page.side_effect = [
            [
                {"_id": 1, "paper_id": "paper_1", "core": {"title": "T1", "authors": []}},
                {"_id": 2, "paper_id": "paper_2", "core": {"title": "T2", "authors": []}},
            ],
            [],
        ]
        workflow = ArxivEnrichmentWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
        )
        batch = {
            "domain_data": [
                {"paper_id": "paper_1", "blocks": {"source": {}, "audit": {}}},
                {"paper_id": "paper_2", "blocks": {"source": {}, "audit": {}}},
            ],
            "raw_responses": [
                SimpleNamespace(response_payload={"match_result": {"match_status": "MATCHED"}}),
                SimpleNamespace(response_payload={"match_result": {"match_status": "NOT_FOUND"}}),
            ],
        }

        with patch(
            "skg_pipeline.app.workflows.stage2_secondary.arxiv_flow.worker.process_batch"
        ) as mock_process_batch:
            mock_process_batch.return_value = iter([batch])
            workflow.execute(job_id="job_1", run_id="run_1", config={"batch_size": 10})

        patched_payload: list[dict[str, Any]] = paper_repo.bulk_patch_blocks.call_args[0][0]
        for item in patched_payload:
            gov = item["blocks"].get("governance", {})
            assert gov.get("module_completion.arxiv_enrichment") is True

    def test_module_failures_written_on_error(self):
        """Error papers should have module_failures populated."""
        runtime_config = MagicMock()
        runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
            "batch_size": 50,
            "limit": None,
            "matching": {},
        }
        runtime_config.resolve_api_policy.return_value = SimpleNamespace(
            retry=APIRetryConfig(),
            rate_limit=APIRateLimitConfig(),
        )
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        paper_repo.find_projection_page.side_effect = [
            [
                {
                    "_id": 1,
                    "paper_id": "paper_1",
                    "core": {"title": "T1", "authors": []},
                },
            ],
            [],
        ]
        workflow = ArxivEnrichmentWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
        )
        batch = {
            "domain_data": [],
            "raw_responses": [],
            "errors": [
                {
                    "paper_id": "paper_1",
                    "error": ValueError("Mapper input invalid"),
                    "error_code": "MAPPER_VALIDATION",
                    "match_status": "ERROR",
                },
            ],
        }

        with patch(
            "skg_pipeline.app.workflows.stage2_secondary.arxiv_flow.worker.process_batch"
        ) as mock_process_batch:
            mock_process_batch.return_value = iter([batch])
            workflow.execute(job_id="job_1", run_id="run_1", config={"batch_size": 10})

        patched_payload: list[dict[str, Any]] = paper_repo.bulk_patch_blocks.call_args[0][0]
        # Should have exactly one entry (the error governance patch)
        assert len(patched_payload) == 1
        item = patched_payload[0]
        assert item["paper_id"] == "paper_1"
        gov = item["blocks"].get("governance", {})
        # MAPPER_VALIDATION is TERMINAL
        assert gov.get("module_completion.arxiv_enrichment") is True
        assert gov.get("module_failures.arxiv_enrichment.error_type") == "TERMINAL"
        assert gov.get("module_failures.arxiv_enrichment.error_code") == "MAPPER_VALIDATION"
        assert gov.get("module_failures.arxiv_enrichment.attempt_count") == 1

    def test_errors_counted_as_failed_not_processed(self):
        """Error papers should increment failed_count, NOT processed_count."""
        runtime_config = MagicMock()
        runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
            "batch_size": 50,
            "limit": None,
            "matching": {},
        }
        runtime_config.resolve_api_policy.return_value = SimpleNamespace(
            retry=APIRetryConfig(),
            rate_limit=APIRateLimitConfig(),
        )
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        paper_repo.find_projection_page.side_effect = [
            [
                {
                    "_id": 1,
                    "paper_id": "paper_1",
                    "core": {"title": "T1", "authors": []},
                },
            ],
            [],
        ]
        workflow = ArxivEnrichmentWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
        )
        batch = {
            "domain_data": [],
            "raw_responses": [],
            "errors": [
                {
                    "paper_id": "paper_1",
                    "error": ValueError("Bad data"),
                    "error_code": "MAPPER_VALIDATION",
                },
            ],
        }

        with patch(
            "skg_pipeline.app.workflows.stage2_secondary.arxiv_flow.worker.process_batch"
        ) as mock_process_batch:
            mock_process_batch.return_value = iter([batch])
            result = workflow.execute(job_id="job_1", run_id="run_1", config={"batch_size": 10})

        assert result["processed_count"] == 0
        assert result["failed_count"] == 1

    def test_mixed_success_and_errors_counted_correctly(self):
        """Batch with mixed success/errors should count each correctly."""
        runtime_config = MagicMock()
        runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
            "batch_size": 50,
            "limit": None,
            "matching": {},
        }
        runtime_config.resolve_api_policy.return_value = SimpleNamespace(
            retry=APIRetryConfig(),
            rate_limit=APIRateLimitConfig(),
        )
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        paper_repo.find_projection_page.side_effect = [
            [
                {"_id": 1, "paper_id": "paper_1", "core": {"title": "T1", "authors": []}},
                {"_id": 2, "paper_id": "paper_2", "core": {"title": "T2", "authors": []}},
            ],
            [],
        ]
        workflow = ArxivEnrichmentWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
        )
        batch = {
            "domain_data": [
                {"paper_id": "paper_1", "blocks": {"source": {}, "audit": {}}},
            ],
            "raw_responses": [
                SimpleNamespace(response_payload={"match_result": {"match_status": "MATCHED"}}),
            ],
            "errors": [
                {
                    "paper_id": "paper_2",
                    "error": ValueError("Bad data"),
                    "error_code": "RAW_RESPONSE_VALIDATION",
                },
            ],
        }

        with patch(
            "skg_pipeline.app.workflows.stage2_secondary.arxiv_flow.worker.process_batch"
        ) as mock_process_batch:
            mock_process_batch.return_value = iter([batch])
            result = workflow.execute(job_id="job_1", run_id="run_1", config={"batch_size": 10})

        assert result["processed_count"] == 1
        assert result["failed_count"] == 1


# ---------------------------------------------------------------------------
# Error classification tests (T-04)
# ---------------------------------------------------------------------------


class TestClassifyError:
    """Unit tests for _classify_error error taxonomy (§6.4.4)."""

    # --- TRANSIENT group ---

    def test_httpx_timeout_is_transient(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            httpx.TimeoutException("timeout"),
            attempt_count=1,
        ) == FailureType.TRANSIENT

    def test_httpx_connect_error_is_transient(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            httpx.ConnectError("connection refused"),
            attempt_count=1,
        ) == FailureType.TRANSIENT

    def test_httpx_network_error_is_transient(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            httpx.NetworkError("network unreachable"),
            attempt_count=1,
        ) == FailureType.TRANSIENT

    def test_connection_error_is_transient(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            ConnectionError("connection reset"),
            attempt_count=1,
        ) == FailureType.TRANSIENT

    def test_http_429_is_transient(self):
        """HTTP 429 Too Many Requests should be TRANSIENT."""
        exc = SimpleNamespace(status=429)
        assert ArxivEnrichmentWorkflow._classify_error(
            exc,
            attempt_count=1,
        ) == FailureType.TRANSIENT

    def test_http_500_is_transient(self):
        """HTTP 500 series should be TRANSIENT."""
        exc = SimpleNamespace(status=503)
        assert ArxivEnrichmentWorkflow._classify_error(
            exc,
            attempt_count=1,
        ) == FailureType.TRANSIENT

    def test_http_400_is_terminal(self):
        """HTTP 4xx (except 429) should be TERMINAL."""
        exc = SimpleNamespace(status=400)
        assert ArxivEnrichmentWorkflow._classify_error(
            exc,
            attempt_count=1,
        ) == FailureType.TERMINAL

    def test_http_404_is_terminal(self):
        """HTTP 404 should be TERMINAL."""
        exc = SimpleNamespace(status=404)
        assert ArxivEnrichmentWorkflow._classify_error(
            exc,
            attempt_count=1,
        ) == FailureType.TERMINAL

    def test_pymongo_connection_failure_is_transient(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            pymongo.errors.ConnectionFailure("mongo down"),
            attempt_count=1,
        ) == FailureType.TRANSIENT

    def test_arxiv_rate_limit_exceeded_is_transient(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            ArxivRateLimitExceededError("max 429 pauses exceeded"),
            attempt_count=1,
        ) == FailureType.TRANSIENT

    def test_keyboard_interrupt_is_transient(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            KeyboardInterrupt(),
            attempt_count=1,
        ) == FailureType.TRANSIENT

    # --- TERMINAL group ---

    def test_pydantic_validation_error_is_terminal(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            pydantic.ValidationError.from_exception_data("test", []),
            attempt_count=1,
        ) == FailureType.TERMINAL

    def test_key_error_is_terminal(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            KeyError("missing_key"),
            attempt_count=1,
        ) == FailureType.TERMINAL

    def test_type_error_is_terminal(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            TypeError("unsupported operand"),
            attempt_count=1,
        ) == FailureType.TERMINAL

    def test_value_error_is_terminal(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            ValueError("bad value"),
            attempt_count=1,
        ) == FailureType.TERMINAL

    def test_pymongo_operation_failure_is_terminal(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            pymongo.errors.OperationFailure("unauthorized"),
            attempt_count=1,
        ) == FailureType.TERMINAL

    def test_pymongo_bulk_write_error_is_terminal(self):
        assert ArxivEnrichmentWorkflow._classify_error(
            pymongo.errors.BulkWriteError({"writeErrors": [], "nInserted": 0}),
            attempt_count=1,
        ) == FailureType.TERMINAL

    # --- Fail-safe default ---

    def test_unknown_exception_is_terminal(self):
        """Any unrecognized exception type should default to TERMINAL."""
        assert ArxivEnrichmentWorkflow._classify_error(
            RuntimeError("something unexpected"),
            attempt_count=1,
        ) == FailureType.TERMINAL

    # --- Escalation gate ---

    def test_escalation_gate_trumps_transient_at_max_retries(self):
        """Timeout at attempt_count == max_paper_retries should be TERMINAL."""
        assert ArxivEnrichmentWorkflow._classify_error(
            httpx.TimeoutException("timeout"),
            attempt_count=3,
            max_paper_retries=3,
        ) == FailureType.TERMINAL

    def test_escalation_gate_trumps_transient_beyond_max_retries(self):
        """Timeout at attempt_count > max_paper_retries should be TERMINAL."""
        assert ArxivEnrichmentWorkflow._classify_error(
            httpx.TimeoutException("timeout"),
            attempt_count=4,
            max_paper_retries=3,
        ) == FailureType.TERMINAL

    def test_escalation_gate_trumps_terminal_at_max_retries(self):
        """ValueError at attempt_count == max_paper_retries should be TERMINAL."""
        assert ArxivEnrichmentWorkflow._classify_error(
            ValueError("bad value"),
            attempt_count=3,
            max_paper_retries=3,
        ) == FailureType.TERMINAL

    def test_escalation_gate_below_threshold_still_classifies(self):
        """Below threshold should still classify by exception type."""
        assert ArxivEnrichmentWorkflow._classify_error(
            ValueError("bad value"),
            attempt_count=2,
            max_paper_retries=5,
        ) == FailureType.TERMINAL


# ---------------------------------------------------------------------------
# Dot-notation governance tests (T-05)
# ---------------------------------------------------------------------------


def test_dot_notation_preserves_other_module_keys():
    """Verify arxiv_enrichment writes use dot-notation, not nested dicts.

    When arxiv_enrichment writes module_completion.arxiv_enrichment = True,
    pre-existing module_completion keys (e.g., cso_enrichment) must be preserved.
    This requires dot-notation keys, NOT nested dicts per §6.3.5.
    """
    runtime_config = MagicMock()
    runtime_config.stages.enrich.arxiv_enrichment.model_dump.return_value = {
        "batch_size": 50,
        "limit": None,
        "matching": {},
    }
    runtime_config.resolve_api_policy.return_value = SimpleNamespace(
        retry=APIRetryConfig(),
        rate_limit=APIRateLimitConfig(),
    )

    paper_repo = MagicMock()
    raw_repo = MagicMock()
    # Simulate a paper that already has cso_enrichment completed
    paper_repo.find_projection_page.side_effect = [
        [{
            "_id": 1,
            "paper_id": "paper_1",
            "core": {"title": "T1", "authors": []},
            "source": {"raw_references": {}},
            "governance": {
                "module_completion": {"cso_enrichment": True},  # pre-existing
            },
        }],
        [],
    ]

    workflow = ArxivEnrichmentWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )
    batch = {
        "domain_data": [
            {"paper_id": "paper_1", "blocks": {"source": {}, "audit": {}}},
        ],
        "raw_responses": [
            SimpleNamespace(response_payload={"match_result": {"match_status": "MATCHED"}}),
        ],
    }

    with patch(
        "skg_pipeline.app.workflows.stage2_secondary.arxiv_flow.worker.process_batch"
    ) as mock_process_batch:
        mock_process_batch.return_value = iter([batch])
        workflow.execute(job_id="job_1", run_id="run_1", config={})

    # Verify: bulk_patch_blocks was called
    assert paper_repo.bulk_patch_blocks.call_count >= 1

    # Check governance block structure — must use dot-notation, not nested dicts
    call_args = paper_repo.bulk_patch_blocks.call_args_list
    all_governance_patches = []
    for call in call_args:
        payload = call[0][0]  # first positional arg
        if isinstance(payload, list):
            for item in payload:
                blocks = item.get("blocks", {})
                governance = blocks.get("governance", {})
                if isinstance(governance, dict) and "module_completion.arxiv_enrichment" in governance:
                    all_governance_patches.append(governance)

    assert len(all_governance_patches) >= 1, (
        "No governance patches found with module_completion.arxiv_enrichment"
    )

    # Verify dot-notation: check for "module_completion" as a TOP-LEVEL key
    # (which would wipe others)
    for gov_patch in all_governance_patches:
        assert "module_completion" not in gov_patch or not isinstance(gov_patch.get("module_completion"), dict), (
            "Nested dict 'module_completion' would WIPE other module entries! "
            "Use dot-notation."
        )

    # Verify dot-notation keys exist
    assert all_governance_patches[0].get("module_completion.arxiv_enrichment") is True
