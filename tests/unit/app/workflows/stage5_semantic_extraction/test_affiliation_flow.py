"""Tests for the affiliation extraction workflow (AFF-18 PESSM control plane)."""

from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow import (
    AffiliationExtractionWorkflow,
    _classify_error,
)
from skg_pipeline.infrastructure.base_clients.llm.errors import (
    LlmApiError,
    LlmConfigError,
    LlmConnectionError,
    LlmContextExceededError,
    LlmModelNotFoundError,
    LlmParameterConflictError,
    LlmResponseParseError,
    LlmTimeoutError,
    LlmRateLimitError,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.errors import (
    AffiliationExtractionFailedError,
    ContractMappingError,
    MissingPage1MarkdownError,
    NormalizationError,
    PromptRenderingError,
    StorageDownloadError,
)


def _make_runtime_config() -> MagicMock:
    runtime_config = MagicMock()
    runtime_config.stages.semantic.affiliation_extraction.model_dump.return_value = {
        "enabled": True,
        "model_name": "qwen3.6-27b",
        "max_retries": 1,
        "use_guided_decoding": False,
        "enable_thinking": False,
        "batch_size": 100,
        "workers": 1,
        "concurrency_batch_size": 25,
    }
    return runtime_config


# =========================================================================
# _classify_error() unit tests
# =========================================================================


class TestClassifyError:
    """Direct tests for _classify_error() — covers all branches."""

    # --- LlmTimeoutError: TRANSIENT with auto-upgrade ---

    def test_transient_timeout_first_attempt(self):
        error_type, attempt, code = _classify_error(LlmTimeoutError())
        assert error_type == "TRANSIENT"
        assert attempt == 1
        assert code == "LLM_TIMEOUT"

    def test_transient_timeout_prior_failure(self):
        existing = {"attempt_count": 1}
        error_type, attempt, code = _classify_error(
            LlmTimeoutError(), existing_failure=existing, max_attempts=3,
        )
        assert error_type == "TRANSIENT"
        assert attempt == 2

    def test_terminal_timeout_auto_upgrade(self):
        existing = {"attempt_count": 3}
        error_type, attempt, code = _classify_error(
            LlmTimeoutError(), existing_failure=existing, max_attempts=3,
        )
        assert error_type == "TERMINAL"
        assert attempt == 4

    # --- TERMINAL infra exceptions ---

    def test_terminal_context_exceeded(self):
        err = LlmContextExceededError(model="test-model")
        error_type, attempt, code = _classify_error(err)
        assert error_type == "TERMINAL"
        assert attempt == 1
        assert code == "CONTEXT_EXCEEDED"

    def test_terminal_model_not_found(self):
        err = LlmModelNotFoundError(model="nonexistent")
        error_type, _, _ = _classify_error(err)
        assert error_type == "TERMINAL"

    def test_terminal_param_conflict(self):
        err = LlmParameterConflictError()
        error_type, _, _ = _classify_error(err)
        assert error_type == "TERMINAL"

    def test_terminal_config_error(self):
        err = LlmConfigError("bad config")
        error_type, _, _ = _classify_error(err)
        assert error_type == "TERMINAL"

    # --- TERMINAL module exceptions ---

    def test_terminal_missing_markdown(self):
        err = MissingPage1MarkdownError("no p1")
        error_type, attempt, code = _classify_error(err)
        assert error_type == "TERMINAL"
        assert attempt == 1
        assert code == "MISSING_MARKDOWN"

    def test_terminal_prompt_rendering(self):
        err = PromptRenderingError("bad template")
        error_type, _, _ = _classify_error(err)
        assert error_type == "TERMINAL"

    def test_terminal_contract_mapping(self):
        err = ContractMappingError("mapping failed")
        error_type, _, _ = _classify_error(err)
        assert error_type == "TERMINAL"

    # --- AffiliationExtractionFailedError: context-dependent ---

    def test_affiliation_failed_transient_below_max(self):
        err = AffiliationExtractionFailedError("failed", retry_count=1)
        error_type, attempt, code = _classify_error(err, max_attempts=3)
        assert error_type == "TRANSIENT"
        assert attempt == 1
        assert code == "EXTRACTION_FAILED"

    def test_affiliation_failed_terminal_at_max_retry(self):
        err = AffiliationExtractionFailedError("exhausted", retry_count=3)
        error_type, _, _ = _classify_error(err, max_attempts=3)
        assert error_type == "TERMINAL"

    def test_affiliation_failed_terminal_at_max_attempt(self):
        err = AffiliationExtractionFailedError("exhausted", retry_count=1)
        existing = {"attempt_count": 3}
        error_type, _, _ = _classify_error(err, existing_failure=existing, max_attempts=3)
        assert error_type == "TERMINAL"

    # --- NormalizationError: always TRANSIENT, never upgrades ---

    def test_normalization_always_transient(self):
        err = NormalizationError("normalization hiccup")
        existing = {"attempt_count": 10}
        # Even with attempt_count way above max_attempts, stays TRANSIENT
        error_type, attempt, code = _classify_error(
            err, existing_failure=existing, max_attempts=3,
        )
        assert error_type == "TRANSIENT"
        assert attempt == 11
        assert code == "NORMALIZATION_FAILED"

    # --- StorageDownloadError: error_code-specific rules ---

    def test_storage_file_not_found_terminal(self):
        err = StorageDownloadError(uri="gdrive://x", error_code="STORAGE_FILE_NOT_FOUND")
        error_type, _, code = _classify_error(err)
        assert error_type == "TERMINAL"
        assert code == "STORAGE_FILE_NOT_FOUND"

    def test_storage_permission_denied_terminal(self):
        err = StorageDownloadError(uri="gdrive://x", error_code="STORAGE_PERMISSION_DENIED")
        error_type, _, code = _classify_error(err)
        assert error_type == "TERMINAL"
        assert code == "STORAGE_PERMISSION_DENIED"

    def test_storage_download_default_transient(self):
        err = StorageDownloadError(uri="gdrive://x")
        error_type, attempt, code = _classify_error(err, max_attempts=3)
        assert error_type == "TRANSIENT"
        assert attempt == 1
        assert code == "STORAGE_DOWNLOAD_FAILED"

    def test_storage_download_auto_upgrade(self):
        existing = {"attempt_count": 3}
        err = StorageDownloadError(uri="gdrive://x")
        error_type, attempt, _ = _classify_error(
            err, existing_failure=existing, max_attempts=3,
        )
        assert error_type == "TERMINAL"
        assert attempt == 4

    # --- LlmApiError: status-code-dependent ---

    def test_llm_api_429_transient(self):
        err = LlmApiError(429)
        error_type, attempt, code = _classify_error(err, max_attempts=3)
        assert error_type == "TRANSIENT"
        assert attempt == 1
        assert code == "LLM_API_ERROR"

    def test_llm_api_500_transient(self):
        err = LlmApiError(500)
        error_type, _, _ = _classify_error(err, max_attempts=3)
        assert error_type == "TRANSIENT"

    def test_llm_api_503_transient(self):
        err = LlmApiError(503)
        error_type, _, _ = _classify_error(err, max_attempts=3)
        assert error_type == "TRANSIENT"

    def test_llm_api_429_auto_upgrade(self):
        existing = {"attempt_count": 3}
        err = LlmApiError(429)
        error_type, attempt, _ = _classify_error(
            err, existing_failure=existing, max_attempts=3,
        )
        assert error_type == "TERMINAL"
        assert attempt == 4

    def test_llm_api_401_terminal(self):
        err = LlmApiError(401)
        error_type, _, code = _classify_error(err)
        assert error_type == "TERMINAL"
        assert code == "LLM_HTTP_401"

    def test_llm_api_403_terminal(self):
        err = LlmApiError(403)
        error_type, _, code = _classify_error(err)
        assert error_type == "TERMINAL"
        assert code == "LLM_HTTP_403"

    def test_llm_api_404_terminal(self):
        err = LlmApiError(404)
        error_type, _, code = _classify_error(err)
        assert error_type == "TERMINAL"
        assert code == "LLM_HTTP_404"

    # --- LlmResponseParseError: TRANSIENT with auto-upgrade ---

    def test_response_parse_transient(self):
        err = LlmResponseParseError("garbled")
        error_type, attempt, code = _classify_error(err, max_attempts=3)
        assert error_type == "TRANSIENT"
        assert attempt == 1
        assert code == "LLM_RESPONSE_CORRUPTED"

    def test_response_parse_auto_upgrade(self):
        existing = {"attempt_count": 3}
        err = LlmResponseParseError("garbled")
        error_type, attempt, code = _classify_error(
            err, existing_failure=existing, max_attempts=3,
        )
        assert error_type == "TERMINAL"
        assert attempt == 4
        assert code == "LLM_RESPONSE_CORRUPTED"

    # --- Pydantic ValidationError: TERMINAL ---

    def test_validation_error_terminal(self):
        try:
            # Trigger a Pydantic validation error
            from pydantic import BaseModel

            class _Tiny(BaseModel):
                x: int

            _Tiny(x="not_an_int")  # type: ignore[arg-type]
        except ValidationError as e:
            error_type, attempt, code = _classify_error(e)
            assert error_type == "TERMINAL"
            assert attempt == 1
            assert code == "CONTRACT_VALIDATION_FAILED"

    # --- LlmConnectionError: TRANSIENT with auto-upgrade ---

    def test_connection_error_transient(self):
        err = LlmConnectionError()
        error_type, _, _ = _classify_error(err, max_attempts=3)
        assert error_type == "TRANSIENT"

    def test_connection_error_auto_upgrade(self):
        existing = {"attempt_count": 3}
        err = LlmConnectionError()
        error_type, _, _ = _classify_error(err, existing_failure=existing, max_attempts=3)
        assert error_type == "TERMINAL"

    # --- LlmRateLimitError: TRANSIENT with auto-upgrade ---

    def test_rate_limit_transient(self):
        err = LlmRateLimitError()
        error_type, _, _ = _classify_error(err, max_attempts=3)
        assert error_type == "TRANSIENT"

    def test_rate_limit_auto_upgrade(self):
        existing = {"attempt_count": 3}
        err = LlmRateLimitError()
        error_type, _, _ = _classify_error(err, existing_failure=existing, max_attempts=3)
        assert error_type == "TERMINAL"

    # --- Unknown exception: conservative TERMINAL ---

    def test_unknown_exception_terminal(self):
        err = RuntimeError("something unexpected")
        error_type, attempt, code = _classify_error(err)
        assert error_type == "TERMINAL"
        assert attempt == 1
        # CamelCase → UPPER_SNAKE
        assert code == "RUNTIME_ERROR"

    def test_unknown_exception_with_prior(self):
        existing = {"attempt_count": 2}
        err = ValueError("bad value")
        error_type, attempt, _ = _classify_error(err, existing_failure=existing)
        assert error_type == "TERMINAL"
        assert attempt == 3


# =========================================================================
# Workflow integration — PESSM control plane
# =========================================================================


def test_affiliation_workflow_query_projection_and_persistence():
    """Happy path: success sets module_completion=True, no module_failures."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()

    p1_uri = "gdrive://folder/markdowns/p1.md"
    actual_markdown = "# p1 markdown content"
    storage.download_by_uri.return_value = actual_markdown.encode("utf-8")

    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_1",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": p1_uri}}}},
            "affiliations": {"extracted_affiliations": {}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.extract.return_value = (
            {
                "extraction_audit": {"confidence": "High", "audit_notes": None},
                "extracted_affiliations": {
                    "1": {"raw_string": "A University", "parsed": {"institution": "A University"}}
                },
                "extracted_authors": [
                    {
                        "name": "John Doe",
                        "email": None,
                        "affiliation_id_refs": ["1"],
                    }
                ],
            },
            {
                "model": "qwen3.6-27b",
                "validation_passed": True,
                "retry_count": 0,
            },
        )

        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    find_call = paper_repo.find_projections.call_args.kwargs
    assert find_call["query_filter"] == {
        "audit.job_id": "job_1",
        "artifacts.markdown": {"$exists": True},
        "governance.module_completion.affiliation_extraction": {"$ne": True},
        "governance.module_failures.affiliation_extraction.error_type": {"$ne": "TERMINAL"},
    }
    assert find_call["fields"] == [
        "paper_id",
        "artifacts.markdown.metadata.parsed_parts.p1",
        "affiliations.extracted_affiliations",
        "governance.module_completion.affiliation_extraction",
        "governance.module_failures.affiliation_extraction",
    ]
    assert find_call["batch_size"] == 100

    # Verify storage.download_by_uri was called with the correct URI
    storage.download_by_uri.assert_called_once_with(uri=p1_uri)
    # Verify worker received decoded markdown content, not the URI
    mock_worker.extract.assert_called_once_with(
        actual_markdown, paper_id="paper_1", run_id="run_1", attempt_count=0
    )
    raw_repo.insert_responses.assert_called_once()
    paper_repo.bulk_patch_blocks.assert_called_once()

    raw_doc = raw_repo.insert_responses.call_args.args[0][0]
    assert raw_doc.source_type == "llm"
    assert raw_doc.source_name == "qwen3.6-27b"
    assert raw_doc.is_success is True

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["paper_id"] == "paper_1"
    assert (
        patch_payload["blocks"]["affiliations.raw_references.affiliation_extraction"]
        == raw_doc.response_id
    )
    assert "affiliations.extraction_audit" in patch_payload["blocks"]
    assert "affiliations.extracted_affiliations" in patch_payload["blocks"]
    assert "affiliations.extracted_authors" in patch_payload["blocks"]

    # === PESSM assertions: OK outcome ===
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is True
    # No module_failures set for success
    assert "governance.module_failures.affiliation_extraction.error_type" not in patch_payload["blocks"]

    assert result["processed_count"] == 1
    assert result["failed_count"] == 0


@pytest.mark.parametrize("execution_mode", ["run", "continue"])
def test_affiliation_query_filter_run_and_continue(execution_mode):
    query = AffiliationExtractionWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=ExecutionMode(execution_mode),
    )
    assert query == {
        "audit.job_id": "job_1",
        "artifacts.markdown": {"$exists": True},
        "governance.module_completion.affiliation_extraction": {"$ne": True},
        "governance.module_failures.affiliation_extraction.error_type": {"$ne": "TERMINAL"},
    }


def test_affiliation_query_filter_reprocess():
    query = AffiliationExtractionWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=ExecutionMode.REPROCESS,
    )
    assert query == {
        "audit.job_id": "job_1",
        "artifacts.markdown": {"$exists": True},
    }


def test_affiliation_workflow_uses_explicit_mode_from_effective_config():
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    paper_repo.find_projections.return_value = []

    workflow = AffiliationExtractionWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        llm=llm,
        storage=storage,
    )
    workflow.execute(
        job_id="job_1",
        run_id="run_1",
        config={"execution_mode": "reprocess"},
    )

    find_call = paper_repo.find_projections.call_args.kwargs
    assert find_call["query_filter"] == {
        "audit.job_id": "job_1",
        "artifacts.markdown": {"$exists": True},
    }


def test_affiliation_workflow_missing_p1_marks_failure_and_skips_worker():
    """Missing p1 markdown → TERMINAL with module_completion=True."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_missing_p1",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {}}}},
            "affiliations": {"extracted_affiliations": {}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    # Worker and storage should NOT be called for missing p1
    mock_worker_cls.return_value.extract.assert_not_called()
    storage.download_by_uri.assert_not_called()
    raw_repo.insert_responses.assert_called_once()
    paper_repo.bulk_patch_blocks.assert_called_once()

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    # === PESSM assertions: missing p1 → TERMINAL ===
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is True
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_type"]
        == "TERMINAL"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_code"]
        == "MISSING_MARKDOWN"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.attempt_count"]
        == 1
    )

    assert result["processed_count"] == 0
    assert result["failed_count"] == 1


def test_affiliation_workflow_parallel_batches_persist_all_results():
    runtime_config = _make_runtime_config()
    runtime_config.stages.semantic.affiliation_extraction.model_dump.return_value.update(
        {"workers": 2, "concurrency_batch_size": 2}
    )
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()

    p1_uri_1 = "gdrive://folder/markdowns/p1_1.md"
    p1_uri_2 = "gdrive://folder/markdowns/p1_2.md"
    p1_uri_3 = "gdrive://folder/markdowns/p1_3.md"
    actual_content_1 = "# p1 markdown 1"
    actual_content_2 = "# p1 markdown 2"
    actual_content_3 = "# p1 markdown 3"

    def _download_by_uri(*, uri: str) -> bytes:
        mapping = {
            p1_uri_1: actual_content_1.encode("utf-8"),
            p1_uri_2: actual_content_2.encode("utf-8"),
            p1_uri_3: actual_content_3.encode("utf-8"),
        }
        return mapping[uri]

    storage.download_by_uri.side_effect = _download_by_uri

    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_1",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": p1_uri_1}}}},
            "affiliations": {"extracted_affiliations": {}},
        },
        {
            "paper_id": "paper_2",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": p1_uri_2}}}},
            "affiliations": {"extracted_affiliations": {}},
        },
        {
            "paper_id": "paper_3",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": p1_uri_3}}}},
            "affiliations": {"extracted_affiliations": {}},
        },
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value

        def _extract(markdown_text, *, paper_id, run_id="", attempt_count=0):
            return (
                {
                    "extraction_audit": {"confidence": "High", "audit_notes": None},
                    "extracted_affiliations": {
                        "1": {"raw_string": f"{paper_id} affiliation", "parsed": {"institution": paper_id}}
                    },
                    "extracted_authors": [{"name": paper_id, "email": None, "affiliation_id_refs": ["1"]}],
                },
                {"model": "qwen3.6-27b", "validation_passed": True, "retry_count": 0},
            )

        mock_worker.extract.side_effect = _extract

        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    assert result["processed_count"] == 3
    assert result["failed_count"] == 0
    assert raw_repo.insert_responses.call_count == 2
    assert paper_repo.bulk_patch_blocks.call_count == 2

    raw_docs_count = sum(len(call.args[0]) for call in raw_repo.insert_responses.call_args_list)
    patches_count = sum(len(call.args[0]) for call in paper_repo.bulk_patch_blocks.call_args_list)
    assert raw_docs_count == 3
    assert patches_count == 3

    # Verify module_completion=True on all 3 patches
    for call in paper_repo.bulk_patch_blocks.call_args_list:
        for patch_item in call.args[0]:
            assert patch_item["blocks"]["governance.module_completion.affiliation_extraction"] is True


def test_affiliation_workflow_parallel_counts_failures_without_blocking_successes():
    runtime_config = _make_runtime_config()
    runtime_config.stages.semantic.affiliation_extraction.model_dump.return_value.update(
        {"workers": 2, "concurrency_batch_size": 2}
    )
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    storage.download_by_uri.return_value = b"# good markdown"
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_ok",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/markdowns/p1_ok.md"}}}},
            "affiliations": {"extracted_affiliations": {}},
        },
        {
            "paper_id": "paper_missing",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {}}}},
            "affiliations": {"extracted_affiliations": {}},
        },
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.extract.return_value = (
            {
                "extraction_audit": {"confidence": "High", "audit_notes": None},
                "extracted_affiliations": {"1": {"raw_string": "ok", "parsed": {"institution": "ok"}}},
                "extracted_authors": [{"name": "ok", "email": None, "affiliation_id_refs": ["1"]}],
            },
            {"model": "qwen3.6-27b", "validation_passed": True, "retry_count": 0},
        )
        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    assert result["processed_count"] == 1
    assert result["failed_count"] == 1
    assert raw_repo.insert_responses.call_count == 1
    assert paper_repo.bulk_patch_blocks.call_count == 1


# =========================================================================
# PESSM-specific integration tests
# =========================================================================


def test_affiliation_workflow_transient_error_sets_module_failures():
    """Worker raises TRANSIENT exception → module_completion=False + failures."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    storage.download_by_uri.return_value = b"# markdown content"
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_transient",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/markdowns/p1.md"}}}},
            "affiliations": {"extracted_affiliations": {}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        # Simulate a TRANSIENT infrastructure error
        mock_worker.extract.side_effect = LlmTimeoutError()

        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    assert result["processed_count"] == 0
    assert result["failed_count"] == 1

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is False
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_type"]
        == "TRANSIENT"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_code"]
        == "LLM_TIMEOUT"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.attempt_count"]
        == 1
    )


def test_affiliation_workflow_terminal_error_sets_module_completion():
    """Worker raises TERMINAL exception → module_completion=True + failures."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    storage.download_by_uri.return_value = b"# markdown content"
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_terminal",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/markdowns/p1.md"}}}},
            "affiliations": {"extracted_affiliations": {}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        # Simulate a TERMINAL infrastructure error
        mock_worker.extract.side_effect = LlmContextExceededError(model="test-model")

        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    assert result["processed_count"] == 0
    assert result["failed_count"] == 1

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is True
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_type"]
        == "TERMINAL"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_code"]
        == "CONTEXT_EXCEEDED"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.attempt_count"]
        == 1
    )


def test_affiliation_workflow_auto_upgrade_to_terminal():
    """TRANSIENT at attempt 3 → TERMINAL via auto-upgrade."""
    runtime_config = _make_runtime_config()
    runtime_config.stages.semantic.affiliation_extraction.model_dump.return_value.update(
        {"max_attempts": 3}
    )
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    storage.download_by_uri.return_value = b"# markdown content"

    # Paper has prior failures at attempt 3 — next attempt (4) exceeds max_attempts
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_upgrade",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/markdowns/p1.md"}}}},
            "affiliations": {"extracted_affiliations": {}},
            "governance": {
                "module_completion": {"affiliation_extraction": False},
                "module_failures": {
                    "affiliation_extraction": {
                        "error_type": "TRANSIENT",
                        "error_code": "LLM_TIMEOUT",
                        "attempt_count": 3,
                    }
                },
            },
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.extract.side_effect = LlmTimeoutError()

        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    assert result["processed_count"] == 0
    assert result["failed_count"] == 1

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    # Auto-upgrade: TRANSIENT → TERMINAL (attempt 4 >= max_attempts 3)
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is True
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_type"]
        == "TERMINAL"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.attempt_count"]
        == 4
    )


def test_affiliation_workflow_storage_file_not_found_terminal():
    """StorageDownloadError with STORAGE_FILE_NOT_FOUND is immediately TERMINAL."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    p1_uri = "gdrive://folder/markdowns/missing.md"
    storage.download_by_uri.side_effect = RuntimeError("File not found: 404")
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_storage",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": p1_uri}}}},
            "affiliations": {"extracted_affiliations": {}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value

        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    # Worker should NOT be called — storage download failed before worker
    mock_worker.extract.assert_not_called()
    assert result["failed_count"] == 1

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is True
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_type"]
        == "TERMINAL"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_code"]
        == "STORAGE_FILE_NOT_FOUND"
    )


def test_affiliation_workflow_pessm_unknown_terminal():
    """Unknown exception → conservative TERMINAL."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    storage.download_by_uri.return_value = b"# markdown content"
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_unknown",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/markdowns/p1.md"}}}},
            "affiliations": {"extracted_affiliations": {}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.extract.side_effect = RuntimeError("completely unexpected")

        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    assert result["failed_count"] == 1

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is True
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_type"]
        == "TERMINAL"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_code"]
        == "RUNTIME_ERROR"
    )


# =========================================================================
# _download_p1_markdown() unit tests
# =========================================================================


class TestDownloadP1Markdown:
    """Direct tests for AffiliationExtractionWorkflow._download_p1_markdown()."""

    def _make_workflow(self, storage: MagicMock | None = None) -> AffiliationExtractionWorkflow:
        runtime_config = _make_runtime_config()
        return AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=MagicMock(),
            raw_repo=MagicMock(),
            llm=MagicMock(),
            storage=storage or MagicMock(),
        )

    def test_success(self):
        """Valid URI → decoded markdown text."""
        storage = MagicMock()
        storage.download_by_uri.return_value = b"# Hello World\n\nSome content."
        workflow = self._make_workflow(storage=storage)
        result = workflow._download_p1_markdown(
            "gdrive://folder/markdowns/p1.md", "paper_1"
        )
        assert result == "# Hello World\n\nSome content."
        storage.download_by_uri.assert_called_once_with(uri="gdrive://folder/markdowns/p1.md")

    def test_missing_uri_not_a_string(self):
        """None input → MissingPage1MarkdownError with MISSING_MARKDOWN."""
        workflow = self._make_workflow()
        with pytest.raises(MissingPage1MarkdownError) as exc_info:
            workflow._download_p1_markdown(None, "paper_1")
        assert exc_info.value.error_code == "MISSING_MARKDOWN"

    def test_missing_uri_wrong_type(self):
        """Non-string input (int) → MissingPage1MarkdownError."""
        workflow = self._make_workflow()
        with pytest.raises(MissingPage1MarkdownError) as exc_info:
            workflow._download_p1_markdown(42, "paper_1")  # type: ignore[arg-type]
        assert exc_info.value.error_code == "MISSING_MARKDOWN"

    def test_empty_uri(self):
        """Empty string → MissingPage1MarkdownError with STORAGE_URI_INVALID."""
        workflow = self._make_workflow()
        with pytest.raises(MissingPage1MarkdownError) as exc_info:
            workflow._download_p1_markdown("", "paper_1")
        assert exc_info.value.error_code == "STORAGE_URI_INVALID"

    def test_whitespace_uri(self):
        """Whitespace-only string → MissingPage1MarkdownError with STORAGE_URI_INVALID."""
        workflow = self._make_workflow()
        with pytest.raises(MissingPage1MarkdownError) as exc_info:
            workflow._download_p1_markdown("   ", "paper_1")
        assert exc_info.value.error_code == "STORAGE_URI_INVALID"

    def test_invalid_scheme(self):
        """URI with unsupported scheme → MissingPage1MarkdownError with STORAGE_URI_INVALID."""
        workflow = self._make_workflow()
        with pytest.raises(MissingPage1MarkdownError) as exc_info:
            workflow._download_p1_markdown("https://example.com/p1.md", "paper_1")
        assert exc_info.value.error_code == "STORAGE_URI_INVALID"
        assert "gdrive://" in str(exc_info.value)

    def test_file_not_found(self):
        """404 from storage → StorageDownloadError with STORAGE_FILE_NOT_FOUND."""
        storage = MagicMock()
        storage.download_by_uri.side_effect = RuntimeError("Not found: 404")
        workflow = self._make_workflow(storage=storage)
        with pytest.raises(StorageDownloadError) as exc_info:
            workflow._download_p1_markdown("gdrive://folder/missing.md", "paper_1")
        assert exc_info.value.error_code == "STORAGE_FILE_NOT_FOUND"
        assert exc_info.value.uri == "gdrive://folder/missing.md"

    def test_permission_denied(self):
        """403 from storage → StorageDownloadError with STORAGE_PERMISSION_DENIED."""
        storage = MagicMock()
        storage.download_by_uri.side_effect = RuntimeError("403 Permission denied")
        workflow = self._make_workflow(storage=storage)
        with pytest.raises(StorageDownloadError) as exc_info:
            workflow._download_p1_markdown("gdrive://folder/restricted.md", "paper_1")
        assert exc_info.value.error_code == "STORAGE_PERMISSION_DENIED"

    def test_network_error(self):
        """Transport error → StorageDownloadError with STORAGE_DOWNLOAD_FAILED."""
        storage = MagicMock()
        storage.download_by_uri.side_effect = ConnectionError("Connection refused")
        workflow = self._make_workflow(storage=storage)
        with pytest.raises(StorageDownloadError) as exc_info:
            workflow._download_p1_markdown("gdrive://folder/p1.md", "paper_1")
        assert exc_info.value.error_code == "STORAGE_DOWNLOAD_FAILED"

    def test_empty_content(self):
        """0 bytes from storage → MissingPage1MarkdownError with STORAGE_CONTENT_EMPTY."""
        storage = MagicMock()
        storage.download_by_uri.return_value = b""
        workflow = self._make_workflow(storage=storage)
        with pytest.raises(MissingPage1MarkdownError) as exc_info:
            workflow._download_p1_markdown("gdrive://folder/p1.md", "paper_1")
        assert exc_info.value.error_code == "STORAGE_CONTENT_EMPTY"

    def test_corrupt_content(self):
        """Non-UTF-8 bytes → MissingPage1MarkdownError with STORAGE_CONTENT_CORRUPTED."""
        storage = MagicMock()
        storage.download_by_uri.return_value = b"\xff\xfe\x00\x01"
        workflow = self._make_workflow(storage=storage)
        with pytest.raises(MissingPage1MarkdownError) as exc_info:
            workflow._download_p1_markdown("gdrive://folder/p1.md", "paper_1")
        assert exc_info.value.error_code == "STORAGE_CONTENT_CORRUPTED"

    def test_file_scheme_accepted(self):
        """file:// URI is accepted."""
        storage = MagicMock()
        storage.download_by_uri.return_value = b"local content"
        workflow = self._make_workflow(storage=storage)
        result = workflow._download_p1_markdown("file:///data/p1.md", "paper_1")
        assert result == "local content"
        storage.download_by_uri.assert_called_once_with(uri="file:///data/p1.md")


# =========================================================================
# Storage download integration tests
# =========================================================================


def test_affiliation_workflow_storage_download_transient():
    """Storage network error → TRANSIENT with auto-upgrade possible."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    storage.download_by_uri.side_effect = ConnectionError("Storage service unreachable")
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_storage_err",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/p1.md"}}}},
            "affiliations": {"extracted_affiliations": {}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    mock_worker_cls.return_value.extract.assert_not_called()
    assert result["failed_count"] == 1
    assert result["processed_count"] == 0

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is False
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_type"]
        == "TRANSIENT"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_code"]
        == "STORAGE_DOWNLOAD_FAILED"
    )


def test_affiliation_workflow_storage_content_empty_terminal():
    """Empty content (0 bytes) from storage → TERMINAL."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    storage.download_by_uri.return_value = b""
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_empty",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/empty.md"}}}},
            "affiliations": {"extracted_affiliations": {}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    mock_worker_cls.return_value.extract.assert_not_called()
    assert result["failed_count"] == 1

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is True
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_type"]
        == "TERMINAL"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_code"]
        == "STORAGE_CONTENT_EMPTY"
    )


def test_affiliation_workflow_storage_uri_invalid_terminal():
    """Invalid URI format → TERMINAL with STORAGE_URI_INVALID."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_bad_uri",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "not-a-valid-uri"}}}},
            "affiliations": {"extracted_affiliations": {}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    mock_worker_cls.return_value.extract.assert_not_called()
    storage.download_by_uri.assert_not_called()
    assert result["failed_count"] == 1

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is True
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_type"]
        == "TERMINAL"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_code"]
        == "STORAGE_URI_INVALID"
    )


def test_affiliation_workflow_disabled_by_config_short_circuits():
    """enabled=False should skip without DB queries or LLM calls."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"enabled": False},
        )

    # Verify paper_repo.find_projections was NOT called
    paper_repo.find_projections.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()
    # Verify worker was NOT created
    mock_worker_cls.assert_not_called()
    # Verify raw_repo was NOT called
    raw_repo.insert_responses.assert_not_called()
    # Verify storage was NOT called
    storage.download_by_uri.assert_not_called()
    # Verify result is the skipped response
    assert result == {
        "processed_count": 0,
        "failed_count": 0,
        "message": "Skipped: affiliation_extraction is disabled by configuration.",
    }


def test_affiliation_workflow_storage_permission_denied_terminal():
    """Storage permission denied → TERMINAL with STORAGE_PERMISSION_DENIED."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    storage.download_by_uri.side_effect = PermissionError("403 Access denied")
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_forbidden",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/secret.md"}}}},
            "affiliations": {"extracted_affiliations": {}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    mock_worker_cls.return_value.extract.assert_not_called()
    assert result["failed_count"] == 1

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is True
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_type"]
        == "TERMINAL"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_code"]
        == "STORAGE_PERMISSION_DENIED"
    )


# =========================================================================
# Graceful Degradation — init-time validation
# =========================================================================


def test_affiliation_workflow_empty_model_name_raises():
    """Empty model_name should raise ValueError before any paper processing."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )

        with pytest.raises(ValueError) as exc_info:
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"model_name": ""},
            )

    assert "model_name is required" in str(exc_info.value)

    # Verify no paper processing was initiated
    paper_repo.find_projections.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()
    raw_repo.insert_responses.assert_not_called()
    storage.download_by_uri.assert_not_called()
    mock_worker_cls.assert_not_called()


# =========================================================================
# §11.2 Execution Mode Tests
# =========================================================================


def test_run_mode_skips_processed():
    """RUN mode: papers with module_completion=True are excluded via query filter.

    Query predicate: module_completion {$ne: True} + module_failures.error_type {$ne: TERMINAL}
    Behavior: Skips already-processed (OK/TERMINAL), no worker calls.
    """
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    paper_repo.find_projections.return_value = []  # DB returns nothing for completed papers

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    # Query filter excludes completed and TERMINAL papers
    find_call = paper_repo.find_projections.call_args.kwargs
    assert find_call["query_filter"] == {
        "audit.job_id": "job_1",
        "artifacts.markdown": {"$exists": True},
        "governance.module_completion.affiliation_extraction": {"$ne": True},
        "governance.module_failures.affiliation_extraction.error_type": {"$ne": "TERMINAL"},
    }
    # No papers matched → nothing processed (Worker constructed, but extract not called)
    mock_worker_cls.return_value.extract.assert_not_called()
    storage.download_by_uri.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0


def test_continue_mode_idempotent():
    """CONTINUE mode: idempotent — same query filter as RUN, skipped papers stay skipped.

    Query predicate: same as RUN
    Behavior: Idempotent resume; no duplicate processing.
    """
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    paper_repo.find_projections.return_value = []  # All papers already processed

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(
            job_id="job_1", run_id="run_1", config={"execution_mode": "continue"}
        )

    # Same query filter as RUN mode
    find_call = paper_repo.find_projections.call_args.kwargs
    assert find_call["query_filter"] == {
        "audit.job_id": "job_1",
        "artifacts.markdown": {"$exists": True},
        "governance.module_completion.affiliation_extraction": {"$ne": True},
        "governance.module_failures.affiliation_extraction.error_type": {"$ne": "TERMINAL"},
    }
    # Worker constructed, but extract not called (no papers to process)
    mock_worker_cls.return_value.extract.assert_not_called()
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0


def test_continue_mode_retries_transient():
    """CONTINUE mode: TRANSIENT paper retried, OK paper skipped.

    Behavior verification: TRANSIENT paper included in query results and retried;
    paper with module_completion=True is excluded by the query filter.
    """
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    storage.download_by_uri.return_value = b"# valid markdown for transient retry"

    # Only the TRANSIENT paper is returned (DB correctly filters out OK papers)
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_transient",
            "artifacts": {
                "markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/p1_transient.md"}}}
            },
            "affiliations": {"extracted_affiliations": {}},
            "governance": {
                "module_completion": {"affiliation_extraction": False},
                "module_failures": {
                    "affiliation_extraction": {
                        "error_type": "TRANSIENT",
                        "error_code": "LLM_TIMEOUT",
                        "attempt_count": 1,
                    }
                },
            },
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.extract.side_effect = LlmTimeoutError()

        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(
            job_id="job_1", run_id="run_1", config={"execution_mode": "continue"}
        )

    # Verify query filter is same as RUN (includes completion check)
    find_call = paper_repo.find_projections.call_args.kwargs
    assert "governance.module_completion.affiliation_extraction" in find_call["query_filter"]
    assert "governance.module_failures.affiliation_extraction.error_type" in find_call["query_filter"]

    # TRANSIENT paper was retried and failed again
    assert result["processed_count"] == 0
    assert result["failed_count"] == 1
    mock_worker.extract.assert_called_once()

    # Verify TRANSIENT control plane was updated correctly
    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is False
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_type"]
        == "TRANSIENT"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.affiliation_extraction.error_code"]
        == "LLM_TIMEOUT"
    )


def test_reprocess_mode_no_completion_filter():
    """REPROCESS mode: no module_completion check — all papers eligible.

    Query predicate: only {audit.job_id, artifacts.markdown {$exists: True}}
    Behavior: Paper with module_completion=True is still processed.
    """
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    p1_uri = "gdrive://folder/markdowns/p1.md"
    actual_markdown = "# reprocessed markdown"
    storage.download_by_uri.return_value = actual_markdown.encode("utf-8")

    # Paper has module_completion=True (excluded in RUN, included in REPROCESS)
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_completed",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": p1_uri}}}},
            "affiliations": {"extracted_affiliations": {}},
            "governance": {
                "module_completion": {"affiliation_extraction": True},
            },
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.extract.return_value = (
            {
                "extraction_audit": {"confidence": "High", "audit_notes": None},
                "extracted_affiliations": {
                    "1": {"raw_string": "A University", "parsed": {"institution": "A University"}}
                },
                "extracted_authors": [
                    {"name": "John", "email": None, "affiliation_id_refs": ["1"]}
                ],
            },
            {"model": "qwen3.6-27b", "validation_passed": True, "retry_count": 0},
        )

        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(
            job_id="job_1", run_id="run_1", config={"execution_mode": "reprocess"}
        )

    # Query filter has no module_completion or module_failures checks
    find_call = paper_repo.find_projections.call_args.kwargs
    assert find_call["query_filter"] == {
        "audit.job_id": "job_1",
        "artifacts.markdown": {"$exists": True},
    }
    assert "module_completion" not in str(find_call["query_filter"])
    assert "module_failures" not in str(find_call["query_filter"])

    # Paper was processed despite module_completion=True
    mock_worker.extract.assert_called_once_with(
        actual_markdown, paper_id="paper_completed", run_id="run_1", attempt_count=0
    )
    storage.download_by_uri.assert_called_once_with(uri=p1_uri)
    assert result["processed_count"] == 1
    assert result["failed_count"] == 0

    # Verify completion is set to True after reprocess
    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is True


# =========================================================================
# §11.3 Edge Case Tests
# =========================================================================


def test_affiliation_workflow_empty_corpus_returns_zero_counts():
    """Empty corpus (0 papers match query) → {processed_count: 0, failed_count: 0}.

    No per-paper control-plane writes — there are no matching papers to patch.
    """
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    paper_repo.find_projections.return_value = []  # Empty corpus

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    # No per-paper operations for empty corpus
    # (Worker is constructed, but extract/storage/commit are never called)
    mock_worker_cls.return_value.extract.assert_not_called()
    storage.download_by_uri.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()
    raw_repo.insert_responses.assert_not_called()

    # Returns zero counts without exception
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0


def test_affiliation_workflow_legacy_paper_processed_normally():
    """Legacy paper (no module_completion key) → processed normally.

    MongoDB $ne: True matches missing field → paper included in query results.
    """
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    p1_uri = "gdrive://folder/markdowns/p1.md"
    actual_markdown = "# legacy paper markdown"
    storage.download_by_uri.return_value = actual_markdown.encode("utf-8")

    # Legacy paper: no governance.module_completion at all
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_legacy",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": p1_uri}}}},
            "affiliations": {"extracted_affiliations": {}},
            # NOTE: no governance.module_completion key — simulates legacy paper
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.extract.return_value = (
            {
                "extraction_audit": {"confidence": "High", "audit_notes": None},
                "extracted_affiliations": {
                    "1": {"raw_string": "Legacy Univ", "parsed": {"institution": "Legacy Univ"}}
                },
                "extracted_authors": [{"name": "Legacy", "email": None, "affiliation_id_refs": ["1"]}],
            },
            {"model": "qwen3.6-27b", "validation_passed": True, "retry_count": 0},
        )

        workflow = AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    # Query filter uses $ne: True — includes papers where field is missing
    find_call = paper_repo.find_projections.call_args.kwargs
    assert find_call["query_filter"] == {
        "audit.job_id": "job_1",
        "artifacts.markdown": {"$exists": True},
        "governance.module_completion.affiliation_extraction": {"$ne": True},
        "governance.module_failures.affiliation_extraction.error_type": {"$ne": "TERMINAL"},
    }

    # Legacy paper was processed
    mock_worker.extract.assert_called_once_with(
        actual_markdown, paper_id="paper_legacy", run_id="run_1", attempt_count=0
    )
    assert result["processed_count"] == 1
    assert result["failed_count"] == 0

    # module_completion is set after processing
    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["blocks"]["governance.module_completion.affiliation_extraction"] is True


# =========================================================================
# Graceful Degradation — storage not configured
# =========================================================================


def test_affiliation_workflow_storage_not_configured_raises():
    """Storage adapter not injected (None) → ValueError at init time."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()

    with pytest.raises(ValueError) as exc_info:
        AffiliationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=None,
        )

    assert "ObjectStoragePort is required" in str(exc_info.value)
