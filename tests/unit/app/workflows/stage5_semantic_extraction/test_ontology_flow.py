"""Tests for the ontology extraction workflow (ONT-13, ONT-14)."""

import hashlib
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow import (
    OntologyExtractionWorkflow,
    _TRANSIENT_CODES,
    _TERMINAL_CODES,
)
from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.errors import (
    MissingContentError,
    StorageDownloadError,
)


def _make_runtime_config() -> MagicMock:
    runtime_config = MagicMock()
    runtime_config.stages.semantic.ontology_extraction.model_dump.return_value = {
        "enabled": True,
        "model_name": "qwen3.6-27b",
        "max_retries": 1,
        "use_guided_decoding": False,
        "enable_thinking": False,
        "enable_audit": True,
        "batch_size": 100,
        "workers": 1,
        "concurrency_batch_size": 25,
    }
    return runtime_config


# =========================================================================
# Constants validation
# =========================================================================


def test_transient_and_terminal_sets_are_disjoint():
    """TRANSIENT and TERMINAL code sets must not overlap."""
    assert _TRANSIENT_CODES.isdisjoint(_TERMINAL_CODES)


# =========================================================================
# _classify_error() unit tests
# =========================================================================


class TestClassifyError:
    """Direct tests for OntologyExtractionWorkflow._classify_error().

    This uses string-based error_code classification (NOT exception-based),
    per design spec §7.7.1.
    """

    # --- TRANSIENT codes ---

    def test_transient_llm_timeout_first_attempt(self):
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error("LLM_TIMEOUT")
        assert error_type == "TRANSIENT"
        assert attempt == 1
        assert code == "LLM_TIMEOUT"

    def test_transient_llm_timeout_prior_failure(self):
        existing = {"attempt_count": 1}
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error(
            "LLM_TIMEOUT", existing_failure=existing, max_attempts=3,
        )
        assert error_type == "TRANSIENT"
        assert attempt == 2

    def test_transient_storage_download_failed(self):
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error(
            "STORAGE_DOWNLOAD_FAILED"
        )
        assert error_type == "TRANSIENT"
        assert attempt == 1

    def test_transient_llm_rate_limited(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("LLM_RATE_LIMITED")
        assert error_type == "TRANSIENT"

    def test_transient_llm_http_429(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("LLM_HTTP_429")
        assert error_type == "TRANSIENT"

    def test_transient_llm_http_500(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("LLM_HTTP_500")
        assert error_type == "TRANSIENT"

    def test_transient_llm_response_corrupted(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("LLM_RESPONSE_CORRUPTED")
        assert error_type == "TRANSIENT"

    def test_transient_audit_json_unparseable(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("AUDIT_JSON_UNPARSEABLE")
        assert error_type == "TRANSIENT"

    def test_transient_extract_json_unparseable(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("EXTRACT_JSON_UNPARSEABLE")
        assert error_type == "TRANSIENT"

    # --- Auto-upgrade: TRANSIENT → TERMINAL at max_attempts ---

    def test_transient_auto_upgrade_at_max_attempts(self):
        existing = {"attempt_count": 3}
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error(
            "LLM_TIMEOUT", existing_failure=existing, max_attempts=3,
        )
        assert error_type == "TERMINAL"
        assert attempt == 4

    def test_transient_auto_upgrade_max_attempts_1(self):
        """max_attempts=1 means first attempt fails → TERMINAL immediately."""
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error(
            "LLM_TIMEOUT", max_attempts=1,
        )
        assert error_type == "TERMINAL"
        assert attempt == 1

    # --- TERMINAL codes ---

    def test_terminal_missing_content(self):
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error("MISSING_CONTENT")
        assert error_type == "TERMINAL"
        assert attempt == 1
        assert code == "MISSING_CONTENT"

    def test_terminal_storage_uri_invalid(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("STORAGE_URI_INVALID")
        assert error_type == "TERMINAL"

    def test_terminal_storage_content_empty(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("STORAGE_CONTENT_EMPTY")
        assert error_type == "TERMINAL"

    def test_terminal_storage_content_corrupted(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("STORAGE_CONTENT_CORRUPTED")
        assert error_type == "TERMINAL"

    def test_terminal_storage_file_not_found(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("STORAGE_FILE_NOT_FOUND")
        assert error_type == "TERMINAL"

    def test_terminal_storage_permission_denied(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("STORAGE_PERMISSION_DENIED")
        assert error_type == "TERMINAL"

    def test_terminal_prompt_render_failed(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("PROMPT_RENDER_FAILED")
        assert error_type == "TERMINAL"

    def test_terminal_contract_mapping_failed(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("CONTRACT_MAPPING_FAILED")
        assert error_type == "TERMINAL"

    def test_terminal_llm_model_not_found(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("LLM_MODEL_NOT_FOUND")
        assert error_type == "TERMINAL"

    def test_terminal_llm_config_error(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("LLM_CONFIG_ERROR")
        assert error_type == "TERMINAL"

    def test_terminal_llm_context_exceeded(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("LLM_CONTEXT_EXCEEDED")
        assert error_type == "TERMINAL"

    def test_terminal_no_llm_response(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("NO_LLM_RESPONSE")
        assert error_type == "TERMINAL"

    def test_terminal_audit_corrected_kg_missing(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("AUDIT_CORRECTED_KG_MISSING")
        assert error_type == "TERMINAL"

    def test_terminal_corrected_kg_not_parseable(self):
        error_type, _, _ = OntologyExtractionWorkflow._classify_error("CORRECTED_KG_NOT_PARSEABLE")
        assert error_type == "TERMINAL"

    # --- Unknown / None ---

    def test_none_error_code(self):
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error(None)
        assert error_type == "TERMINAL"
        assert attempt == 1
        assert code == "UNKNOWN_ERROR"

    def test_unknown_error_code(self):
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error("UNKNOWN_CODE")
        assert error_type == "TERMINAL"
        assert attempt == 1
        assert code == "UNKNOWN_CODE"

    # --- existing_failure with various prior attempts ---

    def test_existing_failure_increments_attempt(self):
        existing = {"attempt_count": 5}
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error(
            "LLM_TIMEOUT", existing_failure=existing, max_attempts=10,
        )
        assert error_type == "TRANSIENT"
        assert attempt == 6


# =========================================================================
# _build_query_filter() tests
# =========================================================================


class TestBuildQueryFilter:
    """Tests for OntologyExtractionWorkflow._build_query_filter()."""

    @pytest.mark.parametrize("execution_mode", ["run", "continue"])
    def test_run_and_continue(self, execution_mode):
        query = OntologyExtractionWorkflow._build_query_filter(
            job_id="job_1",
            execution_mode=ExecutionMode(execution_mode),
        )
        assert query == {
            "audit.job_id": "job_1",
            "artifacts.markdown": {"$exists": True},
            "governance.module_completion.ontology_extraction": {"$ne": True},
            "governance.module_failures.ontology_extraction.error_type": {"$ne": "TERMINAL"},
        }

    def test_reprocess(self):
        query = OntologyExtractionWorkflow._build_query_filter(
            job_id="job_1",
            execution_mode=ExecutionMode.REPROCESS,
        )
        assert query == {
            "audit.job_id": "job_1",
            "artifacts.markdown": {"$exists": True},
        }

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown execution mode"):
            OntologyExtractionWorkflow._build_query_filter(
                job_id="job_1",
                execution_mode="invalid",  # type: ignore[arg-type]
            )


# =========================================================================
# _resolve_paper_content() tests
# =========================================================================


class TestResolvePaperContent:
    """Tests for OntologyExtractionWorkflow._resolve_paper_content()."""

    def _make_workflow(self, storage: MagicMock | None = None) -> OntologyExtractionWorkflow:
        runtime_config = _make_runtime_config()
        return OntologyExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=MagicMock(),
            raw_repo=MagicMock(),
            llm=MagicMock(),
            storage=storage or MagicMock(),
        )

    def test_uses_abstract_when_available(self):
        """Abstract non-empty → use it, don't touch storage."""
        storage = MagicMock()
        workflow = self._make_workflow(storage=storage)
        paper = {
            "paper_id": "paper_1",
            "core": {
                "title": "Test Title",
                "abstract": "This is a test abstract with content.",
            },
        }
        title, content = workflow._resolve_paper_content(paper)
        assert title == "Test Title"
        assert content == "This is a test abstract with content."
        storage.download_by_uri.assert_not_called()

    def test_abstract_empty_fallsback_to_markdown(self):
        """Abstract empty + p1 URI available → download via storage."""
        storage = MagicMock()
        storage.download_by_uri.return_value = b"# Page 1 markdown content"
        workflow = self._make_workflow(storage=storage)
        paper = {
            "paper_id": "paper_2",
            "core": {"title": "Title 2", "abstract": ""},
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {"p1": "gdrive://folder/p1.md"},
                    }
                }
            },
        }
        title, content = workflow._resolve_paper_content(paper)
        assert title == "Title 2"
        assert content == "# Page 1 markdown content"
        storage.download_by_uri.assert_called_once_with(uri="gdrive://folder/p1.md")

    def test_abstract_none_fallsback_to_markdown(self):
        """Abstract None + p1 URI available → download via storage."""
        storage = MagicMock()
        storage.download_by_uri.return_value = b"# Page 1 from None abstract"
        workflow = self._make_workflow(storage=storage)
        paper = {
            "paper_id": "paper_3",
            "core": {"title": "Title 3"},
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {"p1": "gdrive://folder/p1.md"},
                    }
                }
            },
        }
        title, content = workflow._resolve_paper_content(paper)
        assert title == "Title 3"
        assert content == "# Page 1 from None abstract"

    def test_no_abstract_no_p1_raises_missing_content(self):
        """No abstract AND no p1 URI → MissingContentError."""
        workflow = self._make_workflow()
        paper = {
            "paper_id": "paper_4",
            "core": {"title": "Title 4", "abstract": ""},
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {}}}},
        }
        with pytest.raises(MissingContentError) as exc_info:
            workflow._resolve_paper_content(paper)
        assert exc_info.value.error_code == "MISSING_CONTENT"

    def test_no_abstract_no_artifacts_raises_missing_content(self):
        """No abstract and no artifacts key → MissingContentError."""
        workflow = self._make_workflow()
        paper = {
            "paper_id": "paper_5",
            "core": {"title": "Title 5", "abstract": ""},
        }
        with pytest.raises(MissingContentError) as exc_info:
            workflow._resolve_paper_content(paper)
        assert exc_info.value.error_code == "MISSING_CONTENT"

    def test_storage_download_failure_raises_storage_error(self):
        """Storage network error → StorageDownloadError."""
        storage = MagicMock()
        storage.download_by_uri.side_effect = ConnectionError("Connection refused")
        workflow = self._make_workflow(storage=storage)
        paper = {
            "paper_id": "paper_6",
            "core": {"title": "Title 6", "abstract": ""},
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {"p1": "gdrive://folder/p1.md"},
                    }
                }
            },
        }
        with pytest.raises(StorageDownloadError) as exc_info:
            workflow._resolve_paper_content(paper)
        assert exc_info.value.error_code == "STORAGE_DOWNLOAD_FAILED"

    def test_storage_empty_content_raises_storage_error(self):
        """0 bytes from storage → StorageDownloadError."""
        storage = MagicMock()
        storage.download_by_uri.return_value = b""
        workflow = self._make_workflow(storage=storage)
        paper = {
            "paper_id": "paper_7",
            "core": {"title": "Title 7", "abstract": ""},
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {"p1": "gdrive://folder/p1.md"},
                    }
                }
            },
        }
        with pytest.raises(StorageDownloadError) as exc_info:
            workflow._resolve_paper_content(paper)
        assert exc_info.value.error_code == "STORAGE_CONTENT_EMPTY"

    def test_storage_corrupt_content_raises_storage_error(self):
        """Non-UTF-8 bytes from storage → StorageDownloadError."""
        storage = MagicMock()
        storage.download_by_uri.return_value = b"\xff\xfe\x00\x01"
        workflow = self._make_workflow(storage=storage)
        paper = {
            "paper_id": "paper_8",
            "core": {"title": "Title 8", "abstract": ""},
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {"p1": "gdrive://folder/p1.md"},
                    }
                }
            },
        }
        with pytest.raises(StorageDownloadError) as exc_info:
            workflow._resolve_paper_content(paper)
        assert exc_info.value.error_code == "STORAGE_CONTENT_CORRUPTED"

    def test_p1_uri_empty_string_raises_missing(self):
        """p1 URI is empty string → MissingContentError with MISSING_CONTENT (falsy check)."""
        storage = MagicMock()
        workflow = self._make_workflow(storage=storage)
        paper = {
            "paper_id": "paper_9",
            "core": {"title": "Title 9", "abstract": ""},
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {"p1": ""},
                    }
                }
            },
        }
        with pytest.raises(MissingContentError) as exc_info:
            workflow._resolve_paper_content(paper)
        assert exc_info.value.error_code == "MISSING_CONTENT"

    def test_abstract_whitespace_only_fallsback_to_markdown(self):
        """Whitespace-only abstract → treat as empty, fallback to markdown."""
        storage = MagicMock()
        storage.download_by_uri.return_value = b"# Fallback markdown"
        workflow = self._make_workflow(storage=storage)
        paper = {
            "paper_id": "paper_10",
            "core": {"title": "Title 10", "abstract": "   "},
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {"p1": "gdrive://folder/p1.md"},
                    }
                }
            },
        }
        title, content = workflow._resolve_paper_content(paper)
        assert content == "# Fallback markdown"

    def test_missing_title_still_works(self):
        """Missing title → empty string returned."""
        storage = MagicMock()
        workflow = self._make_workflow(storage=storage)
        paper = {
            "paper_id": "paper_11",
            "core": {"abstract": "Valid abstract without title"},
        }
        title, content = workflow._resolve_paper_content(paper)
        assert title == ""
        assert content == "Valid abstract without title"


# =========================================================================
# Workflow integration — PESSM control plane
# =========================================================================


def test_ontology_workflow_query_projection_and_persistence():
    """Happy path: success sets module_completion=True, writes semantics blocks."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()

    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_1",
            "core": {"title": "Test Paper", "abstract": "Test abstract."},
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/p1.md"}}}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow.OntologyExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.extract.return_value = (
            {
                "entities": [
                    {"id": "e1", "type": "Task", "name": "classification"},
                    {"id": "e2", "type": "Dataset", "name": "MNIST"},
                ],
                "relationships": [
                    {"subject": "e1", "predicate": "uses", "object": "e2"},
                ],
            },
            {
                "status": "ok",
                "entity_count": 2,
                "relationship_count": 1,
                "step_results": {
                    "llm_extract": {"status": "succeeded", "duration_ms": 1000},
                    "llm_audit": {"status": "succeeded", "duration_ms": 800},
                    "parse_kg": {"status": "succeeded", "duration_ms": 100},
                    "validate_structure": {"status": "succeeded", "duration_ms": 50},
                    "map_to_contracts": {"status": "succeeded", "duration_ms": 30},
                },
                "raw_responses": {
                    "extract": {"content": "extract json", "model": "qwen3.6-27b", "usage": {}},
                    "audit_responses": [
                        {"content": "audit json", "model": "qwen3.6-27b", "usage": {}},
                    ],
                },
            },
        )

        workflow = OntologyExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    # Verify query filter
    find_call = paper_repo.find_projections.call_args.kwargs
    assert find_call["query_filter"] == {
        "audit.job_id": "job_1",
        "artifacts.markdown": {"$exists": True},
        "governance.module_completion.ontology_extraction": {"$ne": True},
        "governance.module_failures.ontology_extraction.error_type": {"$ne": "TERMINAL"},
    }
    assert find_call["fields"] == [
        "paper_id",
        "core.title",
        "core.abstract",
        "artifacts.markdown.metadata.parsed_parts.p1",
        "governance.module_completion.ontology_extraction",
        "governance.module_failures.ontology_extraction",
    ]
    assert find_call["batch_size"] == 100

    # Verify worker received correct input (abstract directly, no storage call)
    mock_worker.extract.assert_called_once_with(
        title="Test Paper",
        source_text="Test abstract.",
        paper_id="paper_1",
        run_id="run_1",
    )
    storage.download_by_uri.assert_not_called()

    # Verify raw responses inserted (extract + 1 audit = 2 docs)
    raw_repo.insert_responses.assert_called_once()
    raw_docs = raw_repo.insert_responses.call_args.args[0]
    assert len(raw_docs) == 2
    assert raw_docs[0].source_type == "llm"
    assert raw_docs[0].source_name == "qwen3.6-27b"
    assert raw_docs[0].is_success is True
    assert raw_docs[1].source_type == "llm"

    # Verify paper patch
    paper_repo.bulk_patch_blocks.assert_called_once()
    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["paper_id"] == "paper_1"

    # Verify semantics blocks
    blocks = patch_payload["blocks"]
    assert blocks["semantics.entities"] == [
        {"id": "e1", "type": "Task", "name": "classification"},
        {"id": "e2", "type": "Dataset", "name": "MNIST"},
    ]
    assert blocks["semantics.relationships"] == [
        {"subject": "e1", "predicate": "uses", "object": "e2"},
    ]
    assert "semantics.extraction_completed_at" in blocks
    assert "semantics.extraction_model" in blocks
    assert blocks["semantics.raw_references.ontology_extraction"] == [
        raw_docs[0].response_id,
        raw_docs[1].response_id,
    ]

    # PESSM assertions: OK outcome
    assert blocks["governance.module_completion.ontology_extraction"] is True
    assert "governance.module_failures.ontology_extraction.error_type" not in blocks

    assert result["processed_count"] == 1
    assert result["failed_count"] == 0


def test_ontology_workflow_uses_explicit_mode_from_effective_config():
    """Custom execution_mode in config is respected."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    paper_repo.find_projections.return_value = []

    workflow = OntologyExtractionWorkflow(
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


def test_ontology_workflow_transient_error_sets_module_failures():
    """Worker raises exception with TRANSIENT error code → module_completion=False."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_transient",
            "core": {"title": "Test", "abstract": "Test abstract."},
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/p1.md"}}}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow.OntologyExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.extract.side_effect = StorageDownloadError(
            uri="gdrive://folder/p1.md",
            detail="Connection timeout",
            paper_id="paper_transient",
            error_code="STORAGE_DOWNLOAD_FAILED",
        )

        workflow = OntologyExtractionWorkflow(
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
    assert patch_payload["blocks"]["governance.module_completion.ontology_extraction"] is False
    assert (
        patch_payload["blocks"]["governance.module_failures.ontology_extraction.error_type"]
        == "TRANSIENT"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.ontology_extraction.error_code"]
        == "STORAGE_DOWNLOAD_FAILED"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.ontology_extraction.attempt_count"]
        == 1
    )


def test_ontology_workflow_terminal_error_sets_module_completion():
    """Worker raises exception with TERMINAL error code → module_completion=True."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_terminal",
            "core": {"title": "Test", "abstract": ""},
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {}}}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow.OntologyExtractionWorker"
    ) as mock_worker_cls:
        workflow = OntologyExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    # Worker should NOT be called — missing content before worker
    mock_worker_cls.return_value.extract.assert_not_called()
    assert result["failed_count"] == 1
    assert result["processed_count"] == 0

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["blocks"]["governance.module_completion.ontology_extraction"] is True
    assert (
        patch_payload["blocks"]["governance.module_failures.ontology_extraction.error_type"]
        == "TERMINAL"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.ontology_extraction.error_code"]
        == "MISSING_CONTENT"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.ontology_extraction.attempt_count"]
        == 1
    )


def test_ontology_workflow_disabled_by_config_short_circuits():
    """enabled=False should skip without DB queries or LLM calls."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow.OntologyExtractionWorker"
    ) as mock_worker_cls:
        workflow = OntologyExtractionWorkflow(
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

    paper_repo.find_projections.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()
    mock_worker_cls.assert_not_called()
    raw_repo.insert_responses.assert_not_called()
    storage.download_by_uri.assert_not_called()

    assert result == {
        "processed_count": 0,
        "failed_count": 0,
        "message": "Skipped: ontology_extraction is disabled by configuration.",
    }


def test_ontology_workflow_empty_model_name_raises():
    """Empty model_name should raise ValueError before any paper processing."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow.OntologyExtractionWorker"
    ) as mock_worker_cls:
        workflow = OntologyExtractionWorkflow(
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
    paper_repo.find_projections.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()
    raw_repo.insert_responses.assert_not_called()
    storage.download_by_uri.assert_not_called()
    mock_worker_cls.assert_not_called()


def test_ontology_workflow_auto_upgrade_to_terminal():
    """TRANSIENT at attempt 3 → TERMINAL via auto-upgrade."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()

    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_upgrade",
            "core": {"title": "Test", "abstract": "Test abstract."},
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/p1.md"}}}},
            "governance": {
                "module_completion": {"ontology_extraction": False},
                "module_failures": {
                    "ontology_extraction": {
                        "error_type": "TRANSIENT",
                        "error_code": "LLM_TIMEOUT",
                        "attempt_count": 3,
                    }
                },
            },
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow.OntologyExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.extract.side_effect = StorageDownloadError(
            uri="gdrive://folder/p1.md",
            detail="Timeout",
            paper_id="paper_upgrade",
            error_code="STORAGE_DOWNLOAD_FAILED",
        )

        workflow = OntologyExtractionWorkflow(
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
    # attempt 4 >= max_attempts 3 → auto-upgrade to TERMINAL
    assert patch_payload["blocks"]["governance.module_completion.ontology_extraction"] is True
    assert (
        patch_payload["blocks"]["governance.module_failures.ontology_extraction.error_type"]
        == "TERMINAL"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.ontology_extraction.attempt_count"]
        == 4
    )


def test_ontology_workflow_worker_returns_failed_outcome():
    """Worker returns failed outcome (not exception) → classified via error_code."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_failed_outcome",
            "core": {"title": "Test", "abstract": "Test abstract."},
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/p1.md"}}}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow.OntologyExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        # Worker returns but outcome status is not "ok"
        mock_worker.extract.return_value = (
            None,
            {
                "status": "failed",
                "entity_count": 0,
                "relationship_count": 0,
                "error_class": "StructureValidationError",
                "error_code": "AUDIT_JSON_UNPARSEABLE",
                "error_message": "Could not parse corrected_kg",
                "step_results": {},
                "raw_responses": {
                    "extract": {"content": "{}", "model": "qwen3.6-27b", "usage": {}},
                    "audit_responses": [],
                },
            },
        )

        workflow = OntologyExtractionWorkflow(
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
    # Audit JSON unparseable → TRANSIENT
    assert patch_payload["blocks"]["governance.module_completion.ontology_extraction"] is False
    assert (
        patch_payload["blocks"]["governance.module_failures.ontology_extraction.error_type"]
        == "TRANSIENT"
    )
    assert (
        patch_payload["blocks"]["governance.module_failures.ontology_extraction.error_code"]
        == "AUDIT_JSON_UNPARSEABLE"
    )


# =========================================================================
# Execution Mode Tests
# =========================================================================


def test_run_mode_skips_processed():
    """RUN mode: papers with module_completion=True are excluded via query filter."""
    query = OntologyExtractionWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=ExecutionMode.RUN,
    )
    assert query["governance.module_completion.ontology_extraction"] == {"$ne": True}
    assert query["governance.module_failures.ontology_extraction.error_type"] == {"$ne": "TERMINAL"}


def test_continue_mode_skips_processed():
    """CONTINUE mode: same filter as RUN."""
    query = OntologyExtractionWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=ExecutionMode.CONTINUE,
    )
    assert query["governance.module_completion.ontology_extraction"] == {"$ne": True}


def test_reprocess_mode_no_completion_filter():
    """REPROCESS mode: no module_completion filter, only base filter."""
    query = OntologyExtractionWorkflow._build_query_filter(
        job_id="job_1",
        execution_mode=ExecutionMode.REPROCESS,
    )
    assert "governance.module_completion.ontology_extraction" not in query
    assert "governance.module_failures.ontology_extraction.error_type" not in query


# =========================================================================
# ONT-14: Shutdown / Interrupt
# =========================================================================


def test_shutdown_interrupts_at_batch_boundary():
    """Shutdown after first batch → partial results with interrupted=True."""
    runtime_config = _make_runtime_config()
    runtime_config.stages.semantic.ontology_extraction.model_dump.return_value.update(
        {"workers": 1, "concurrency_batch_size": 2}
    )
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    shutdown = ShutdownCoordinator()

    paper_repo.find_projections.return_value = [
        {
            "paper_id": f"paper_{i}",
            "core": {"title": f"Title {i}", "abstract": f"Abstract {i}."},
            "artifacts": {
                "markdown": {"metadata": {"parsed_parts": {"p1": f"gdrive://folder/p{i}.md"}}}
            },
        }
        for i in range(4)  # 4 papers → 2 batches of 2
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow.OntologyExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value

        call_count = 0

        def extract_with_shutdown(*, title, source_text, paper_id, run_id):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                shutdown.request_shutdown("test_interrupt")
            return (
                {"entities": [], "relationships": []},
                {
                    "status": "ok",
                    "entity_count": 0,
                    "relationship_count": 0,
                    "step_results": {},
                    "raw_responses": {
                        "extract": {"content": "{}", "model": "qwen3.6-27b", "usage": {}},
                        "audit_responses": [],
                    },
                },
            )

        mock_worker.extract.side_effect = extract_with_shutdown

        workflow = OntologyExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
            shutdown=shutdown,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    # Batch 1 (2 papers) completes; shutdown intercepts batch 2
    assert result["processed_count"] == 2
    assert result["failed_count"] == 0
    assert result.get("interrupted") is True
    assert result.get("shutdown_reason") == "test_interrupt"

    # Batch 1 data WAS persisted
    assert raw_repo.insert_responses.call_count == 1
    assert paper_repo.bulk_patch_blocks.call_count == 1


# =========================================================================
# ONT-14: Empty corpus
# =========================================================================


def test_empty_corpus_returns_zero_counts():
    """Empty corpus (0 papers match query) → processed_count=0, failed_count=0."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()
    paper_repo.find_projections.return_value = []  # Empty corpus

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow.OntologyExtractionWorker"
    ) as mock_worker_cls:
        workflow = OntologyExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    # Worker is constructed but extract never called
    mock_worker_cls.return_value.extract.assert_not_called()
    storage.download_by_uri.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()
    raw_repo.insert_responses.assert_not_called()

    assert result["processed_count"] == 0
    assert result["failed_count"] == 0


# =========================================================================
# ONT-14: Patch safety regression
# =========================================================================


def test_patch_safety_only_leaf_dot_paths():
    """All patch block keys must be leaf dot-paths — no parent-object writes."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()

    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_patch_check",
            "core": {"title": "Test Paper", "abstract": "Test abstract."},
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/p1.md"}}}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow.OntologyExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        mock_worker.extract.return_value = (
            {
                "entities": [{"id": "e1", "type": "Task", "name": "classification"}],
                "relationships": [],
            },
            {
                "status": "ok",
                "entity_count": 1,
                "relationship_count": 0,
                "step_results": {},
                "raw_responses": {
                    "extract": {"content": "{}", "model": "qwen3.6-27b", "usage": {}},
                    "audit_responses": [{"content": "audit", "model": "qwen3.6-27b", "usage": {}}],
                },
            },
        )

        workflow = OntologyExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        workflow.execute(job_id="job_1", run_id="run_1", config={})

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    blocks = patch_payload["blocks"]

    allowed_top_level = {"semantics", "audit", "governance"}

    for key in blocks:
        # Every key must contain a dot (leaf path)
        assert "." in key, (
            f"Parent-key write detected: '{key}' — only leaf dot-paths allowed"
        )
        # First segment must be a known top-level block
        top = key.split(".")[0]
        assert top in allowed_top_level, (
            f"Unknown top-level block '{top}' in path '{key}'"
        )

    # Spot-check: semantics (without sub-path) MUST NOT appear
    assert "semantics" not in blocks, "Parent key 'semantics' must not be written"
    assert "audit" not in blocks, "Parent key 'audit' must not be written"


# =========================================================================
# ONT-14: enable_audit=False
# =========================================================================


def test_enable_audit_false_creates_one_raw_doc():
    """enable_audit=False → only 1 raw document created (extract only)."""
    runtime_config = _make_runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    llm = MagicMock()
    storage = MagicMock()

    paper_repo.find_projections.return_value = [
        {
            "paper_id": "paper_no_audit",
            "core": {"title": "Test", "abstract": "Abstract text."},
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"p1": "gdrive://folder/p1.md"}}}},
        }
    ]

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow.OntologyExtractionWorker"
    ) as mock_worker_cls:
        mock_worker = mock_worker_cls.return_value
        # Worker returns NO audit_responses (enable_audit=False behavior)
        mock_worker.extract.return_value = (
            {"entities": [], "relationships": []},
            {
                "status": "ok",
                "entity_count": 0,
                "relationship_count": 0,
                "step_results": {},
                "raw_responses": {
                    "extract": {"content": "{}", "model": "qwen3.6-27b", "usage": {}},
                    "audit_responses": [],  # No audit when disabled
                },
            },
        )

        workflow = OntologyExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"enable_audit": False},
        )

    # Only 1 raw document (extract), no audit responses
    raw_docs = raw_repo.insert_responses.call_args.args[0]
    assert len(raw_docs) == 1
    assert raw_docs[0].response_id.endswith("_extract")

    # Verify semantics fields still written
    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert "semantics.entities" in patch_payload["blocks"]


# =========================================================================
# ONT-14: _merge_config_defaults unit tests
# =========================================================================


class TestMergeConfigDefaults:
    """Direct tests for OntologyExtractionWorkflow._merge_config_defaults()."""

    def test_simple_override(self):
        result = OntologyExtractionWorkflow._merge_config_defaults(
            {"a": 1, "b": 2},
            {"b": 3},
        )
        assert result == {"a": 1, "b": 3}

    def test_nested_merge(self):
        result = OntologyExtractionWorkflow._merge_config_defaults(
            {"nested": {"x": 1, "y": 2}},
            {"nested": {"y": 99}},
        )
        assert result == {"nested": {"x": 1, "y": 99}}

    def test_new_keys_added(self):
        result = OntologyExtractionWorkflow._merge_config_defaults(
            {"a": 1},
            {"b": 2},
        )
        assert result == {"a": 1, "b": 2}

    def test_empty_overrides(self):
        result = OntologyExtractionWorkflow._merge_config_defaults(
            {"a": 1, "b": 2},
            {},
        )
        assert result == {"a": 1, "b": 2}

    def test_empty_defaults(self):
        result = OntologyExtractionWorkflow._merge_config_defaults(
            {},
            {"a": 1},
        )
        assert result == {"a": 1}

    def test_override_with_none(self):
        """Explicit None override should replace the value."""
        result = OntologyExtractionWorkflow._merge_config_defaults(
            {"a": 1, "b": 2},
            {"b": None},
        )
        assert result == {"a": 1, "b": None}

    def test_override_none_does_not_merge(self):
        """If defaults has a nested dict but override has None, replace entirely."""
        result = OntologyExtractionWorkflow._merge_config_defaults(
            {"nested": {"x": 1}},
            {"nested": None},
        )
        assert result == {"nested": None}


# =========================================================================
# ONT-14: _materialize_stage_defaults unit tests
# =========================================================================


class TestMaterializeStageDefaults:
    """Direct tests for OntologyExtractionWorkflow._materialize_stage_defaults()."""

    def test_base_model_input(self):
        class _Cfg(BaseModel):
            enabled: bool = True
            name: str = "test"

        result = OntologyExtractionWorkflow._materialize_stage_defaults(_Cfg())
        assert result == {"enabled": True, "name": "test"}

    def test_base_model_excludes_none(self):
        class _Cfg(BaseModel):
            enabled: bool = True
            optional: str | None = None

        result = OntologyExtractionWorkflow._materialize_stage_defaults(_Cfg())
        assert "optional" not in result
        assert result == {"enabled": True}

    def test_dict_input(self):
        result = OntologyExtractionWorkflow._materialize_stage_defaults(
            {"enabled": True, "model": "qwen"}
        )
        assert result == {"enabled": True, "model": "qwen"}

    def test_dict_input_immutable_copy(self):
        original = {"key": "val"}
        result = OntologyExtractionWorkflow._materialize_stage_defaults(original)
        result["key"] = "modified"
        assert original["key"] == "val"  # original unchanged

    def test_none_input(self):
        result = OntologyExtractionWorkflow._materialize_stage_defaults(None)
        assert result == {}

    def test_object_with_model_dump_method(self):
        class _Dumpable:
            def model_dump(self, exclude_none=True):
                return {"key": "value"}

        result = OntologyExtractionWorkflow._materialize_stage_defaults(_Dumpable())
        assert result == {"key": "value"}

    def test_object_model_dump_returns_mapping(self):
        """model_dump returns non-dict mapping → still accepted."""
        class _MappingDumpable:
            def model_dump(self, exclude_none=True):
                from collections.abc import Mapping
                class _CustomMap(Mapping):
                    def __getitem__(self, key):
                        return "val"
                    def __len__(self):
                        return 1
                    def __iter__(self):
                        return iter(["key"])
                return _CustomMap()

        result = OntologyExtractionWorkflow._materialize_stage_defaults(_MappingDumpable())
        assert result == {"key": "val"}

    def test_plain_object_no_model_dump(self):
        result = OntologyExtractionWorkflow._materialize_stage_defaults(42)
        assert result == {}

    def test_string_input(self):
        result = OntologyExtractionWorkflow._materialize_stage_defaults("not_a_mapping")
        assert result == {}


# =========================================================================
# ONT-14: _response_id unit tests
# =========================================================================


class TestResponseId:
    """Direct tests for OntologyExtractionWorkflow._response_id()."""

    def test_basic_format(self):
        result = OntologyExtractionWorkflow._response_id(
            job_id="job_1", paper_id="paper_1"
        )
        expected_hash = hashlib.sha1(b"paper_1").hexdigest()[:8]
        assert result == f"ontology_extraction_job_1_{expected_hash}"

    def test_with_suffix(self):
        result = OntologyExtractionWorkflow._response_id(
            job_id="job_1", paper_id="paper_1", suffix="extract"
        )
        expected_hash = hashlib.sha1(b"paper_1").hexdigest()[:8]
        assert result == f"ontology_extraction_job_1_{expected_hash}_extract"

    def test_with_audit_suffix(self):
        result = OntologyExtractionWorkflow._response_id(
            job_id="job_1", paper_id="paper_1", suffix="audit_0"
        )
        expected_hash = hashlib.sha1(b"paper_1").hexdigest()[:8]
        assert result == f"ontology_extraction_job_1_{expected_hash}_audit_0"

    def test_none_job_id(self):
        result = OntologyExtractionWorkflow._response_id(
            job_id=None, paper_id="paper_1"
        )
        expected_hash = hashlib.sha1(b"paper_1").hexdigest()[:8]
        assert result.startswith("ontology_extraction_unknown_job_")
        assert result.endswith(expected_hash)

    def test_empty_paper_id(self):
        result = OntologyExtractionWorkflow._response_id(
            job_id="job_1", paper_id=""
        )
        expected_hash = hashlib.sha1(b"").hexdigest()[:8]
        assert result == f"ontology_extraction_job_1_{expected_hash}"

    def test_deterministic(self):
        id1 = OntologyExtractionWorkflow._response_id(
            job_id="job_x", paper_id="paper_y"
        )
        id2 = OntologyExtractionWorkflow._response_id(
            job_id="job_x", paper_id="paper_y"
        )
        assert id1 == id2
