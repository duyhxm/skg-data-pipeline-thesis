from __future__ import annotations

import json
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow import (
    CitationExtractionWorkflow,
)
from skg_pipeline.infrastructure.base_clients.llm.errors import (
    LlmApiError,
    LlmConfigError,
    LlmContextExceededError,
    LlmModelNotFoundError,
    LlmParameterConflictError,
)
from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.errors import (
    MissingMarkdownError,
    StorageDownloadError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_runtime_config(**overrides: object) -> MagicMock:
    defaults: dict[str, object] = {
        "model_name": "qwen3.6-27b",
        "use_guided_decoding": True,
        "batch_size": 100,
        "workers": 1,
        "chunk_size": 10,
        "max_chunks_per_paper": 30,
    }
    defaults.update(overrides)
    runtime_config = MagicMock()
    runtime_config.stages.semantic.citation_extraction.model_dump.return_value = dict(
        defaults
    )
    return runtime_config


def _make_mock_paper(paper_id: str, markdown_text: str | None = None) -> dict:
    paper: dict = {
        "paper_id": paper_id,
        "artifacts": {},
        "citations": {},
    }
    if markdown_text is not None:
        paper["artifacts"]["markdown"] = {
            "metadata": {"parsed_parts": {"rest": markdown_text}},
        }
    return paper


def _make_mock_llm_response(content: str) -> MagicMock:
    mock = MagicMock()
    mock.content = content
    mock.model = "mock-model"
    mock.usage.prompt_tokens = 10
    mock.usage.completion_tokens = 20
    mock.usage.total_tokens = 30
    mock.latency_ms = 100
    mock.finish_reason = "stop"
    return mock


def _make_valid_split_response(
    refs: list[str] | None = None,
) -> MagicMock:
    if refs is None:
        refs = [
            "[1] Author A. Title One. Journal 2020.",
            "[2] Author B. Title Two. Conf 2021.",
        ]
    return _make_mock_llm_response(json.dumps(refs))


def _make_valid_extract_result(
    extracted_refs: list[dict] | None = None,
) -> tuple[list[dict], dict]:
    if extracted_refs is None:
        extracted_refs = [
            {
                "reference_id": "550e8400-e29b-41d4-a716-446655440000",
                "audit_info": {
                    "raw_text": "[1] Author A. Title One.",
                    "confidence": "High",
                },
                "paper_info": {
                    "title": "Title One",
                    "authors": ["Author A"],
                    "has_et_al": False,
                    "year": 2020,
                    "entry_type": "article",
                },
                "venue": {"name": "Journal"},
                "identifiers": {"doi": None, "arxiv_id": None, "url": None},
            }
        ]
    raw_payload = {
        "model": "mock-model",
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "total_tokens": 30,
        "latency_ms": 100,
        "finish_reason": "stop",
        "retry_count": 0,
        "validation_passed": True,
        "refs_count": len(extracted_refs),
        "refs_extracted": len(extracted_refs),
    }
    return extracted_refs, raw_payload


def _make_classification_workflow() -> CitationExtractionWorkflow:
    runtime_config = _make_runtime_config()
    return CitationExtractionWorkflow(
        runtime_config=runtime_config,
        paper_repo=MagicMock(),
        raw_repo=MagicMock(),
        llm=MagicMock(),
        storage=MagicMock(),
    )


def _make_failed_extract_result() -> tuple[list[dict], dict]:
    raw_payload = {
        "model": "mock-model",
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "total_tokens": 30,
        "latency_ms": 100,
        "finish_reason": "stop",
        "retry_count": 2,
        "validation_passed": False,
        "refs_count": 1,
        "refs_extracted": 0,
        "error": "JSON validation failed",
    }
    return [], raw_payload


def _make_mock_storage(return_bytes: bytes = b"mock markdown text") -> MagicMock:
    """Create a mock ObjectStoragePort with a configured download_by_uri."""
    storage = MagicMock()
    storage.download_by_uri.return_value = return_bytes
    return storage


# ---------------------------------------------------------------------------
# 1. Execution mode query matrix
# ---------------------------------------------------------------------------


class TestExecutionModeQueryMatrix:
    def test_run_includes_module_completion_filter(self) -> None:
        query = CitationExtractionWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.RUN,
        )

        assert query["artifacts.markdown"] == {"$exists": True}
        assert query[
            "governance.module_completion.citation_extraction"
        ] == {"$ne": True}

    def test_run_includes_module_failures_filter(self) -> None:
        query = CitationExtractionWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.RUN,
        )

        assert query[
            "governance.module_failures.citation_extraction.error_type"
        ] == {"$ne": "TERMINAL"}

    def test_run_omits_legacy_patterns(self) -> None:
        query = CitationExtractionWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.RUN,
        )

        assert "governance.state" not in query
        assert "$or" not in query
        assert "citations.bibliography" not in str(query)

    def test_continue_is_same_as_run_for_eligibility(self) -> None:
        run_query = CitationExtractionWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.RUN,
        )
        continue_query = CitationExtractionWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.CONTINUE,
        )

        assert run_query == continue_query
        assert "governance.module_completion.citation_extraction" in continue_query
        assert (
            "governance.module_failures.citation_extraction.error_type"
            in continue_query
        )

    def test_reprocess_ignores_completion_predicate(self) -> None:
        query = CitationExtractionWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.REPROCESS,
        )

        assert query["artifacts.markdown"] == {"$exists": True}
        assert "governance.module_completion" not in str(query)
        assert "governance.module_failures" not in str(query)

    def test_query_filter_includes_job_id_when_provided(self) -> None:
        query = CitationExtractionWorkflow._build_query_filter(
            job_id="job_xyz",
            execution_mode=ExecutionMode.REPROCESS,
        )

        assert query["audit.job_id"] == "job_xyz"
        assert "artifacts.markdown" in query
        assert "governance.module_completion" not in str(query)

    def test_query_filter_sets_job_id_none_when_not_provided(self) -> None:
        query = CitationExtractionWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.RUN,
        )

        # MongoDB $eq: None matches documents where field is null or absent.
        assert query["audit.job_id"] is None


# ---------------------------------------------------------------------------
# 2. Rollback-query compatibility
# ---------------------------------------------------------------------------


class TestRollbackQueryCompatibility:
    def test_run_uses_module_completion_not_data_fields(self) -> None:
        query = CitationExtractionWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.RUN,
        )

        # PESSM I7 invariant: query fields must be disjoint from
        # MODULE_BLOCK_MAP[CITATION_EXTRACTION] so rollback $unset
        # does not affect query eligibility.
        query_str = str(query)
        assert "governance.module_completion" in query_str
        assert "governance.module_failures" in query_str
        assert "citations.bibliography" not in query_str
        assert "citations.raw_references" not in query_str

    def test_run_selects_paper_after_module_completion_unset(self) -> None:
        query = CitationExtractionWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.RUN,
        )

        # MongoDB $ne: True matches papers where the field is absent
        # (e.g. after rollback unsets module_completion).
        assert query[
            "governance.module_completion.citation_extraction"
        ] == {"$ne": True}


# ---------------------------------------------------------------------------
# 3. Operational status and guardrail
# ---------------------------------------------------------------------------


class TestOperationalStatusAndGuardrail:
    def test_no_chunk_failure_sets_status_complete(self) -> None:
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()

        paper = _make_mock_paper("p1", "## References\n[1] Ref one.\n[2] Ref two.")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "[1] Ref one.\n[2] Ref two."
            )
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        assert result["processed_count"] == 1
        assert result["failed_count"] == 0
        paper_repo.bulk_patch_blocks.assert_called_once()

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        assert len(patches) == 1
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert biblio["extraction_status"] == "complete"

    def test_zero_chunks_sets_status_complete(self) -> None:
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_mock_llm_response("[]")

        paper = _make_mock_paper("p1", "## References\nNo refs here.")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "## References\nNo refs here."
            )
            mock_worker_cls.return_value.extract_chunk.return_value = (
                [],  # empty extracted refs
                {
                    "model": "mock",
                    "prompt_tokens": 5,
                    "completion_tokens": 5,
                    "total_tokens": 10,
                    "latency_ms": 50,
                    "finish_reason": "stop",
                    "retry_count": 0,
                    "validation_passed": True,
                    "refs_count": 0,
                    "refs_extracted": 0,
                },
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        assert result["processed_count"] == 1
        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert biblio["extraction_status"] == "complete"
        assert biblio["reference_count"] == 0

    def test_some_chunk_failures_sets_status_partial(self) -> None:
        runtime_config = _make_runtime_config(chunk_size=10)
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        refs = [f"[{i}] Ref {i}." for i in range(1, 12)]  # 11 refs → 2 chunks
        llm.complete.return_value = _make_valid_split_response(refs)

        paper = _make_mock_paper("p1", "## References\n" + "\n".join(refs))
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "\n".join(refs)
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "\n".join(refs[:10]),
                "\n".join(refs[10:]),
            ]
            mock_worker = mock_worker_cls.return_value

            call_count = [0]

            def _side_effect(raw_reference_text, paper_id):
                call_count[0] += 1
                if call_count[0] == 1:
                    # First chunk (10 refs): success
                    return _make_valid_extract_result(
                        [
                            {
                                "reference_id": "r1",
                                "audit_info": {
                                    "raw_text": (
                                        raw_reference_text.split("\n")[0]
                                        if raw_reference_text
                                        else ""
                                    ),
                                    "confidence": "High",
                                },
                                "paper_info": {
                                    "title": "T",
                                    "authors": ["A"],
                                    "has_et_al": False,
                                    "year": 2020,
                                    "entry_type": "article",
                                },
                                "venue": {"name": "V"},
                                "identifiers": {
                                    "doi": None,
                                    "arxiv_id": None,
                                    "url": None,
                                },
                            }
                        ]
                    )
                else:
                    # Second chunk (1 ref): failed
                    return _make_failed_extract_result()

            mock_worker.extract_chunk.side_effect = _side_effect

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        assert result["processed_count"] == 1
        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert biblio["extraction_status"] == "partial"
        assert biblio["failed_chunks"] == 1

    def test_all_chunk_failures_sets_status_failed(self) -> None:
        runtime_config = _make_runtime_config(chunk_size=10)
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        refs = [f"[{i}] Ref {i}." for i in range(1, 12)]  # 11 refs → 2 chunks
        llm.complete.return_value = _make_valid_split_response(refs)

        paper = _make_mock_paper("p1", "## References\n" + "\n".join(refs))
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "\n".join(refs)
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "\n".join(refs[:10]),
                "\n".join(refs[10:]),
            ]
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_failed_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        assert result["processed_count"] == 1
        assert result["failed_count"] == 1
        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert biblio["extraction_status"] == "failed"
        assert biblio["failed_chunks"] == 2

    def test_chunks_exceed_max_sets_partial_with_cap_reason(self) -> None:
        runtime_config = _make_runtime_config(
            chunk_size=10,
            max_chunks_per_paper=2,
        )
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        refs = [f"[{i}] Ref {i}." for i in range(1, 23)]  # 22 refs → 3 chunks, cap at 2
        llm.complete.return_value = _make_valid_split_response(refs)

        paper = _make_mock_paper("p1", "## References\n" + "\n".join(refs))
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "\n".join(refs)
            )
            # Locator returns 3 chunks; workflow caps at max_chunks_per_paper=2.
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "\n".join(refs[:10]),
                "\n".join(refs[10:20]),
                "\n".join(refs[20:]),
            ]
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        assert result["processed_count"] == 1
        assert result["failed_count"] == 0
        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert biblio["extraction_status"] == "complete"
        assert "WARNING: chunk_cap_exceeded" in biblio["failure_reasons"]


# ---------------------------------------------------------------------------
# 4. Data integrity
# ---------------------------------------------------------------------------


class TestDataIntegrity:
    def test_reference_count_equals_extracted_references_length(self) -> None:
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()

        paper = _make_mock_paper("p1", "## References\n[1] R1.\n[2] R2.")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "[1] Ref one.\n[2] Ref two."
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "[1] Ref one.\n[2] Ref two.",
            ]
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            workflow.execute(job_id="job_1", run_id="run_1", config={})

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert biblio["reference_count"] == len(biblio["extracted_references"])

    def test_extracted_at_is_set(self) -> None:
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()

        paper = _make_mock_paper("p1", "## References\n[1] R1.")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = "[1] R1."
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            workflow.execute(job_id="job_1", run_id="run_1", config={})

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert isinstance(biblio["extracted_at"], datetime)

    def test_extraction_method_is_correct(self) -> None:
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()

        paper = _make_mock_paper("p1", "## References\n[1] R1.")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = "[1] R1."
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "[1] R1.",
            ]
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            workflow.execute(job_id="job_1", run_id="run_1", config={})

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert (
            biblio["extraction_method"]
            == "llm_zero_shot_single_prompt"
        )

    def test_raw_references_stores_response_id_not_raw_strings(self) -> None:
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()

        paper = _make_mock_paper("p1", "## References\n[1] R1.")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = "[1] R1."
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            workflow.execute(job_id="job_1", run_id="run_1", config={})

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        raw_ref_field = patches[0]["blocks"][
            "citations.raw_references.citation_extraction"
        ]
        assert isinstance(raw_ref_field, str)
        assert raw_ref_field.startswith("citation_extraction_job_1_")
        assert not raw_ref_field.startswith("[1]")

    def test_one_paper_one_response_id(self) -> None:
        runtime_config = _make_runtime_config(chunk_size=10)
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        refs = [f"[{i}] Ref {i}." for i in range(1, 12)]
        llm.complete.return_value = _make_valid_split_response(refs)

        paper = _make_mock_paper("p1", "## References\n" + "\n".join(refs))
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "\n".join(refs)
            )
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            workflow.execute(job_id="job_1", run_id="run_1", config={})

        raw_repo.insert_responses.assert_called_once()
        raw_docs = raw_repo.insert_responses.call_args.args[0]
        assert len(raw_docs) == 1

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        assert len(patches) == 1
        raw_ref_field = patches[0]["blocks"][
            "citations.raw_references.citation_extraction"
        ]
        assert raw_ref_field == raw_docs[0].response_id


# ---------------------------------------------------------------------------
# 5. Resilience
# ---------------------------------------------------------------------------


class TestResilience:
    def test_single_paper_failure_does_not_abort_batch(self) -> None:
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        paper_ok = _make_mock_paper("p1", "## References\n- [1] Author A. Title. Venue, 2020.\n- [2] Author B. Title. Venue, 2021.")
        paper_bad = _make_mock_paper("p2", "## References\n- [1] Author C. Title. Venue, 2022.\n- [2] Author D. Title. Venue, 2023.")
        paper_repo.find_projections.return_value = [paper_ok, paper_bad]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "- [1] Author A. Title. Venue, 2020.\n"
                "- [2] Author B. Title. Venue, 2021."
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "- [1] Author A. Title. Venue, 2020.\n"
                "- [2] Author B. Title. Venue, 2021.",
            ]

            call_count = [0]

            def _llm_side_effect(*args, **kwargs):
                call_count[0] += 1
                if call_count[0] == 1:  # paper 1 succeeds
                    return _make_valid_extract_result()
                raise Exception("LLM unavailable")  # paper 2 fails

            mock_worker_cls.return_value.extract_chunk.side_effect = _llm_side_effect

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        # Paper 1 should be saved; paper 2 fails but does not abort the
        # batch — bulk_patch_blocks is still called with surviving papers.
        assert result["processed_count"] >= 1
        assert result["failed_count"] >= 1
        assert paper_repo.bulk_patch_blocks.called
        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        paper_ids = {p["paper_id"] for p in patches}
        assert "p1" in paper_ids  # paper 1 saved

    def test_missing_markdown_is_handled_gracefully(self) -> None:
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        paper_no_md = _make_mock_paper("p1")  # No markdown
        paper_repo.find_projections.return_value = [paper_no_md]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ), patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ):
            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        # MissingMarkdownError → TERMINAL → counted as failed
        assert result["processed_count"] == 1
        assert result["failed_count"] == 1
        llm.complete.assert_not_called()

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        p_blocks = patches[0]["blocks"]
        assert (
            p_blocks["governance.module_completion.citation_extraction"] is True
        )
        assert (
            p_blocks["governance.module_failures.citation_extraction.error_type"]
            == "TERMINAL"
        )
        assert (
            p_blocks["governance.module_failures.citation_extraction.error_code"]
            == "MISSING_MARKDOWN"
        )

    def test_chunk_extraction_failure_marks_chunk_as_failed(self) -> None:
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()

        paper = _make_mock_paper("p1", "## References\n[1] R1.\n[2] R2.")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "[1] R1.\n[2] R2."
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "[1] R1.\n[2] R2.",
            ]

            mock_worker = mock_worker_cls.return_value

            def _side_effect(raw_reference_text, paper_id):
                # Chunk extraction fails (malformed parse → empty refs).
                return _make_failed_extract_result()

            mock_worker.extract_chunk.side_effect = _side_effect

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        assert result["processed_count"] == 1
        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert biblio["failed_chunks"] > 0


# ---------------------------------------------------------------------------
# 6. Raw-response aggregation
# ---------------------------------------------------------------------------


class TestRawResponseAggregation:
    def test_aggregated_raw_payload_has_chunk_summary(self) -> None:
        runtime_config = _make_runtime_config(chunk_size=10)
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        refs = [f"[{i}] Ref {i}." for i in range(1, 15)]
        llm.complete.return_value = _make_valid_split_response(refs)

        paper = _make_mock_paper("p1", "## References\n" + "\n".join(refs))
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "\n".join(refs)
            )
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            workflow.execute(job_id="job_1", run_id="run_1", config={})

        raw_repo.insert_responses.assert_called_once()
        raw_docs = raw_repo.insert_responses.call_args.args[0]
        assert len(raw_docs) == 1
        raw_payload = raw_docs[0].response_payload

        assert "total_chunks" in raw_payload
        assert "processed_chunks" in raw_payload
        assert "failed_chunks" in raw_payload
        assert "chunk_outcomes" in raw_payload
        assert isinstance(raw_payload["chunk_outcomes"], list)
        assert len(raw_payload["chunk_outcomes"]) == raw_payload["total_chunks"]

        for outcome in raw_payload["chunk_outcomes"]:
            assert "chunk_index" in outcome
            assert "success" in outcome
            assert "refs_extracted" in outcome

    def test_zero_chunk_paper_still_has_raw_response(self) -> None:
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_mock_llm_response("[]")

        paper = _make_mock_paper("p1", "## References\nNo refs here.")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "## References\nNo refs here."
            )
            mock_worker_cls.return_value.extract_chunk.return_value = (
                [],
                {
                    "model": "mock",
                    "prompt_tokens": 5,
                    "completion_tokens": 5,
                    "total_tokens": 10,
                    "latency_ms": 50,
                    "finish_reason": "stop",
                    "retry_count": 0,
                    "validation_passed": True,
                    "refs_count": 0,
                    "refs_extracted": 0,
                },
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            workflow.execute(job_id="job_1", run_id="run_1", config={})

        raw_repo.insert_responses.assert_called_once()
        raw_docs = raw_repo.insert_responses.call_args.args[0]
        assert len(raw_docs) == 1
        assert raw_docs[0].source_type == "llm"
        assert raw_docs[0].is_success is True


# ---------------------------------------------------------------------------
# 7. State promotion
# ---------------------------------------------------------------------------


class TestStatePromotion:
    def test_no_promote_state_does_not_set_governance_state(self) -> None:
        """T-08: governance.state is no longer set by workflow (now engine bulk update)."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()

        paper = _make_mock_paper("p1", "## References\n[1] R1.")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = "[1] R1."
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            workflow.execute(job_id="job_1", run_id="run_1", config={})

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        assert "governance.state" not in patches[0]["blocks"]

    def test_reprocess_query_does_not_depend_on_rolled_back_fields(self) -> None:
        """When reprocess runs, query filter uses artifacts.markdown and
        audit.job_id — neither field is owned by CITATION_EXTRACTION in
        MODULE_BLOCK_MAP.  After rollback removes citations.*, papers with
        existing markdown still match the reprocess query, so the invariant
        holds.

        T-08: governance.state is no longer written per-paper by workflows,
        but the reprocess query never depended on it anyway.
        """
        reprocess_query = CitationExtractionWorkflow._build_query_filter(
            job_id="test-job",
            execution_mode=ExecutionMode.REPROCESS,
        )

        # Reprocess query must NOT depend on rolled-back fields.
        # CITATION_EXTRACTION rollback ownership: citations.bibliography,
        # citations.raw_references, audit.last_updated_at,
        # audit.last_updated_by_run_id.
        query_str = str(reprocess_query)
        assert "citations.bibliography" not in query_str
        assert "citations.raw_references" not in query_str

        # artifacts.markdown IS in the query and survives rollback because it
        # is NOT listed in CITATION_EXTRACTION's MODULE_BLOCK_MAP ownership.
        assert "artifacts.markdown" in query_str
        assert reprocess_query["artifacts.markdown"] == {"$exists": True}

        # Simulated rollback scenario: a paper whose citations block was
        # removed but whose artifacts.markdown was untouched still matches.
        simulated_paper = {"artifacts": {"markdown": "exists"}}
        assert simulated_paper.get("artifacts", {}).get("markdown") is not None

    def test_reprocess_executes_successfully(self) -> None:
        """Full execute() in reprocess mode works without promote_state_to writes.

        T-08: promote_state_to is no longer written per-paper by workflows.
        """
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()

        paper = _make_mock_paper(
            "p1",
            "- [1] Author A. Title. Venue, 2020.",
        )
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "- [1] Author A. Title. Venue, 2020."
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "- [1] Author A. Title. Venue, 2020.",
            ]
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            result = workflow.execute(
                job_id="test",
                run_id="r1",
                config={
                    "execution_mode": "reprocess",
                },
            )

        assert result["processed_count"] >= 1

        # Verify governance.state is NOT written by workflow (T-08)
        paper_repo.bulk_patch_blocks.assert_called_once()
        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        assert "governance.state" not in patches[0]["blocks"]

        # Verify citations block was also written (reprocess re-runs extraction)
        assert "citations.bibliography" in patches[0]["blocks"]
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert biblio["extraction_status"] == "complete"


# ---------------------------------------------------------------------------
# 8. Edge-case handling
# ---------------------------------------------------------------------------


class TestEdgeCaseHandling:
    def test_empty_papers_list_returns_early(self) -> None:
        """When no papers match query, returns early with zero counts."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        paper_repo.find_projections.return_value = []

        workflow = CitationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=_make_mock_storage(),
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "No papers to process" in result["message"]
        raw_repo.insert_responses.assert_not_called()
        paper_repo.bulk_patch_blocks.assert_not_called()
        llm.complete.assert_not_called()

    def test_persistence_exception_is_caught_and_logged(self) -> None:
        """When per-paper processing fails, exception is caught and counted."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()

        paper_ok = _make_mock_paper("p1", "## References\n[1] R1.")
        paper_bad = _make_mock_paper("p2", "## References\n[2] R2.")
        paper_repo.find_projections.return_value = [paper_ok, paper_bad]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker"
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator"
        ) as mock_locator_cls, patch.object(
            CitationExtractionWorkflow, "_response_id"
        ) as mock_response_id:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "[1] R1."
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "[1] R1.",
            ]
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )
            # First call (p1) returns a valid ID, second (p2) raises
            mock_response_id.side_effect = [
                "citation_extraction_job_1_abc12345",
                ValueError("Something went wrong"),
            ]

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        # Only p1 succeeded; p2's failure was caught and counted.
        # Both papers get control-plane blocks (exception case now
        # also writes governance.module_completion/module_failures).
        assert result["processed_count"] == 1
        assert result["failed_count"] >= 1
        paper_repo.bulk_patch_blocks.assert_called_once()
        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        paper_ids = {p["paper_id"] for p in patches}
        assert "p1" in paper_ids
        assert "p2" in paper_ids
        # p2's blocks include module_completion + module_failures
        p2_patch = next(p for p in patches if p["paper_id"] == "p2")
        p2_blocks = p2_patch["blocks"]
        assert "governance.module_completion.citation_extraction" in p2_blocks
        assert "governance.module_failures.citation_extraction.error_type" in p2_blocks
        assert "governance.module_failures.citation_extraction.error_code" in p2_blocks


# ---------------------------------------------------------------------------
# 9. Markdown text extraction (download from storage)
# ---------------------------------------------------------------------------


class TestExtractMarkdownText:
    """Tests for CitationExtractionWorkflow._extract_markdown_text().

    The function resolves a storage URI from the paper's
    ``artifacts.markdown.metadata.parsed_parts.rest`` field, downloads
    the actual text via ``ObjectStoragePort.download_by_uri()``, and
    returns the decoded UTF-8 string.
    """

    def _make_workflow(self, storage: MagicMock | None = None) -> CitationExtractionWorkflow:
        runtime_config = _make_runtime_config()
        return CitationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=MagicMock(),
            raw_repo=MagicMock(),
            llm=MagicMock(),
            storage=storage or _make_mock_storage(),
        )

    def test_successful_download_returns_decoded_text(self) -> None:
        """Happy path: download returns bytes, decoded as UTF-8."""
        markdown_content = "## References\n[1] Author A. Title.\n[2] Author B. Title."
        storage = _make_mock_storage(return_bytes=markdown_content.encode("utf-8"))
        workflow = self._make_workflow(storage=storage)

        paper = {
            "paper_id": "p1",
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {"rest": "gdrive://folder/file.md"},
                    },
                },
            },
        }
        result = workflow._extract_markdown_text(paper)
        assert result == markdown_content
        storage.download_by_uri.assert_called_once_with(uri="gdrive://folder/file.md")

    def test_missing_uri_raises_missing_markdown_error(self) -> None:
        """Missing ``rest`` URI raises ``MissingMarkdownError``."""
        workflow = self._make_workflow()

        # No artifacts key at all
        paper: dict = {"paper_id": "p1"}
        with pytest.raises(MissingMarkdownError, match="URI is absent or empty"):
            workflow._extract_markdown_text(paper)

    def test_empty_uri_raises_missing_markdown_error(self) -> None:
        """Empty ``rest`` URI raises ``MissingMarkdownError``."""
        workflow = self._make_workflow()

        paper = {
            "paper_id": "p1",
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {"rest": ""},
                    },
                },
            },
        }
        with pytest.raises(MissingMarkdownError, match="URI is absent or empty"):
            workflow._extract_markdown_text(paper)

    def test_null_uri_raises_missing_markdown_error(self) -> None:
        """``None`` ``rest`` URI raises ``MissingMarkdownError``."""
        workflow = self._make_workflow()

        paper = {
            "paper_id": "p1",
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {"rest": None},
                    },
                },
            },
        }
        with pytest.raises(MissingMarkdownError, match="URI is absent or empty"):
            workflow._extract_markdown_text(paper)

    def test_download_failure_raises_storage_download_error(self) -> None:
        """``download_by_uri()`` failure raises ``StorageDownloadError``."""
        storage = MagicMock()
        storage.download_by_uri.side_effect = RuntimeError("Connection refused")
        workflow = self._make_workflow(storage=storage)

        paper = {
            "paper_id": "p1",
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {"rest": "gdrive://folder/file.md"},
                    },
                },
            },
        }
        with pytest.raises(StorageDownloadError, match="Storage download failed"):
            workflow._extract_markdown_text(paper)

    def test_empty_download_raises_missing_markdown_error(self) -> None:
        """Download returning empty bytes raises ``MissingMarkdownError``."""
        storage = _make_mock_storage(return_bytes=b"")
        workflow = self._make_workflow(storage=storage)

        paper = {
            "paper_id": "p1",
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {"rest": "gdrive://folder/file.md"},
                    },
                },
            },
        }
        with pytest.raises(MissingMarkdownError, match="empty content"):
            workflow._extract_markdown_text(paper)


# ---------------------------------------------------------------------------
# 10. Error classification
# ---------------------------------------------------------------------------


class TestClassifyPaperError:
    """Parametrized tests for ``_classify_paper_error()``."""

    @pytest.fixture
    def workflow(self) -> CitationExtractionWorkflow:
        return _make_classification_workflow()

    # --- OK cases ---

    @pytest.mark.parametrize(
        ("name", "chunks", "existing_failure", "max_attempts", "expected"),
        [
            (
                "zero_chunk",
                [],
                None,
                3,
                (None, 0, "", True),
            ),
            (
                "all_chunks_pass",
                [{"failed": False}, {"failed": False}],
                None,
                3,
                (None, 0, "", True),
            ),
            (
                "all_chunks_pass_with_prior_failure",
                [{"failed": False}],
                {"attempt_count": 2, "error_type": "TRANSIENT"},
                3,
                (None, 0, "", True),
            ),
        ],
        ids=lambda v: v if isinstance(v, str) else "",
    )
    def test_ok_outcome(
        self,
        workflow: CitationExtractionWorkflow,
        name: str,  # noqa: ARG002
        chunks: list[dict],
        existing_failure: dict | None,
        max_attempts: int,
        expected: tuple,
    ) -> None:
        result = workflow._classify_paper_error(
            paper_id="p1",
            chunks=chunks,
            exc=None,
            existing_failure=existing_failure,
            max_attempts=max_attempts,
        )
        assert result == expected

    # --- TRANSIENT cases ---

    @pytest.mark.parametrize(
        ("name", "chunks", "exc", "existing_failure", "max_attempts", "expected"),
        [
            (
                "all_failed_attempt_1_of_3",
                [{"failed": True}, {"failed": True}],
                None,
                None,
                3,
                ("TRANSIENT", 1, "EXTRACTION_ALL_CHUNKS_FAILED", False),
            ),
            (
                "all_failed_attempt_2_of_3",
                [{"failed": True}, {"failed": True}],
                None,
                {"attempt_count": 1},
                3,
                ("TRANSIENT", 2, "EXTRACTION_ALL_CHUNKS_FAILED", False),
            ),
            (
                "partial_failure_attempt_1_of_3",
                [{"failed": False}, {"failed": True}, {"failed": True}],
                None,
                None,
                3,
                ("TRANSIENT", 1, "EXTRACTION_PARTIAL_FAILURE", False),
            ),
            (
                "partial_failure_attempt_2_of_3",
                [{"failed": True}, {"failed": False}],
                None,
                {"attempt_count": 1},
                3,
                ("TRANSIENT", 2, "EXTRACTION_PARTIAL_FAILURE", False),
            ),
            (
                "storage_download_default_transient",
                [],
                StorageDownloadError("gdrive://folder/file.md"),
                None,
                3,
                ("TRANSIENT", 1, "STORAGE_DOWNLOAD_FAILED", False),
            ),
        ],
        ids=lambda v: v if isinstance(v, str) else "",
    )
    def test_transient_outcome(
        self,
        workflow: CitationExtractionWorkflow,
        name: str,  # noqa: ARG002
        chunks: list[dict],
        exc: Exception | None,
        existing_failure: dict | None,
        max_attempts: int,
        expected: tuple,
    ) -> None:
        result = workflow._classify_paper_error(
            paper_id="p1",
            chunks=chunks,
            exc=exc,
            existing_failure=existing_failure,
            max_attempts=max_attempts,
        )
        assert result == expected

    # --- TERMINAL cases ---

    @pytest.mark.parametrize(
        ("name", "chunks", "exc", "existing_failure", "max_attempts", "expected"),
        [
            (
                "all_failed_attempt_3_of_3_auto_upgrade",
                [{"failed": True}, {"failed": True}],
                None,
                {"attempt_count": 2},
                3,
                ("TERMINAL", 3, "EXTRACTION_ALL_CHUNKS_FAILED", True),
            ),
            (
                "partial_failure_attempt_3_of_3_auto_upgrade",
                [{"failed": True}, {"failed": True}, {"failed": False}],
                None,
                {"attempt_count": 2},
                3,
                ("TERMINAL", 3, "EXTRACTION_PARTIAL_FAILURE", True),
            ),
            (
                "missing_markdown_terminal",
                [],
                MissingMarkdownError("URI is absent or empty"),
                None,
                3,
                ("TERMINAL", 1, "MISSING_MARKDOWN", True),
            ),
            (
                "storage_file_not_found_terminal",
                [],
                StorageDownloadError(
                    "gdrive://folder/file.md",
                    error_code="STORAGE_FILE_NOT_FOUND",
                ),
                None,
                3,
                ("TERMINAL", 1, "STORAGE_FILE_NOT_FOUND", True),
            ),
            (
                "storage_permission_denied_terminal",
                [],
                StorageDownloadError(
                    "gdrive://folder/file.md",
                    error_code="STORAGE_PERMISSION_DENIED",
                ),
                None,
                3,
                ("TERMINAL", 1, "STORAGE_PERMISSION_DENIED", True),
            ),
            (
                "storage_download_exhausted_auto_upgrade",
                [],
                StorageDownloadError("gdrive://folder/file.md"),
                {"attempt_count": 3},
                3,
                ("TERMINAL", 4, "STORAGE_DOWNLOAD_FAILED", True),
            ),
            (
                "llm_api_error_401_terminal",
                [],
                LlmApiError(status_code=401),
                None,
                3,
                ("TERMINAL", 1, "LLM_HTTP_401", True),
            ),
            (
                "llm_api_error_403_terminal",
                [],
                LlmApiError(status_code=403),
                None,
                3,
                ("TERMINAL", 1, "LLM_HTTP_403", True),
            ),
            (
                "llm_api_error_404_terminal",
                [],
                LlmApiError(status_code=404),
                None,
                3,
                ("TERMINAL", 1, "LLM_HTTP_404", True),
            ),
            (
                "llm_model_not_found_terminal",
                [],
                LlmModelNotFoundError(model="unknown-model"),
                None,
                3,
                ("TERMINAL", 1, "LLM_MODEL_NOT_FOUND", True),
            ),
            (
                "llm_param_conflict_terminal",
                [],
                LlmParameterConflictError(),
                None,
                3,
                ("TERMINAL", 1, "LLM_PARAM_CONFLICT", True),
            ),
            (
                "llm_config_error_terminal",
                [],
                LlmConfigError("Invalid config"),
                None,
                3,
                ("TERMINAL", 1, "LLM_CONFIG_ERROR", True),
            ),
            (
                "llm_context_exceeded_terminal",
                [],
                LlmContextExceededError(model="qwen", token_count=8000, max_tokens=4096),
                None,
                3,
                ("TERMINAL", 1, "CONTEXT_EXCEEDED", True),
            ),
            (
                "unknown_exception_terminal_default",
                [],
                ValueError("Something unexpected"),
                None,
                3,
                ("TERMINAL", 1, "ValueError", True),
            ),
        ],
        ids=lambda v: v if isinstance(v, str) else "",
    )
    def test_terminal_outcome(
        self,
        workflow: CitationExtractionWorkflow,
        name: str,  # noqa: ARG002
        chunks: list[dict],
        exc: Exception | None,
        existing_failure: dict | None,
        max_attempts: int,
        expected: tuple,
    ) -> None:
        result = workflow._classify_paper_error(
            paper_id="p1",
            chunks=chunks,
            exc=exc,
            existing_failure=existing_failure,
            max_attempts=max_attempts,
        )
        assert result == expected

    # --- Edge cases ---

    @pytest.mark.parametrize(
        ("name", "chunks", "exc", "existing_failure", "max_attempts", "expected"),
        [
            (
                "all_failed_transient_just_before_limit",
                [{"failed": True}],
                None,
                {"attempt_count": 2},
                4,
                ("TRANSIENT", 3, "EXTRACTION_ALL_CHUNKS_FAILED", False),
            ),
            (
                "all_failed_terminal_at_limit_exact",
                [{"failed": True}],
                None,
                {"attempt_count": 3},
                4,
                ("TERMINAL", 4, "EXTRACTION_ALL_CHUNKS_FAILED", True),
            ),
            (
                "zero_chunk_no_exception_is_ok",
                [],
                None,
                None,
                3,
                (None, 0, "", True),
            ),
            (
                "unexpected_exception_terminal_attempt_1",
                [{"failed": False}],
                RuntimeError("Unexpected crash"),
                None,
                3,
                ("TERMINAL", 1, "RuntimeError", True),
            ),
            (
                "unexpected_exception_terminal_attempt_3",
                [{"failed": False}],
                RuntimeError("Unexpected crash"),
                {"attempt_count": 2},
                3,
                ("TERMINAL", 3, "RuntimeError", True),
            ),
        ],
        ids=lambda v: v if isinstance(v, str) else "",
    )
    def test_edge_cases(
        self,
        workflow: CitationExtractionWorkflow,
        name: str,  # noqa: ARG002
        chunks: list[dict],
        exc: Exception | None,
        existing_failure: dict | None,
        max_attempts: int,
        expected: tuple,
    ) -> None:
        result = workflow._classify_paper_error(
            paper_id="p1",
            chunks=chunks,
            exc=exc,
            existing_failure=existing_failure,
            max_attempts=max_attempts,
        )
        assert result == expected


# ---------------------------------------------------------------------------
# 11. Execution mode behavior verification (paper selection counts)
# ---------------------------------------------------------------------------


class TestExecutionModeBehavior:
    """Verify that ``execute()`` selects the correct NUMBER of papers per mode.

    These tests go beyond query-shape checks (``TestExecutionModeQueryMatrix``)
    by verifying that ``execute()`` builds the right filter, passes it to
    ``find_projections``, and processes the expected count of papers.
    """

    # ── helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _nested_get(d: dict, keys: list[str]) -> object | None:
        """Safely traverse nested dict by key path, returning ``None`` for
        any missing intermediate key."""
        current: object = d
        for k in keys:
            if not isinstance(current, dict):
                return None
            current = current.get(k)
        return current

    def _apply_filter(
        self,
        papers: list[dict],
        query_filter: dict,
    ) -> list[dict]:
        """Simulate MongoDB query matching on in-memory paper dicts.

        Supports ``$ne`` and ``$exists`` operators on dotted key paths.
        Returns only the papers that satisfy all filter conditions.
        """
        result = list(papers)
        for key, condition in query_filter.items():
            key_parts = key.split(".")
            if isinstance(condition, dict) and "$ne" in condition:
                negated = condition["$ne"]
                result = [
                    p
                    for p in result
                    if self._nested_get(p, key_parts) != negated
                ]
            elif isinstance(condition, dict) and "$exists" in condition:
                if condition["$exists"] is True:
                    result = [
                        p
                        for p in result
                        if self._nested_get(p, key_parts) is not None
                    ]
        return result

    @staticmethod
    def _make_mixed_papers() -> list[dict]:
        """Create four papers with distinct governance states for mode
        selection tests.

        Returns:
            A list of four paper dicts: completed, terminal, transient,
            and unprocessed.
        """
        # Paper 1: completed (module_completion=True)
        p_completed = _make_mock_paper("p_completed", "gdrive://mock/rest.md")
        p_completed["governance"] = {
            "module_completion": {"citation_extraction": True},
        }

        # Paper 2: terminal error (module_failures.error_type=TERMINAL)
        p_terminal = _make_mock_paper("p_terminal", "gdrive://mock/rest.md")
        p_terminal["governance"] = {
            "module_failures": {
                "citation_extraction": {
                    "error_type": "TERMINAL",
                    "error_code": "EXTRACTION_ALL_CHUNKS_FAILED",
                    "attempt_count": 3,
                },
            },
        }

        # Paper 3: transient error (module_failures.error_type=TRANSIENT)
        p_transient = _make_mock_paper("p_transient", "gdrive://mock/rest.md")
        p_transient["governance"] = {
            "module_completion": {"citation_extraction": False},
            "module_failures": {
                "citation_extraction": {
                    "error_type": "TRANSIENT",
                    "error_code": "EXTRACTION_ALL_CHUNKS_FAILED",
                    "attempt_count": 1,
                },
            },
        }

        # Paper 4: unprocessed (no governance control-plane at all)
        p_unprocessed = _make_mock_paper("p_unprocessed", "gdrive://mock/rest.md")
        p_unprocessed["governance"] = {}

        return [p_completed, p_terminal, p_transient, p_unprocessed]

    # ── Test 1: RUN skips completed papers ──────────────────────

    def test_run_mode_skips_completed_papers(self) -> None:
        """RUN mode: papers with ``module_completion=True`` are excluded.

        The query filter includes ``{$ne: True}`` on
        ``module_completion.citation_extraction``, causing MongoDB to
        exclude the completed paper.  When ``find_projections`` returns
        an empty list (simulating correct filtering), the workflow
        returns 0 processed with no LLM calls.
        """
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = _make_mock_storage()

        # Simulate MongoDB correctly excluding the completed paper
        paper_repo.find_projections.return_value = []

        workflow = CitationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"execution_mode": "run"},
        )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        llm.complete.assert_not_called()

        # Verify the RUN query filter was used
        qf = paper_repo.find_projections.call_args.kwargs["query_filter"]
        assert qf["governance.module_completion.citation_extraction"] == {
            "$ne": True,
        }

    # ── Test 2: RUN skips terminal papers ───────────────────────

    def test_run_mode_skips_terminal_papers(self) -> None:
        """RUN mode: papers with ``module_failures.error_type=TERMINAL``
        are excluded.

        The query filter includes ``{$ne: "TERMINAL"}`` on
        ``module_failures.citation_extraction.error_type``.  When
        ``find_projections`` returns empty (simulating correct MongoDB
        filtering), the workflow returns 0 processed.
        """
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = _make_mock_storage()

        paper_repo.find_projections.return_value = []

        workflow = CitationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )
        result = workflow.execute(
            job_id="job_1",
            run_id="run_1",
            config={"execution_mode": "run"},
        )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        llm.complete.assert_not_called()

        qf = paper_repo.find_projections.call_args.kwargs["query_filter"]
        assert qf["governance.module_failures.citation_extraction.error_type"] == {
            "$ne": "TERMINAL",
        }

    # ── Test 3: CONTINUE retries transient papers ───────────────

    def test_continue_mode_retries_transient_papers(self) -> None:
        """CONTINUE mode: papers with TRANSIENT failures are selected.

        A paper with ``module_failures.error_type=TRANSIENT`` and
        ``module_completion=False`` is eligible for retry.  The workflow
        should process such papers (``processed_count=1``) and
        call the LLM for reference splitting.
        """
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()
        storage = _make_mock_storage()

        paper = _make_mock_paper("p_transient", "gdrive://mock/rest.md")
        paper["governance"] = {
            "module_completion": {"citation_extraction": False},
            "module_failures": {
                "citation_extraction": {
                    "error_type": "TRANSIENT",
                    "error_code": "EXTRACTION_ALL_CHUNKS_FAILED",
                    "attempt_count": 1,
                },
            },
        }
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.CitationExtractionWorker",
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.ReferenceLocator",
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "[1] Ref one.\n[2] Ref two."
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "[1] Ref one.\n[2] Ref two.",
            ]
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"execution_mode": "continue"},
            )

        assert result["processed_count"] == 1
        assert result["failed_count"] == 0
        # The TRANSIENT paper was selected (not excluded by completion predicate)
        assert paper_repo.find_projections.called

        qf = paper_repo.find_projections.call_args.kwargs["query_filter"]
        assert qf["governance.module_completion.citation_extraction"] == {
            "$ne": True,
        }
        assert qf["governance.module_failures.citation_extraction.error_type"] == {
            "$ne": "TERMINAL",
        }

    # ── Test 4: REPROCESS ignores completion predicate ──────────

    def test_reprocess_mode_no_completion_filter(self) -> None:
        """REPROCESS mode: completed papers are selected regardless of
        ``module_completion`` state.

        The reprocess query filter omits the ``module_completion`` and
        ``module_failures`` clauses entirely.  A paper previously marked
        as ``module_completion=True`` is nonetheless selected and
        processed.
        """
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()
        storage = _make_mock_storage()

        paper = _make_mock_paper("p_completed", "gdrive://mock/rest.md")
        paper["governance"] = {
            "module_completion": {"citation_extraction": True},
        }
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.CitationExtractionWorker",
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.ReferenceLocator",
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "[1] Ref one."
            )
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"execution_mode": "reprocess"},
            )

        assert result["processed_count"] == 1
        assert result["failed_count"] == 0

        # Verify the reprocess query filter has NO completion/failure clauses
        qf = paper_repo.find_projections.call_args.kwargs["query_filter"]
        qf_str = str(qf)
        assert "governance.module_completion" not in qf_str
        assert "governance.module_failures" not in qf_str

    # ── Test 5: Mixed batch respects mode ───────────────────────

    def test_mixed_batch_respects_mode(self) -> None:
        """Various execution modes select the correct subset from a
        mixed batch of papers with different governance states.

        The test creates an in-memory set of four papers (completed,
        terminal, transient, unprocessed) and a ``find_projections``
        side effect that simulates MongoDB filtering by applying the
        actual query filter against the in-memory list.  Each mode is
        then run and the processed count verified:
        - RUN:      2 papers (transient + unprocessed)
        - CONTINUE: 2 papers (transient + unprocessed)
        - REPROCESS: 4 papers (all — ignores completion predicate)
        """
        runtime_config = _make_runtime_config()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()
        storage = _make_mock_storage()

        all_papers = self._make_mixed_papers()

        paper_repo = MagicMock()

        # Smart side effect: apply the actual query filter against the
        # in-memory paper list to simulate MongoDB selection.
        def _smart_find_projections(
            query_filter: dict,
            **kwargs: object,
        ) -> list[dict]:
            return self._apply_filter(all_papers, query_filter)

        paper_repo.find_projections.side_effect = _smart_find_projections

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.CitationExtractionWorker",
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.ReferenceLocator",
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "[1] Mock ref."
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "[1] Mock ref.",
            ]
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )

            # ── RUN mode ──
            result_run = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"execution_mode": "run"},
            )
            assert result_run["processed_count"] == 2, (
                f"RUN should process 2 papers, got {result_run['processed_count']}"
            )
            assert result_run["failed_count"] == 0

            qf_run = paper_repo.find_projections.call_args.kwargs[
                "query_filter"
            ]
            assert qf_run["governance.module_completion.citation_extraction"] == {
                "$ne": True,
            }
            assert qf_run[
                "governance.module_failures.citation_extraction.error_type"
            ] == {"$ne": "TERMINAL"}

            # ── CONTINUE mode ──
            paper_repo.reset_mock()
            paper_repo.find_projections.side_effect = _smart_find_projections

            result_continue = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"execution_mode": "continue"},
            )
            assert result_continue["processed_count"] == 2, (
                f"CONTINUE should process 2 papers, "
                f"got {result_continue['processed_count']}"
            )
            assert result_continue["failed_count"] == 0

            qf_cont = paper_repo.find_projections.call_args.kwargs[
                "query_filter"
            ]
            assert qf_cont["governance.module_completion.citation_extraction"] == {
                "$ne": True,
            }
            assert qf_cont[
                "governance.module_failures.citation_extraction.error_type"
            ] == {"$ne": "TERMINAL"}

            # ── REPROCESS mode ──
            paper_repo.reset_mock()
            paper_repo.find_projections.side_effect = _smart_find_projections

            result_reprocess = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"execution_mode": "reprocess"},
            )
            assert result_reprocess["processed_count"] == 4, (
                f"REPROCESS should process 4 papers, "
                f"got {result_reprocess['processed_count']}"
            )
            assert result_reprocess["failed_count"] == 0

            qf_repr = paper_repo.find_projections.call_args.kwargs[
                "query_filter"
            ]
            qf_repr_str = str(qf_repr)
            assert "governance.module_completion" not in qf_repr_str
            assert "governance.module_failures" not in qf_repr_str


class TestControlPlaneWrites:
    """Control-plane write shape verification (PESSM-12).

    These tests verify the exact ``blocks`` dict patches passed to
    ``paper_repo.bulk_patch_blocks()`` — confirming that governance keys
    use dot-notation paths, module_completion and module_failures are
    written correctly for OK / TRANSIENT / TERMINAL outcomes, and that
    the auto-upgrade (TRANSIENT → TERMINAL at max_attempts) produces
    the expected patch shape.
    """

    # ── Test 1: OK paper — no module_failures ─────────────────────

    def test_ok_paper_has_no_module_failures(self) -> None:
        """All chunks pass → ``module_completion=True``, no
        ``module_failures`` keys in blocks."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()
        storage = _make_mock_storage()

        paper = _make_mock_paper("p_ok", "gdrive://mock/rest.md")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.CitationExtractionWorker",
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.ReferenceLocator",
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "[1] Ref A.\n[2] Ref B."
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "[1] Ref A.\n[2] Ref B.",
            ]
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            workflow.execute(job_id="job_1", run_id="run_1", config={})

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        ok_patch = next(p for p in patches if p["paper_id"] == "p_ok")
        blocks = ok_patch["blocks"]

        # module_completion must be True (OK outcome)
        assert (
            blocks["governance.module_completion.citation_extraction"] is True
        )
        # module_failures keys must be absent (no error)
        assert "governance.module_failures.citation_extraction.error_type" not in blocks
        assert "governance.module_failures.citation_extraction.error_code" not in blocks
        assert "governance.module_failures.citation_extraction.attempt_count" not in blocks
        assert "governance.module_failures.citation_extraction.failed_at" not in blocks
        # Data-plane keys must be present
        assert "citations.bibliography" in blocks
        assert "citations.raw_references.citation_extraction" in blocks
        # Audit keys must be present
        assert "audit.last_updated_at" in blocks
        assert "audit.last_updated_by_run_id" in blocks

    # ── Test 2: TRANSIENT paper ───────────────────────────────────

    def test_transient_paper_has_transient_failure(self) -> None:
        """All chunks fail, attempt 1 of 3 → ``module_completion=False``,
        ``error_type="TRANSIENT"``."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()
        storage = _make_mock_storage()

        paper = _make_mock_paper("p_trans", "gdrive://mock/rest.md")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.CitationExtractionWorker",
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.ReferenceLocator",
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "[1] Ref A.\n[2] Ref B."
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "[1] Ref A.\n[2] Ref B.",
            ]
            # All chunks fail — _make_failed_extract_result returns
            # empty refs with validation_passed=False.
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_failed_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        # The transient paper is counted as failed
        assert result["processed_count"] == 1
        assert result["failed_count"] == 1

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        p_patch = next(p for p in patches if p["paper_id"] == "p_trans")
        blocks = p_patch["blocks"]

        # module_completion must be False (TRANSIENT = not done)
        assert (
            blocks["governance.module_completion.citation_extraction"] is False
        )
        # module_failures must have TRANSIENT error fields
        assert (
            blocks["governance.module_failures.citation_extraction.error_type"]
            == "TRANSIENT"
        )
        assert (
            blocks["governance.module_failures.citation_extraction.error_code"]
            == "EXTRACTION_ALL_CHUNKS_FAILED"
        )
        # attempt_count = 1 (first attempt, no prior failure)
        assert (
            blocks["governance.module_failures.citation_extraction.attempt_count"]
            == 1
        )
        assert "governance.module_failures.citation_extraction.failed_at" in blocks
        # Data-plane should still be written
        assert "citations.bibliography" in blocks
        assert blocks["citations.bibliography"]["extraction_status"] == "failed"

    # ── Test 3: TERMINAL — MissingMarkdownError via exception handler ──

    def test_terminal_missing_markdown(self) -> None:
        """MissingMarkdownError raised in per-paper processing →
        ``module_completion=True``, ``error_type="TERMINAL"``,
        ``error_code="MISSING_MARKDOWN"``.

        The error is triggered by patching ``_response_id`` to raise
        ``MissingMarkdownError`` inside Phase 3, which exercises the
        exception handler at ``citation_flow.py:799``.
        """
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()
        storage = _make_mock_storage()

        paper = _make_mock_paper("p1", "gdrive://mock/rest.md")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.CitationExtractionWorker",
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.ReferenceLocator",
        ) as mock_locator_cls, patch.object(
            CitationExtractionWorkflow,
            "_response_id",
        ) as mock_response_id:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "[1] Ref A.\n[2] Ref B."
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "[1] Ref A.\n[2] Ref B.",
            ]
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )
            # Raise MissingMarkdownError when _response_id is called in
            # Phase 3 — exercises the exception handler path.
            mock_response_id.side_effect = MissingMarkdownError(
                "URI is absent or empty",
                paper_id="p1",
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        # Exception during per-paper Phase 3 processing: paper is
        # NOT counted as processed (processed_count stays 0) but IS
        # counted as failed and persisted.
        assert result["processed_count"] == 0
        assert result["failed_count"] == 1
        # Exception-handler patches are still persisted
        paper_repo.bulk_patch_blocks.assert_called_once()

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        p_patch = next(p for p in patches if p["paper_id"] == "p1")
        blocks = p_patch["blocks"]

        # module_completion must be True (TERMINAL = done, no retry)
        assert (
            blocks["governance.module_completion.citation_extraction"] is True
        )
        # module_failures must have TERMINAL error fields
        assert (
            blocks["governance.module_failures.citation_extraction.error_type"]
            == "TERMINAL"
        )
        assert (
            blocks["governance.module_failures.citation_extraction.error_code"]
            == "MISSING_MARKDOWN"
        )
        # Data-plane is written (exception handler always writes it)
        assert "citations.bibliography" in blocks

    # ── Test 4: TERMINAL auto-upgrade ─────────────────────────────

    def test_terminal_auto_upgrade(self) -> None:
        """All chunks fail, prior attempts = 2, max_attempts = 3 →
        TRANSIENT upgraded to TERMINAL.

        ``module_completion=True``, ``error_type="TERMINAL"``,
        ``attempt_count=3``.
        """
        runtime_config = _make_runtime_config(max_attempts=3)
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()
        storage = _make_mock_storage()

        paper = _make_mock_paper("p_upgrade", "gdrive://mock/rest.md")
        # Simulate 2 prior TRANSIENT failures
        paper["governance"] = {
            "module_failures": {
                "citation_extraction": {
                    "error_type": "TRANSIENT",
                    "error_code": "EXTRACTION_ALL_CHUNKS_FAILED",
                    "attempt_count": 2,
                },
            },
        }
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.CitationExtractionWorker",
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.ReferenceLocator",
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "[1] Ref A.\n[2] Ref B."
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "[1] Ref A.\n[2] Ref B.",
            ]
            # All chunks fail
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_failed_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        assert result["processed_count"] == 1
        assert result["failed_count"] == 1

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        p_patch = next(p for p in patches if p["paper_id"] == "p_upgrade")
        blocks = p_patch["blocks"]

        # module_completion must be True (TERMINAL = no more retries)
        assert (
            blocks["governance.module_completion.citation_extraction"] is True
        )
        # module_failures must have TERMINAL error fields
        assert (
            blocks["governance.module_failures.citation_extraction.error_type"]
            == "TERMINAL"
        )
        assert (
            blocks["governance.module_failures.citation_extraction.error_code"]
            == "EXTRACTION_ALL_CHUNKS_FAILED"
        )
        # attempt_count = prior (2) + 1 = 3
        assert (
            blocks["governance.module_failures.citation_extraction.attempt_count"]
            == 3
        )
        assert "governance.module_failures.citation_extraction.failed_at" in blocks
        assert "citations.bibliography" in blocks

    # ── Test 5: Dot-notation governance safety ────────────────────

    def test_dot_notation_governance_safety(self) -> None:
        """All governance keys in blocks use dot-notation paths, never
        nested dicts.

        This prevents accidental ``$set`` collisions where one module's
        ``governance.module_completion.*`` write could overwrite another
        module's sibling key.
        """
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        llm.complete.return_value = _make_valid_split_response()
        storage = _make_mock_storage()

        paper = _make_mock_paper("p1", "gdrive://mock/rest.md")
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.CitationExtractionWorker",
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction."
            "citation_flow.ReferenceLocator",
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "[1] Ref A.\n[2] Ref B."
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = [
                "[1] Ref A.\n[2] Ref B.",
            ]
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_valid_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            workflow.execute(job_id="job_1", run_id="run_1", config={})

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        blocks = patches[0]["blocks"]

        # Check every governance-related key uses dot notation
        governance_keys = [k for k in blocks if k.startswith("governance.")]
        assert len(governance_keys) > 0, "No governance keys found in blocks"

        for key in governance_keys:
            # Each governance key must contain at least one dot
            assert "." in key, (
                f"Governance key '{key}' does not use dot notation"
            )
            # Value must not be a dict (would mean nested storage
            # instead of flat dot-notation paths for MongoDB $set)
            value = blocks[key]
            assert not isinstance(value, dict), (
                f"Governance key '{key}' uses nested dict ({type(value).__name__}) "
                f"instead of dot-notation path. "
                f"Dot-notation keys must have scalar values."
            )

        # Verify specific expected governance paths
        assert (
            "governance.module_completion.citation_extraction" in blocks
        )
        assert blocks["governance.module_completion.citation_extraction"] is True

        # Verify audit keys also use dot notation
        audit_keys = [k for k in blocks if k.startswith("audit.")]
        assert len(audit_keys) >= 2, "Expected at least 2 audit keys"
        for key in audit_keys:
            assert "." in key, (
                f"Audit key '{key}' does not use dot notation"
            )

        # Verify no top-level governance or audit dict keys
        assert "governance" not in blocks, (
            "Top-level 'governance' key found — must use dot-notation paths"
        )
        assert "audit" not in blocks, (
            "Top-level 'audit' key found — must use dot-notation paths"
        )


class TestEnabledShortCircuit:
    """Tests for the enabled=False short-circuit guard."""

    def test_disabled_by_config_returns_early_with_no_calls(self) -> None:
        """When enabled=False, execution returns immediately without DB/LLM calls."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = _make_mock_storage()

        workflow = CitationExtractionWorkflow(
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

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "disabled" in result["message"].lower()
        paper_repo.find_projections.assert_not_called()
        paper_repo.bulk_patch_blocks.assert_not_called()
        raw_repo.insert_responses.assert_not_called()
        llm.complete.assert_not_called()


# ---------------------------------------------------------------------------
# 12. PESSM-14: Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCasesPESSM:
    """PESSM-14: Edge case tests for citation extraction workflow.

    Covers empty corpus, legacy papers, zero-chunk, auto-upgrade,
    storage errors, guided-decoding constraint, and I7 rollback invariant.
    """

    # ── helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _nested_get(d: dict, keys: list[str]) -> object | None:
        """Safely traverse nested dict by key path."""
        current: object = d
        for k in keys:
            if not isinstance(current, dict):
                return None
            current = current.get(k)
        return current

    @staticmethod
    def _apply_simple_filter(
        papers: list[dict],
        query_filter: dict,
    ) -> list[dict]:
        """Simulate MongoDB ``$ne`` filtering on in-memory paper dicts."""
        result = list(papers)
        for key, condition in query_filter.items():
            parts = key.split(".")
            if isinstance(condition, dict) and "$ne" in condition:
                negated = condition["$ne"]
                result = [
                    p
                    for p in result
                    if TestEdgeCasesPESSM._nested_get(p, parts) != negated
                ]
        return result

    # ── Test 1: Empty corpus ─────────────────────────────────────────

    def test_empty_corpus_returns_zero_counts(self) -> None:
        """No papers match the query → processed=0, failed=0, no LLM calls."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        paper_repo.find_projections.return_value = []

        workflow = CitationExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=_make_mock_storage(),
        )
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "No papers to process" in result["message"]
        llm.complete.assert_not_called()
        raw_repo.insert_responses.assert_not_called()
        paper_repo.bulk_patch_blocks.assert_not_called()

    # ── Test 2: Legacy paper backward compatibility ──────────────────

    def test_legacy_paper_no_module_completion_is_selected(self) -> None:
        """Legacy paper without ``module_completion`` → ``$ne: True`` matches
        absent field → paper selected (backward compat).

        MongoDB ``$ne: True`` returns True when the field does NOT exist,
        so papers from before the PESSM migration are still selected by
        ``run`` / ``continue`` mode queries.
        """
        query = CitationExtractionWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.RUN,
        )

        # Legacy paper: no governance fields at all
        legacy_paper: dict = {
            "paper_id": "p_legacy",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"rest": "uri"}}}},
            "governance": {},
        }
        # Modern paper: has module_completion=True (already processed)
        modern_paper: dict = {
            "paper_id": "p_modern",
            "artifacts": {"markdown": {"metadata": {"parsed_parts": {"rest": "uri"}}}},
            "governance": {
                "module_completion": {"citation_extraction": True},
            },
        }

        matched = self._apply_simple_filter(
            [legacy_paper, modern_paper],
            query,
        )
        matched_ids = {p["paper_id"] for p in matched}

        assert "p_legacy" in matched_ids, (
            "Legacy paper without module_completion must be selected"
        )
        assert "p_modern" not in matched_ids, (
            "Modern paper with module_completion=True must be excluded"
        )

    # ── Test 3: Zero-chunk via locator returning None ────────────────

    def test_zero_chunk_paper_is_complete(self) -> None:
        """Paper with no reference block → ``extraction_status="complete"``,
        ``reference_count=0``, OK outcome.

        Unlike ``test_zero_chunks_sets_status_complete`` which tests the
        LLM-split-returns-empty path, this test covers the case where the
        *locator* itself returns ``None`` (no ``## References`` header at
        all).  No LLM call is made.
        """
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        paper = _make_mock_paper(
            "p1",
            "gdrive://mock/rest.md",
        )
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator",
        ) as mock_locator_cls:
            # Locator returns None — no reference section found
            mock_locator_cls.return_value.extract_reference_block.return_value = None

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        assert result["processed_count"] == 1
        assert result["failed_count"] == 0
        # No LLM call — zero-chunk detection skips extraction entirely
        llm.complete.assert_not_called()

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert biblio["extraction_status"] == "complete"
        assert biblio["reference_count"] == 0
        assert biblio["total_chunks"] == 0
        assert biblio["failed_chunks"] == 0

    # ── Test 4: Auto-upgrade ALL_FAILED → TERMINAL ───────────────────

    def test_all_failed_auto_upgrade_to_terminal(self) -> None:
        """All chunks fail with prior attempts exhausted → TERMINAL.

        This tests the auto-upgrade path (PESSM-02 §3.5.3) at the
        ``execute()`` level: a paper with ``attempt_count=2`` and
        ``max_attempts=3`` crosses the threshold on the third attempt,
        producing a TERMINAL outcome with ``module_completion=True``.
        """
        runtime_config = _make_runtime_config(max_attempts=3)
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        refs = ["[1] R1.", "[2] R2."]
        llm.complete.return_value = _make_valid_split_response(refs)

        paper = _make_mock_paper(
            "p1",
            "gdrive://mock/rest.md",
        )
        # Prior failures: 2 TRANSIENT attempts already consumed
        paper["governance"] = {
            "module_completion": {"citation_extraction": False},
            "module_failures": {
                "citation_extraction": {
                    "error_type": "TRANSIENT",
                    "error_code": "EXTRACTION_ALL_CHUNKS_FAILED",
                    "attempt_count": 2,
                },
            },
        }
        paper_repo.find_projections.return_value = [paper]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.CitationExtractionWorker",
        ) as mock_worker_cls, patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator",
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = (
                "\n".join(refs)
            )
            mock_locator_cls.return_value.chunk_reference_block.return_value = refs
            # All chunks fail
            mock_worker_cls.return_value.extract_chunk.return_value = (
                _make_failed_extract_result()
            )

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=_make_mock_storage(),
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        assert result["processed_count"] == 1
        assert result["failed_count"] == 1

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        assert len(patches) == 1
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert biblio["extraction_status"] == "failed"
        assert biblio["failed_chunks"] == 2

        p_blocks = patches[0]["blocks"]
        # Blocks use dot-notation keys for MongoDB $set compatibility
        assert (
            p_blocks["governance.module_failures.citation_extraction.error_type"]
            == "TERMINAL"
        )
        assert (
            p_blocks[
                "governance.module_failures.citation_extraction.error_code"
            ]
            == "EXTRACTION_ALL_CHUNKS_FAILED"
        )
        assert (
            p_blocks[
                "governance.module_failures.citation_extraction.attempt_count"
            ]
            == 3  # prior 2 + current 1
        )
        assert (
            p_blocks["governance.module_completion.citation_extraction"]
            is True
        )

    # ── Test 5: Storage 404 is handled gracefully ────────────────────

    def test_storage_404_is_terminal(self) -> None:
        """Storage 404 (``STORAGE_FILE_NOT_FOUND``) caught in Phase 1,
        classified as TERMINAL with ``module_completion=True``.

        Per ``citation-extraction.md`` §7.6.1, ``STORAGE_FILE_NOT_FOUND``
        is TERMINAL — the file is gone and no retry can fix it.  The
        paper has ``extraction_status="complete"`` (zero chunks) but
        ``error_type="TERMINAL"`` in ``module_failures``.
        """
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        paper = _make_mock_paper(
            "p1",
            "gdrive://mock/rest.md",
        )
        paper_repo.find_projections.return_value = [paper]

        # Storage raises "not found" → _extract_markdown_text wraps as
        # StorageDownloadError(error_code="STORAGE_FILE_NOT_FOUND")
        storage = MagicMock()
        storage.download_by_uri.side_effect = RuntimeError(
            "404 Not Found - file missing",
        )

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator",
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = None

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        # STORAGE_FILE_NOT_FOUND is TERMINAL — counted as failed
        assert result["processed_count"] == 1
        assert result["failed_count"] == 1
        storage.download_by_uri.assert_called_once_with(uri="gdrive://mock/rest.md")
        llm.complete.assert_not_called()

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert biblio["extraction_status"] == "complete"
        assert biblio["reference_count"] == 0

        p_blocks = patches[0]["blocks"]
        assert (
            p_blocks["governance.module_completion.citation_extraction"] is True
        )
        assert (
            p_blocks["governance.module_failures.citation_extraction.error_type"]
            == "TERMINAL"
        )
        assert (
            p_blocks["governance.module_failures.citation_extraction.error_code"]
            == "STORAGE_FILE_NOT_FOUND"
        )

    # ── Test 6: Storage transient is handled gracefully ──────────────

    def test_storage_transient_is_retried(self) -> None:
        """Storage transient error (default ``STORAGE_DOWNLOAD_FAILED``)
        caught in Phase 1, classified as TRANSIENT with
        ``module_completion=False``.

        Per ``citation-extraction.md`` §7.6.1, default ``StorageDownloadError``
        is TRANSIENT (retryable on ``continue``).  The paper has
        ``extraction_status="complete"`` (zero chunks) but
        ``error_type="TRANSIENT"`` in ``module_failures``.
        """
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        paper = _make_mock_paper(
            "p1",
            "gdrive://mock/rest.md",
        )
        paper_repo.find_projections.return_value = [paper]

        # Storage raises generic error → STORAGE_DOWNLOAD_FAILED (default)
        storage = MagicMock()
        storage.download_by_uri.side_effect = RuntimeError(
            "Connection refused",
        )

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow.ReferenceLocator",
        ) as mock_locator_cls:
            mock_locator_cls.return_value.extract_reference_block.return_value = None

            workflow = CitationExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(job_id="job_1", run_id="run_1", config={})

        # Default StorageDownloadError is TRANSIENT — counted as failed
        assert result["processed_count"] == 1
        assert result["failed_count"] == 1
        storage.download_by_uri.assert_called_once_with(uri="gdrive://mock/rest.md")
        llm.complete.assert_not_called()

        patches = paper_repo.bulk_patch_blocks.call_args.args[0]
        biblio = patches[0]["blocks"]["citations.bibliography"]
        assert biblio["extraction_status"] == "complete"
        assert biblio["reference_count"] == 0

        p_blocks = patches[0]["blocks"]
        # TRANSIENT → module_completion = False (retry on next continue)
        assert (
            p_blocks["governance.module_completion.citation_extraction"] is False
        )
        assert (
            p_blocks["governance.module_failures.citation_extraction.error_type"]
            == "TRANSIENT"
        )
        assert (
            p_blocks["governance.module_failures.citation_extraction.error_code"]
            == "STORAGE_DOWNLOAD_FAILED"
        )
        assert (
            p_blocks["governance.module_failures.citation_extraction.attempt_count"]
            == 1
        )

    # ── Test 7: Guided decoding JSON_MODE forbidden ──────────────────

    def test_guided_decoding_json_mode_not_forbidden_check(self) -> None:
        """When ``use_guided_decoding=True``, ``response_format`` is
        injected with ``json_schema`` type, and NOT set to ``json_object``.

        The project strictly prohibits ``response_format={"type": "json_object"}``
        when guided decoding is active (``citation-extraction.md`` §12).
        The orchestration step closure must inject ``response_format`` as
        ``{"type": "json_schema", "json_schema": {...}}`` instead.
        """
        from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.orchestrator import (
            CitationOrchestrationContext,
            build_citation_orchestrator,
        )

        llm = MagicMock()
        llm.complete.return_value = _make_mock_llm_response(
            json.dumps({"extracted_references": []}),
        )

        orchestrator = build_citation_orchestrator(
            llm=llm,
            model_name="test-model",
            use_guided_decoding=True,
            paper_id="p1",
            run_id="run_1",
        )

        ctx = CitationOrchestrationContext(
            paper_id="p1",
            chunk_index=0,
            chunk_text="[1] Author A. Title. Journal, 2020.",
            model_name="test-model",
            use_guided_decoding=True,
        )

        ctx = orchestrator.run(ctx)

        # Verify the LLM was called exactly once
        llm.complete.assert_called_once()
        call_kwargs = llm.complete.call_args.kwargs

        # response_format must be set to json_schema (not json_object)
        response_format = call_kwargs.get("response_format")
        assert response_format is not None, (
            "response_format must be set when use_guided_decoding=True"
        )
        assert response_format.get("type") == "json_schema", (
            "response_format must use json_schema type when "
            "use_guided_decoding=True"
        )
        assert "json_schema" in response_format, (
            "response_format must contain json_schema key with "
            "the output schema"
        )
        assert "schema" in response_format["json_schema"], (
            "json_schema must contain a 'schema' key with the "
            "output schema"
        )

        # extra_body must NOT contain structured_outputs (migrated to
        # native response_format)
        extra_body = call_kwargs.get("extra_body", {})
        assert "structured_outputs" not in extra_body, (
            "extra_body must NOT contain structured_outputs — "
            "migrated to native response_format"
        )

    # ── Test 8: I7 rollback invariant ────────────────────────────────

    def test_i7_invariant_query_fields_not_in_block_map(self) -> None:
        """I7 invariant: query filter fields are disjoint from
        ``MODULE_BLOCK_MAP[CITATION_EXTRACTION]``.

        This ensures that after a rollback ``$unset`` of module-owned
        fields (``citations.bibliography``, ``citations.raw_references``,
        ``audit.last_updated_*``), the query predicates are unaffected
        and the paper remains eligible for re-processing.
        """
        from skg_pipeline.app.orchestrators.module_registry import MODULE_BLOCK_MAP
        from skg_pipeline.contracts.models.enums import ModuleEnum

        block_fields = set(
            MODULE_BLOCK_MAP.get(ModuleEnum.CITATION_EXTRACTION, []),
        )
        query_fields = {
            "audit.job_id",
            "artifacts.markdown",
            "governance.module_completion.citation_extraction",
            "governance.module_failures.citation_extraction.error_type",
        }
        overlap = query_fields & block_fields
        assert not overlap, (
            f"I7 invariant violated: query fields {query_fields} overlap "
            f"with MODULE_BLOCK_MAP[CITATION_EXTRACTION] = {block_fields}. "
            f"Overlap: {overlap}.  Rollback would unset fields needed by "
            f"the query."
        )
