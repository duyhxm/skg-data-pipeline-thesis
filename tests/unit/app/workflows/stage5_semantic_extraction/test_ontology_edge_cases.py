"""Edge case tests for ontology extraction workflow (ONT-20).

Covers design spec §11.3 — 12 edge case scenarios:

| # | Scenario | Behavior |
|---|----------|----------|
| 1 | Empty corpus (0 papers match query) | ``{processed_count: 0, failed_count: 0}`` — no exception |
| 2 | ``enabled=False`` in config | Short-circuit before any DB/LLM call; emit ``workflow_skipped`` |
| 3 | Genuinely empty extraction (valid per fail-soft) | Paper marked OK with ``entities=[], relationships=[]`` |
| 4 | Paper missing required input | TERMINAL — ``MISSING_CONTENT`` |
| 5 | Audit retry exhausted | AUDIT_JSON_UNPARSEABLE → TRANSIENT → auto-upgrade at max_attempts |
| 6 | Storage download timeout | TRANSIENT, auto-upgrade at max_attempts |
| 7 | Storage file deleted | TERMINAL — ``STORAGE_FILE_NOT_FOUND`` |
| 8 | Storage content corrupted | TERMINAL — ``STORAGE_CONTENT_CORRUPTED`` |
| 9 | LLM valid JSON but empty ``corrected_kg`` | ``AUDIT_CORRECTED_KG_MISSING`` → TERMINAL |
| 10 | LLM returns 401/403 | TERMINAL (auth/permission — systemic) |
| 11 | LLM returns 429/503 | TRANSIENT → auto-upgrade at max_attempts |
| 12 | I7: query still selects rolled-back papers | Query does NOT depend on MODULE_BLOCK_MAP fields |

Tests 1, 2, and 4 are already covered in ``test_ontology_flow.py`` — they are
cross-referenced here but not duplicated.
"""

from unittest.mock import MagicMock, patch

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow import (
    OntologyExtractionWorkflow,
    _TERMINAL_CODES,
    _TRANSIENT_CODES,
)
from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.errors import (
    StorageDownloadError,
)


# =========================================================================
# Helpers
# =========================================================================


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


def _success_outcome() -> dict:
    return {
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
    }


def _failed_outcome(error_code: str, error_class: str = "StructureValidationError") -> dict:
    return {
        "status": "failed",
        "entity_count": 0,
        "relationship_count": 0,
        "error_class": error_class,
        "error_code": error_code,
        "error_message": f"Error: {error_code}",
        "step_results": {},
        "raw_responses": {
            "extract": {"content": "{}", "model": "qwen3.6-27b", "usage": {}},
            "audit_responses": [],
        },
    }


def _new_paper(pid: str, *, abstract: str = "Abstract.", **overrides: str) -> dict:
    paper = {
        "paper_id": pid,
        "core": {"title": f"Title {pid}", "abstract": abstract},
        "artifacts": {
            "markdown": {"metadata": {"parsed_parts": {"p1": f"gdrive://folder/{pid}.md"}}},
        },
    }
    paper.update(overrides)
    return paper


# =========================================================================
# Edge case 1: Empty corpus  (ref: test_empty_corpus_returns_zero_counts)
# =========================================================================
# Already tested in test_ontology_flow.py::test_empty_corpus_returns_zero_counts.
# No duplicate needed.


# =========================================================================
# Edge case 2: enabled=False  (ref: test_ontology_workflow_disabled_by_config_short_circuits)
# =========================================================================
# Already tested in test_ontology_flow.py. No duplicate needed.


# =========================================================================
# Edge case 3: Genuinely empty extraction (valid fail-soft)
# =========================================================================


class TestEmptyExtraction:
    """Paper with genuinely empty extraction results is marked OK."""

    def test_empty_entities_and_relationships_is_ok(self):
        """Worker returns empty entities/relationships → processed as OK."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        paper_repo.find_projections.return_value = [_new_paper("paper_empty")]

        empty_data = {"entities": [], "relationships": []}

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.extract.return_value = (empty_data, _success_outcome())

            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={},
            )

        # Should be processed OK
        assert result["processed_count"] == 1
        assert result["failed_count"] == 0

        # Verify empty arrays written to semantics blocks
        patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
        blocks = patch_payload["blocks"]
        assert blocks["semantics.entities"] == []
        assert blocks["semantics.relationships"] == []

        # module_completion=True for OK outcome
        assert blocks["governance.module_completion.ontology_extraction"] is True
        assert "governance.module_failures.ontology_extraction.error_type" not in blocks


# =========================================================================
# Edge case 4: Paper missing required input  (ref: test_ontology_workflow_terminal_error_sets_module_completion)
# =========================================================================
# Already tested. No duplicate needed.


# =========================================================================
# Edge case 5: Audit retry exhausted  (AUDIT_JSON_UNPARSEABLE → auto-upgrade)
# =========================================================================


class TestAuditRetryExhausted:
    """AUDIT_JSON_UNPARSEABLE at max_attempts → auto-upgrade to TERMINAL."""

    def test_audit_json_unparseable_auto_upgrades(self):
        """AUDIT_JSON_UNPARSEABLE at attempt 4 with max_attempts=3 → TERMINAL."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        # Paper has 3 prior attempts (attempt_count=3)
        paper_repo.find_projections.return_value = [
            {
                **_new_paper("paper_audit_exhaust"),
                "governance": {
                    "module_completion": {"ontology_extraction": False},
                    "module_failures": {
                        "ontology_extraction": {
                            "error_type": "TRANSIENT",
                            "error_code": "AUDIT_JSON_UNPARSEABLE",
                            "attempt_count": 3,
                        },
                    },
                },
            }
        ]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            # Worker also fails with same AUDIT_JSON_UNPARSEABLE
            mock_worker.extract.return_value = (
                None,
                _failed_outcome("AUDIT_JSON_UNPARSEABLE"),
            )

            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={},
            )

        # This is attempt 4 >= max_attempts 3 → auto-upgrade to TERMINAL
        assert result["processed_count"] == 0
        assert result["failed_count"] == 1

        patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
        blocks = patch_payload["blocks"]
        assert blocks["governance.module_completion.ontology_extraction"] is True
        assert (
            blocks["governance.module_failures.ontology_extraction.error_type"] == "TERMINAL"
        )
        assert (
            blocks["governance.module_failures.ontology_extraction.error_code"]
            == "AUDIT_JSON_UNPARSEABLE"
        )
        assert blocks["governance.module_failures.ontology_extraction.attempt_count"] == 4

    def test_audit_json_unparseable_first_attempt_is_transient(self):
        """AUDIT_JSON_UNPARSEABLE at first attempt → TRANSIENT (not TERMINAL)."""
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error(
            "AUDIT_JSON_UNPARSEABLE", max_attempts=3,
        )
        assert error_type == "TRANSIENT"
        assert attempt == 1


# =========================================================================
# Edge case 6: Storage download timeout  (STORAGE_DOWNLOAD_FAILED)
# =========================================================================


class TestStorageDownloadTimeout:
    """Storage download timeout/network error → TRANSIENT, auto-upgrade."""

    def test_storage_download_failed_is_transient(self):
        """STORAGE_DOWNLOAD_FAILED → TRANSIENT, module_completion=False."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        paper_repo.find_projections.return_value = [
            _new_paper("paper_storage_timeout")
        ]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.extract.side_effect = StorageDownloadError(
                uri="gdrive://folder/p1.md",
                detail="Connection timeout after 30s",
                paper_id="paper_storage_timeout",
                error_code="STORAGE_DOWNLOAD_FAILED",
            )

            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={},
            )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 1

        patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
        blocks = patch_payload["blocks"]
        assert blocks["governance.module_completion.ontology_extraction"] is False
        assert (
            blocks["governance.module_failures.ontology_extraction.error_type"] == "TRANSIENT"
        )
        assert (
            blocks["governance.module_failures.ontology_extraction.error_code"]
            == "STORAGE_DOWNLOAD_FAILED"
        )
        assert blocks["governance.module_failures.ontology_extraction.attempt_count"] == 1

    def test_storage_download_timeout_auto_upgrade(self):
        """STORAGE_DOWNLOAD_FAILED at attempt 3, max_attempts=3 → TERMINAL."""
        # Via _classify_error directly (workflow-level already tested in
        # test_ontology_workflow_auto_upgrade_to_terminal in main test file)
        existing = {"attempt_count": 3}
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error(
            "STORAGE_DOWNLOAD_FAILED", existing_failure=existing, max_attempts=3,
        )
        assert error_type == "TERMINAL"
        assert attempt == 4


# =========================================================================
# Edge case 7: Storage file deleted  (STORAGE_FILE_NOT_FOUND)
# =========================================================================


class TestStorageFileDeleted:
    """Storage file not found on GDrive → TERMINAL."""

    def test_storage_file_not_found_is_terminal(self):
        """STORAGE_FILE_NOT_FOUND → TERMINAL, module_completion=True."""
        # Verify the error code classification
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error(
            "STORAGE_FILE_NOT_FOUND",
        )
        assert error_type == "TERMINAL"

        # Full workflow integration
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        paper_repo.find_projections.return_value = [
            _new_paper("paper_file_deleted")
        ]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.extract.side_effect = StorageDownloadError(
                uri="gdrive://deleted/file.md",
                detail="File not found",
                paper_id="paper_file_deleted",
                error_code="STORAGE_FILE_NOT_FOUND",
            )

            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={},
            )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 1

        patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
        blocks = patch_payload["blocks"]
        assert blocks["governance.module_completion.ontology_extraction"] is True
        assert (
            blocks["governance.module_failures.ontology_extraction.error_type"] == "TERMINAL"
        )
        assert (
            blocks["governance.module_failures.ontology_extraction.error_code"]
            == "STORAGE_FILE_NOT_FOUND"
        )
        assert (
            blocks["governance.module_failures.ontology_extraction.attempt_count"] == 1
        )


# =========================================================================
# Edge case 8: Storage content corrupted  (STORAGE_CONTENT_CORRUPTED)
# =========================================================================


class TestStorageContentCorrupted:
    """Storage content corrupted (invalid UTF-8) → TERMINAL."""

    def test_storage_content_corrupted_is_terminal(self):
        """STORAGE_CONTENT_CORRUPTED → TERMINAL via _resolve_paper_content."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()

        # Storage returns non-UTF-8 bytes
        storage = MagicMock()
        storage.download_by_uri.return_value = b"\xff\xfe\x00\x01"

        paper_repo.find_projections.return_value = [
            {
                **_new_paper("paper_corrupt"),
                "core": {"title": "Corrupted", "abstract": ""},
            }
        ]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={},
            )

        # Worker should NOT be called (failure in _resolve_paper_content)
        mock_worker_cls.return_value.extract.assert_not_called()
        assert result["failed_count"] == 1
        assert result["processed_count"] == 0

        patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
        blocks = patch_payload["blocks"]
        assert blocks["governance.module_completion.ontology_extraction"] is True
        assert (
            blocks["governance.module_failures.ontology_extraction.error_type"] == "TERMINAL"
        )
        assert (
            blocks["governance.module_failures.ontology_extraction.error_code"]
            == "STORAGE_CONTENT_CORRUPTED"
        )


# =========================================================================
# Edge case 9: LLM valid JSON but empty corrected_kg
# =========================================================================


class TestEmptyCorrectedKg:
    """LLM returns valid JSON but empty corrected_kg → AUDIT_CORRECTED_KG_MISSING → TERMINAL."""

    def test_audit_corrected_kg_missing_is_terminal(self):
        """AUDIT_CORRECTED_KG_MISSING is in _TERMINAL_CODES."""
        assert "AUDIT_CORRECTED_KG_MISSING" in _TERMINAL_CODES
        assert "AUDIT_CORRECTED_KG_MISSING" not in _TRANSIENT_CODES

        error_type, attempt, code = OntologyExtractionWorkflow._classify_error(
            "AUDIT_CORRECTED_KG_MISSING",
        )
        assert error_type == "TERMINAL"
        assert attempt == 1

    def test_workflow_marked_terminal_for_empty_corrected_kg(self):
        """Worker returns AUDIT_CORRECTED_KG_MISSING → TERMINAL at workflow level."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        paper_repo.find_projections.return_value = [_new_paper("paper_empty_kg")]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.extract.return_value = (
                None,
                _failed_outcome("AUDIT_CORRECTED_KG_MISSING"),
            )

            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={},
            )

        assert result["failed_count"] == 1
        assert result["processed_count"] == 0

        patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
        blocks = patch_payload["blocks"]
        assert blocks["governance.module_completion.ontology_extraction"] is True
        assert (
            blocks["governance.module_failures.ontology_extraction.error_type"] == "TERMINAL"
        )
        assert (
            blocks["governance.module_failures.ontology_extraction.error_code"]
            == "AUDIT_CORRECTED_KG_MISSING"
        )


# =========================================================================
# Edge case 10: LLM returns 401/403
# =========================================================================


class TestLlmAuthErrors:
    """LLM returns 401/403 → TERMINAL (auth/permission — systemic)."""

    def test_llm_http_401_is_terminal(self):
        """LLM_HTTP_401 is unknown → conservative TERMINAL."""
        # 401 is NOT in any set (not in _TRANSIENT_CODES or _TERMINAL_CODES)
        assert "LLM_HTTP_401" not in _TRANSIENT_CODES
        assert "LLM_HTTP_401" not in _TERMINAL_CODES

        # Unknown codes fall back to TERMINAL
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error("LLM_HTTP_401")
        assert error_type == "TERMINAL"
        assert code == "LLM_HTTP_401"

    def test_llm_http_403_is_terminal(self):
        """LLM_HTTP_403 is unknown → conservative TERMINAL."""
        assert "LLM_HTTP_403" not in _TRANSIENT_CODES
        assert "LLM_HTTP_403" not in _TERMINAL_CODES

        error_type, attempt, code = OntologyExtractionWorkflow._classify_error("LLM_HTTP_403")
        assert error_type == "TERMINAL"

    def test_workflow_terminal_for_http_401(self):
        """Worker returns LLM_HTTP_401 → TERMINAL at workflow level."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        paper_repo.find_projections.return_value = [_new_paper("paper_401")]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.extract.return_value = (
                None,
                _failed_outcome("LLM_HTTP_401", error_class="LlmHttpError"),
            )

            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={},
            )

        assert result["failed_count"] == 1
        patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
        blocks = patch_payload["blocks"]
        assert blocks["governance.module_completion.ontology_extraction"] is True
        assert (
            blocks["governance.module_failures.ontology_extraction.error_type"] == "TERMINAL"
        )


# =========================================================================
# Edge case 11: LLM returns 429/503
# =========================================================================


class TestLlmRetryableErrors:
    """LLM returns 429/503 → TRANSIENT → auto-upgrade at max_attempts."""

    def test_llm_http_429_is_transient(self):
        """LLM_HTTP_429 is in _TRANSIENT_CODES."""
        assert "LLM_HTTP_429" in _TRANSIENT_CODES

        error_type, attempt, code = OntologyExtractionWorkflow._classify_error("LLM_HTTP_429")
        assert error_type == "TRANSIENT"
        assert attempt == 1

    def test_llm_http_503_is_transient(self):
        """LLM_HTTP_503 is in _TRANSIENT_CODES."""
        assert "LLM_HTTP_503" in _TRANSIENT_CODES

        error_type, attempt, code = OntologyExtractionWorkflow._classify_error("LLM_HTTP_503")
        assert error_type == "TRANSIENT"
        assert attempt == 1

    def test_llm_http_429_auto_upgrade(self):
        """LLM_HTTP_429 at attempt 3, max_attempts=3 → TERMINAL."""
        existing = {"attempt_count": 3}
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error(
            "LLM_HTTP_429", existing_failure=existing, max_attempts=3,
        )
        assert error_type == "TERMINAL"
        assert attempt == 4

    def test_llm_http_503_auto_upgrade(self):
        """LLM_HTTP_503 at attempt 3, max_attempts=3 → TERMINAL."""
        existing = {"attempt_count": 3}
        error_type, attempt, code = OntologyExtractionWorkflow._classify_error(
            "LLM_HTTP_503", existing_failure=existing, max_attempts=3,
        )
        assert error_type == "TERMINAL"
        assert attempt == 4

    def test_workflow_transient_for_http_429(self):
        """Worker returns LLM_HTTP_429 → TRANSIENT at workflow level."""
        runtime_config = _make_runtime_config()
        paper_repo = MagicMock()
        raw_repo = MagicMock()
        llm = MagicMock()
        storage = MagicMock()

        paper_repo.find_projections.return_value = [_new_paper("paper_429")]

        with patch(
            "skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow"
            ".OntologyExtractionWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.extract.return_value = (
                None,
                _failed_outcome("LLM_HTTP_429", error_class="LlmHttpError"),
            )

            workflow = OntologyExtractionWorkflow(
                runtime_config=runtime_config,
                paper_repo=paper_repo,
                raw_repo=raw_repo,
                llm=llm,
                storage=storage,
            )
            result = workflow.execute(
                job_id="job_1", run_id="run_1", config={},
            )

        assert result["failed_count"] == 1
        patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
        blocks = patch_payload["blocks"]
        assert blocks["governance.module_completion.ontology_extraction"] is False
        assert (
            blocks["governance.module_failures.ontology_extraction.error_type"] == "TRANSIENT"
        )
        assert (
            blocks["governance.module_failures.ontology_extraction.error_code"]
            == "LLM_HTTP_429"
        )
        assert blocks["governance.module_failures.ontology_extraction.attempt_count"] == 1


# =========================================================================
# Edge case 12: I7 — query still selects rolled-back papers
# =========================================================================


class TestI7RollbackQuerySelectivity:
    """I7 invariant: query fields remain valid after rollback.

    When ``$unset`` removes MODULE_BLOCK_MAP fields (``semantics.entities``,
    ``semantics.relationships``, etc.), the query filter must still select
    those papers. This is guaranteed because query fields and MODULE_BLOCK_MAP
    fields are disjoint.
    """

    def test_query_fields_do_not_include_module_owned_fields(self):
        """None of the three mode-specific query filters reference owned fields."""
        owned_prefixes = {"semantics"}

        for mode in (ExecutionMode.RUN, ExecutionMode.CONTINUE, ExecutionMode.REPROCESS):
            query = OntologyExtractionWorkflow._build_query_filter(
                job_id="job_1", execution_mode=mode,
            )
            for key in query:
                prefix = key.split(".")[0]
                assert prefix not in owned_prefixes, (
                    f"I7 violation: query field '{key}' in {mode.value} mode "
                    f"uses top-level prefix '{prefix}' which is in MODULE_BLOCK_MAP"
                )

    def test_rollback_unsets_do_not_affect_query(self):
        """Simulate: after $unset sematics.entities, the paper is still queried.

        This test verifies the I7 invariant at the data level: after a rollback
        removes MODULE_BLOCK_MAP fields, the RUN/CONTINUE query still selects
        the paper because the query depends ONLY on:
        - audit.job_id (not in MODULE_BLOCK_MAP)
        - artifacts.markdown (not in MODULE_BLOCK_MAP)
        - governance.module_completion (control-plane, not in MODULE_BLOCK_MAP)
        - governance.module_failures (control-plane, not in MODULE_BLOCK_MAP)
        """
        module_block_map_fields = {
            "semantics.entities",
            "semantics.relationships",
            "semantics.raw_references.ontology_extraction",
            "audit.last_updated_at",
            "audit.last_updated_by_run_id",
        }
        query_fields = set()

        for mode in (ExecutionMode.RUN, ExecutionMode.CONTINUE, ExecutionMode.REPROCESS):
            q = OntologyExtractionWorkflow._build_query_filter(
                job_id="job_1", execution_mode=mode,
            )
            query_fields.update(q.keys())

        # Rollback $unsets MODULE_BLOCK_MAP fields.
        # After rollback, these fields are GONE from the document.
        # If the query depended on them (e.g., $exists: True), the query
        # would fail to select the paper.
        # I7 requires: query_fields ∩ MODULE_BLOCK_MAP = ∅
        intersection = query_fields & module_block_map_fields
        assert not intersection, (
            f"I7 violation: rollback would break query. "
            f"Intersection: {intersection}"
        )


# =========================================================================
# Classification constant integrity
# =========================================================================


def test_transient_contains_llm_http_429_and_503():
    """LLM_HTTP_429 and LLM_HTTP_503 must be in TRANSIENT set (edge case 11 prerequisite)."""
    assert "LLM_HTTP_429" in _TRANSIENT_CODES
    assert "LLM_HTTP_503" in _TRANSIENT_CODES


def test_terminal_contains_storage_file_not_found():
    """STORAGE_FILE_NOT_FOUND must be in TERMINAL set (edge case 7 prerequisite)."""
    assert "STORAGE_FILE_NOT_FOUND" in _TERMINAL_CODES


def test_terminal_contains_storage_content_corrupted():
    """STORAGE_CONTENT_CORRUPTED must be in TERMINAL set (edge case 8 prerequisite)."""
    assert "STORAGE_CONTENT_CORRUPTED" in _TERMINAL_CODES


def test_terminal_contains_audit_corrected_kg_missing():
    """AUDIT_CORRECTED_KG_MISSING must be in TERMINAL set (edge case 9 prerequisite)."""
    assert "AUDIT_CORRECTED_KG_MISSING" in _TERMINAL_CODES
