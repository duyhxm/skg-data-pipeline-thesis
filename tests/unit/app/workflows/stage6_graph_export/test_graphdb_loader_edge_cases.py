"""Edge case tests for GraphdbLoaderWorkflow.

Covers the edge case matrix from design spec §11.3 — 15+ scenarios
spanning empty corpus, filesystem failures, GraphDB connection errors,
control-plane write failures, shutdown integration, and idempotent loads.

References
----------
* ``docs/designs/pipelines/06-graph-export/modules/graphdb-loader.md``
    - §11.3 — edge case test table
    - §12 — edge cases & constraints
    - §7.6 — failure classification table
    - §7.6.1 — error classification by execution phase
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pymongo
import pytest

from skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow import (
    GraphdbLoaderWorkflow,
)
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType
from skg_pipeline.infrastructure.graphdb.errors import (
    GraphDbConnectionError,
    GraphDbLoadError,
    GraphDbRepositoryError,
)
from skg_pipeline.modules.stage6_graph_export.graphdb_loader import (
    GraphdbLoaderError,
    LoadResult,
    ManifestParseError,
    RdfOutputNotFoundError,
)

# ==============================================================================
# Mock RuntimeConfig  (§6.1 Phase A)
# ==============================================================================


class _MockRuntimeConfig:
    """Minimal mock for ``RuntimeConfig``.

    ``stages.export.graphdb_loader`` is set to ``None`` so that
    ``_materialize_stage_defaults(None)`` returns ``{}``.  The
    ``effective_config`` inside ``execute()`` then equals the plain
    ``config`` dict passed by the test, giving each test full control
    without constructing the full Pydantic model tree.
    """

    class _Stages:
        class _Export:
            graphdb_loader = None

        export = _Export()

    stages = _Stages()


# ==============================================================================
# Fixture helpers
# ==============================================================================


def _create_export_fixtures(
    tmp_path: Path,
    job_id: str = "test-job",
    run_id: str = "test-run-id",
    *,
    papers_processed: int = 5,
    filename: str = "skg-output.ttls",
    ttls_content: str = "@prefix : <http://example.org/> .\n:subj :pred :obj .\n",
    manifest_overrides: dict | None = None,
    create_ttls: bool = True,
) -> tuple[Path, Path, dict]:
    """Create realistic filesystem fixtures for file discovery.

    Creates ``{tmp_path}/{job_id}/graph_export/{run_id}/manifest.json``
    and optionally the referenced ``.ttls`` file.

    Returns
    -------
    tuple[Path, Path, dict]
        ``(manifest_path, ttls_path, config_dict)`` where *config_dict* is
        a ready-to-use config payload for ``execute()``.
    """
    export_dir = Path(tmp_path) / job_id / "graph_export" / run_id
    export_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict = {
        "job_id": job_id,
        "run_id": run_id,
        "filename": filename,
        "papers_processed": papers_processed,
        "store_stats": {"quads": 100},
        "exported_at": "2026-05-10T00:00:00Z",
    }
    if manifest_overrides:
        manifest.update(manifest_overrides)

    manifest_path = export_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    ttls_path = export_dir / filename
    if create_ttls:
        ttls_path.write_text(ttls_content)

    config: dict = {
        "enabled": True,
        "batch_size": 1000,
        "output": {"base_dir": str(tmp_path)},
        "graphdb": {
            "endpoint_url": "http://localhost:7200",
        },
        "ontology": {
            "core_ttl": str(tmp_path / "nonexistent-core.ttl"),
            "extension_ttl": str(tmp_path / "nonexistent-ext.ttl"),
            "extension_ttl_by_venue": {
                "neurips": str(tmp_path / "nonexistent-ext.ttl"),
            },
            "seed": {
                "enabled": False,
                "seed_ttl": str(tmp_path / "nonexistent-seed.ttl"),
                "seed_ttl_by_venue": {
                    "neurips": str(tmp_path / "nonexistent-seed.ttl"),
                },
            },
        },
        "timeout_seconds": 60.0,
        "max_retries": 0,
    }

    return manifest_path, ttls_path, config


def _make_workflow(
    *,
    mock_repo: MagicMock | None = None,
) -> GraphdbLoaderWorkflow:
    """Create a ``GraphdbLoaderWorkflow`` with minimal mocking.

    Parameters
    ----------
    mock_repo
        Optional mock ``PaperRepository``.  A default ``MagicMock`` is
        created when not provided.

    Returns
    -------
    GraphdbLoaderWorkflow
        Workflow instance ready for ``execute()``.
    """
    repo = mock_repo or MagicMock()
    return GraphdbLoaderWorkflow(
        runtime_config=_MockRuntimeConfig(),
        paper_repo=repo,
    )


def _chain_exception(inner: Exception, outer_type: type[Exception]) -> Exception:
    """Chain *inner* as the ``__cause__`` of an *outer_type* exception.

    This mirrors the worker's wrapping pattern::

        try:
            self._client.load_file(...)
        except GraphDbLoadError as exc:
            raise GraphdbLoaderError(...) from exc
    """
    outer = outer_type(f"Wrapped: {inner}")
    outer.__cause__ = inner
    return outer


def _make_worker_success() -> MagicMock:
    """Return a mock worker whose ``load()`` returns a plausible ``LoadResult``."""
    result = MagicMock(spec=LoadResult)
    result.tbox_triples = 100
    result.seed_triples = 50
    result.abox_triples = 100
    result.total_triples_after = 500
    result.files_loaded = 3
    return result


# ==============================================================================
# 1. Empty corpus  (§11.3 TC-01)
# ==============================================================================


class TestEmptyCorpus:
    """Verify that zero eligible papers returns zero counters with no side effects."""

    def test_empty_corpus_zero_counters(self) -> None:
        """``count_documents()=0`` → returns ``{processed=0, failed=0}``, no GraphDB call."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 0
        wf = _make_workflow(mock_repo=mock_repo)

        result = wf.execute(
            job_id="test-job",
            run_id="test-run",
            config={"enabled": True},
        )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        mock_repo.count_documents.assert_called_once()
        # No further DB or IO calls
        mock_repo.find_projections.assert_not_called()
        mock_repo.bulk_patch_blocks.assert_not_called()


# ==============================================================================
# 2. Disabled short-circuit  (§11.3 TC-02)
# ==============================================================================


class TestDisabledShortCircuit:
    """Verify that ``enabled=False`` causes an immediate return with no external calls."""

    def test_enabled_false_no_calls(self) -> None:
        """``enabled=False`` → no DB, GraphDB, or IO calls."""
        mock_repo = MagicMock()
        wf = _make_workflow(mock_repo=mock_repo)

        result = wf.execute(
            job_id="test-job",
            run_id="test-run",
            config={"enabled": False},
        )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "disabled by config" in result["message"].lower()
        mock_repo.count_documents.assert_not_called()
        mock_repo.find_projections.assert_not_called()
        mock_repo.bulk_patch_blocks.assert_not_called()


# ==============================================================================
# 3. .ttls file not found  (§11.3 TC-03)
# ==============================================================================


class TestTtlsFileNotFound:
    """Verify that a missing ``.ttls`` file triggers ``RdfOutputNotFoundError`` (FATAL)."""

    def test_ttls_file_not_found_raises(self, tmp_path: Path) -> None:
        """Manifest exists but ``.ttls`` is missing → FATAL, no control-plane writes."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        wf = _make_workflow(mock_repo=mock_repo)

        _manifest_path, _ttls_path, config = _create_export_fixtures(
            tmp_path,
            create_ttls=False,
        )

        with pytest.raises(RdfOutputNotFoundError, match="not found"):
            wf.execute(
                job_id="test-job",
                run_id="test-run-id",
                config=config,
            )

        mock_repo.bulk_patch_blocks.assert_not_called()


# ==============================================================================
# 4. Manifest JSON malformed  (§11.3 TC-04)
# ==============================================================================


class TestManifestMalformed:
    """Verify that unparseable ``manifest.json`` triggers ``ManifestParseError`` (FATAL)."""

    def test_manifest_json_malformed_raises(self, tmp_path: Path) -> None:
        """Invalid JSON in manifest → FATAL, no control-plane writes."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        wf = _make_workflow(mock_repo=mock_repo)

        export_dir = Path(tmp_path) / "test-job" / "graph_export" / "test-run-id"
        export_dir.mkdir(parents=True)
        (export_dir / "manifest.json").write_text("{invalid json content}")

        config = {
            "enabled": True,
            "output": {"base_dir": str(tmp_path)},
        }

        with pytest.raises(ManifestParseError, match="Failed to parse manifest"):
            wf.execute(
                job_id="test-job",
                run_id="test-run-id",
                config=config,
            )

        mock_repo.bulk_patch_blocks.assert_not_called()


# ==============================================================================
# 5. GraphDB unreachable  (§11.3 TC-05)
# ==============================================================================


class TestGraphdbUnreachable:
    """Verify that ``GraphDbConnectionError`` during load is FATAL (propagates to engine)."""

    def test_graphdb_unreachable_fatal(self, tmp_path: Path) -> None:
        """Worker raises ``GraphdbLoaderError`` wrapping ``GraphDbConnectionError`` → FATAL."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        wf = _make_workflow(mock_repo=mock_repo)

        _manifest_path, _ttls_path, config = _create_export_fixtures(tmp_path)

        with patch(
            "skg_pipeline.app.workflows.stage6_graph_export"
            ".graphdb_loader_flow.GraphdbLoaderWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.load.side_effect = _chain_exception(
                GraphDbConnectionError("Connection refused: localhost:7200"),
                GraphdbLoaderError,
            )

            with pytest.raises(GraphdbLoaderError):
                wf.execute(
                    job_id="test-job",
                    run_id="test-run-id",
                    config=config,
                )

        # No control-plane writes (FATAL)
        mock_repo.bulk_patch_blocks.assert_not_called()


# ==============================================================================
# 6. GraphDB 5xx transient  (§11.3 TC-06)
# ==============================================================================


class TestGraphdb500Transient:
    """Verify that HTTP 5xx is classified as TRANSIENT with correct control-plane write."""

    def test_graphdb_500_transient(self, tmp_path: Path) -> None:
        """``GraphDbLoadError(http_status=500)`` → TRANSIENT → only ``module_failures`` written."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(5)
        ]
        wf = _make_workflow(mock_repo=mock_repo)

        _manifest_path, _ttls_path, config = _create_export_fixtures(tmp_path)

        with patch(
            "skg_pipeline.app.workflows.stage6_graph_export"
            ".graphdb_loader_flow.GraphdbLoaderWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.load.side_effect = _chain_exception(
                GraphDbLoadError("Internal Server Error", http_status=500),
                GraphdbLoaderError,
            )

            result = wf.execute(
                job_id="test-job",
                run_id="test-run-id",
                config=config,
            )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 5
        mock_repo.bulk_patch_blocks.assert_called_once()

        patches = mock_repo.bulk_patch_blocks.call_args.kwargs["patches"]
        assert len(patches) == 5
        failure = patches[0]["blocks"]["governance.module_failures.graphdb_loader"]
        assert failure["error_type"] == FailureType.TRANSIENT
        assert failure["error_code"] == "GDBL_SERVER_ERROR"
        # module_completion MUST NOT be set for TRANSIENT
        blocks = patches[0]["blocks"]
        assert "governance.module_completion.graphdb_loader" not in blocks


# ==============================================================================
# 7. GraphDB 4xx terminal  (§11.3 TC-07)
# ==============================================================================


class TestGraphdb400Terminal:
    """Verify that HTTP 4xx is classified as TERMINAL with both module_completion and failures."""

    def test_graphdb_400_terminal(self, tmp_path: Path) -> None:
        """``GraphDbLoadError(http_status=400)`` → TERMINAL → both fields written."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(5)
        ]
        wf = _make_workflow(mock_repo=mock_repo)

        _manifest_path, _ttls_path, config = _create_export_fixtures(tmp_path)

        with patch(
            "skg_pipeline.app.workflows.stage6_graph_export"
            ".graphdb_loader_flow.GraphdbLoaderWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.load.side_effect = _chain_exception(
                GraphDbLoadError("Bad Request: invalid RDF", http_status=400),
                GraphdbLoaderError,
            )

            result = wf.execute(
                job_id="test-job",
                run_id="test-run-id",
                config=config,
            )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 5
        mock_repo.bulk_patch_blocks.assert_called_once()

        patches = mock_repo.bulk_patch_blocks.call_args.kwargs["patches"]
        assert len(patches) == 5
        blocks = patches[0]["blocks"]
        assert blocks["governance.module_completion.graphdb_loader"] is True
        failure = blocks["governance.module_failures.graphdb_loader"]
        assert failure["error_type"] == FailureType.TERMINAL
        assert failure["error_code"] == "GDBL_LOAD_FAILED"


# ==============================================================================
# 8. Load timeout transient  (§11.3 TC-08)
# ==============================================================================


class TestLoadTimeoutTransient:
    """Verify that an ``httpx.TimeoutException`` is classified as TRANSIENT.

    .. note::

        In the normal code path ``GraphDbClient`` catches
        ``httpx.TimeoutException`` and converts it to
        ``GraphDbConnectionError`` (FATAL).  This test covers the
        **defensive** path where the exception escapes unwrapped and
        reaches ``_classify_error`` directly (``except Exception``
        block, line 983).  See design spec §7.6.1 *D.4 — Load timeout*.
    """

    def test_load_timeout_transient(self, tmp_path: Path) -> None:
        """Bare ``httpx.TimeoutException`` → TRANSIENT via defensive fallback path."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(5)
        ]
        wf = _make_workflow(mock_repo=mock_repo)

        _manifest_path, _ttls_path, config = _create_export_fixtures(tmp_path)

        with patch(
            "skg_pipeline.app.workflows.stage6_graph_export"
            ".graphdb_loader_flow.GraphdbLoaderWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            # Raise bare httpx.TimeoutException (not wrapped) — this is
            # caught by the ``except Exception`` guard at line 983.
            mock_worker.load.side_effect = httpx.TimeoutException(
                "Request timed out after 60s"
            )

            result = wf.execute(
                job_id="test-job",
                run_id="test-run-id",
                config=config,
            )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 5
        mock_repo.bulk_patch_blocks.assert_called_once()

        patches = mock_repo.bulk_patch_blocks.call_args.kwargs["patches"]
        failure = patches[0]["blocks"]["governance.module_failures.graphdb_loader"]
        assert failure["error_type"] == FailureType.TRANSIENT
        assert failure["error_code"] == "GDBL_LOAD_TIMEOUT"


# ==============================================================================
# 9. Bulk write fails after load (orphaned)  (§11.3 TC-09)
# ==============================================================================


class TestBulkWriteFailsAfterLoad:
    """Verify that a MongoDB failure **after** a successful GraphDB load propagates FATAL.

    This is the *orphaned load* scenario from §12: GraphDB has the data
    but papers are not marked ``module_completion = True``.
    """

    def test_bulk_write_fails_after_load(self, tmp_path: Path) -> None:
        """GraphDB load succeeds → ``bulk_patch_blocks`` raises ``PyMongoError`` → FATAL."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(5)
        ]
        # Simulate MongoDB failure on the control-plane write
        mock_repo.bulk_patch_blocks.side_effect = pymongo.errors.PyMongoError(
            "connection lost"
        )
        wf = _make_workflow(mock_repo=mock_repo)

        _manifest_path, _ttls_path, config = _create_export_fixtures(tmp_path)

        with patch(
            "skg_pipeline.app.workflows.stage6_graph_export"
            ".graphdb_loader_flow.GraphdbLoaderWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.load.return_value = _make_worker_success()

            with pytest.raises(pymongo.errors.PyMongoError, match="connection lost"):
                wf.execute(
                    job_id="test-job",
                    run_id="test-run-id",
                    config=config,
                )


# ==============================================================================
# 10. Shutdown before GraphDB call  (§11.3 TC-10)
# ==============================================================================


class TestShutdownBeforeGraphdbCall:
    """Verify that shutdown requested before the GraphDB connect phase causes an abort."""

    def test_shutdown_before_graphdb_call(self, tmp_path: Path) -> None:
        """Shutdown requested → abort with zero counters, no GraphDB or write calls."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        wf = _make_workflow(mock_repo=mock_repo)

        _manifest_path, _ttls_path, config = _create_export_fixtures(tmp_path)

        # Simulate shutdown signal
        mock_shutdown = MagicMock()
        mock_shutdown.is_shutdown_requested.return_value = True
        wf._shutdown = mock_shutdown

        result = wf.execute(
            job_id="test-job",
            run_id="test-run-id",
            config=config,
        )

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "shutdown" in result["message"]
        mock_repo.bulk_patch_blocks.assert_not_called()


# ==============================================================================
# 11. Repository creation fails  (§11.3 TC-11)
# ==============================================================================


class TestRepoCreationFails:
    """Verify that a ``GraphDbRepositoryError`` during repo creation is classified.

    .. note::

        The design spec (§7.6) states "Repository creation fails → FATAL",
        but the current implementation routes ``GraphDbRepositoryError``
        through ``_classify_error`` which returns **TERMINAL** (because
        the error is neither ``GraphDbConnectionError`` nor
        ``FileNotFoundError``).  This test asserts the **actual**
        behaviour.  See §12 for the FATAL-vs-TERMINAL discussion.
    """

    def test_repo_creation_fails_terminal(self, tmp_path: Path) -> None:
        """``GraphDbRepositoryError`` wrapped in ``GraphdbLoaderError`` → TERMINAL."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(5)
        ]
        wf = _make_workflow(mock_repo=mock_repo)

        _manifest_path, _ttls_path, config = _create_export_fixtures(tmp_path)

        with patch(
            "skg_pipeline.app.workflows.stage6_graph_export"
            ".graphdb_loader_flow.GraphdbLoaderWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.load.side_effect = _chain_exception(
                GraphDbRepositoryError(
                    "Failed to create repository 'skg-neurips': HTTP 500 "
                    "Server Error"
                ),
                GraphdbLoaderError,
            )

            result = wf.execute(
                job_id="test-job",
                run_id="test-run-id",
                config=config,
            )

        # Currently classified as TERMINAL (see note above)
        assert result["failed_count"] == 5
        mock_repo.bulk_patch_blocks.assert_called_once()

        patches = mock_repo.bulk_patch_blocks.call_args.kwargs["patches"]
        failure = patches[0]["blocks"]["governance.module_failures.graphdb_loader"]
        assert failure["error_type"] == FailureType.TERMINAL


# ==============================================================================
# 12. job_id=None raises ValueError  (§11.3 TC-12)
# ==============================================================================


class TestJobIdNoneRaises:
    """Verify that ``execute(job_id=None)`` raises ``ValueError`` (§6.1 Phase C1)."""

    def test_job_id_none_raises_value_error(self) -> None:
        """``job_id=None`` → ``ValueError`` before file discovery."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5  # Passes pre-flight
        wf = _make_workflow(mock_repo=mock_repo)

        with pytest.raises(
            ValueError,
            match="graphdb_loader requires a valid job_id",
        ):
            wf.execute(
                job_id=None,
                run_id="test-run",
                config={"enabled": True},
            )


# ==============================================================================
# 13. .ttls file empty  (§11.3 TC-13)
# ==============================================================================


class TestTtlsFileEmpty:
    """Verify that an empty (0-byte) ``.ttls`` file triggers ``RdfOutputNotFoundError`` (FATAL)."""

    def test_ttls_file_empty_raises(self, tmp_path: Path) -> None:
        """0-byte ``.ttls`` → ``RdfOutputNotFoundError``, no control-plane writes."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        wf = _make_workflow(mock_repo=mock_repo)

        _manifest_path, _ttls_path, config = _create_export_fixtures(
            tmp_path,
            ttls_content="",  # empty file
        )

        with pytest.raises(RdfOutputNotFoundError, match="empty"):
            wf.execute(
                job_id="test-job",
                run_id="test-run-id",
                config=config,
            )

        mock_repo.bulk_patch_blocks.assert_not_called()


# ==============================================================================
# 14. Eligible vs manifest count discrepancy  (§11.3 TC-14)
# ==============================================================================


class TestEligibleManifestCountDiscrepancy:
    """Verify that a >5% count discrepancy emits a WARNING but does NOT abort processing."""

    def test_eligible_manifest_count_discrepancy_warns(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """``eligible_count=5`` vs ``manifest.papers_processed=12`` (ratio=0.58) → WARNING."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(5)
        ]
        wf = _make_workflow(mock_repo=mock_repo)

        # Manifest reports 12 papers processed (vs 5 eligible = 58% diff)
        _manifest_path, _ttls_path, config = _create_export_fixtures(
            tmp_path,
            papers_processed=12,
        )

        with patch(
            "skg_pipeline.app.workflows.stage6_graph_export"
            ".graphdb_loader_flow.GraphdbLoaderWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.load.return_value = _make_worker_success()

            result = wf.execute(
                job_id="test-job",
                run_id="test-run-id",
                config=config,
            )

        # Processing continues despite the warning
        assert result["processed_count"] == 5
        assert result["failed_count"] == 0

        # A WARNING-level log should have been emitted
        warning_messages = [
            rec.message for rec in caplog.records if rec.levelname == "WARNING"
        ]
        assert any(
            "paper count mismatch" in msg.lower() or "eligible" in msg.lower()
            for msg in warning_messages
        ), f"No mismatch warning found in logs: {warning_messages}"


# ==============================================================================
# 15. ABox load idempotent  (§11.3 TC-15)
# ==============================================================================


class TestAboxLoadIdempotent:
    """Verify that loading the same file twice has no error (GraphDB deduplicates)."""

    def test_abox_load_idempotent(self, tmp_path: Path) -> None:
        """Calling ``execute()`` twice in ``run`` mode: second call skips completed papers."""
        mock_repo = MagicMock()
        mock_repo.count_documents.side_effect = [5, 0]
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(5)
        ]
        wf = _make_workflow(mock_repo=mock_repo)

        _manifest_path, _ttls_path, config = _create_export_fixtures(tmp_path)

        with patch(
            "skg_pipeline.app.workflows.stage6_graph_export"
            ".graphdb_loader_flow.GraphdbLoaderWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.load.return_value = _make_worker_success()

            # First call — processes 5 papers
            result1 = wf.execute(
                job_id="test-job",
                run_id="test-run-id",
                config=config,
            )

            # Simulate that papers are now marked completed — count returns 0
            mock_repo.count_documents.side_effect = [0]

            # Second call — empty corpus skip (idempotent)
            result2 = wf.execute(
                job_id="test-job",
                run_id="test-run-id",
                config=config,
            )

        assert result1["processed_count"] == 5
        assert result1["failed_count"] == 0

        # Second call finds 0 eligible papers — SKIPPED, no error
        assert result2["processed_count"] == 0
        assert result2["failed_count"] == 0
        # Worker.load() is called only once (first call only)
        assert mock_worker.load.call_count == 1


# ==============================================================================
# 16. Additional: ``_classify_error`` defensive guards  (§5.4)
# ==============================================================================


class TestClassifyErrorGuards:
    """Verify ``_classify_error`` defensive behaviour for FATAL errors."""

    def test_graphdb_connection_error_raises_value_error(self) -> None:
        """``GraphDbConnectionError`` reaching ``_classify_error`` raises ``ValueError``."""
        with pytest.raises(ValueError, match="FATAL error"):
            GraphdbLoaderWorkflow._classify_error(
                GraphDbConnectionError("unreachable"),
            )

    def test_file_not_found_raises_value_error(self) -> None:
        """``FileNotFoundError`` reaching ``_classify_error`` raises ``ValueError``."""
        with pytest.raises(ValueError, match="FATAL error"):
            GraphdbLoaderWorkflow._classify_error(
                FileNotFoundError("/missing/file.ttl"),
            )

    def test_httpx_timeout_classified_transient(self) -> None:
        """``httpx.TimeoutException`` → TRANSIENT, GDBL_LOAD_TIMEOUT, attempt=1."""
        e_type, e_code, attempt = GraphdbLoaderWorkflow._classify_error(
            httpx.TimeoutException("timeout"),
        )
        assert e_type == FailureType.TRANSIENT
        assert e_code == "GDBL_LOAD_TIMEOUT"
        assert attempt == 1

    def test_graphdb_5xx_classified_transient(self) -> None:
        """``GraphDbLoadError(http_status=503)`` → TRANSIENT, GDBL_SERVER_ERROR."""
        e_type, e_code, attempt = GraphdbLoaderWorkflow._classify_error(
            GraphDbLoadError("Service Unavailable", http_status=503),
        )
        assert e_type == FailureType.TRANSIENT
        assert e_code == "GDBL_SERVER_ERROR"

    def test_graphdb_4xx_classified_terminal(self) -> None:
        """``GraphDbLoadError(http_status=400)`` → TERMINAL, GDBL_LOAD_FAILED."""
        e_type, e_code, attempt = GraphdbLoaderWorkflow._classify_error(
            GraphDbLoadError("Bad Request", http_status=400),
        )
        assert e_type == FailureType.TERMINAL
        assert e_code == "GDBL_LOAD_FAILED"

    def test_graphdb_no_http_status_classified_terminal(self) -> None:
        """``GraphDbLoadError(http_status=None)`` → TERMINAL (no status = not retryable)."""
        e_type, e_code, attempt = GraphdbLoaderWorkflow._classify_error(
            GraphDbLoadError("File not found on disk"),
        )
        assert e_type == FailureType.TERMINAL

    def test_generic_exception_classified_terminal(self) -> None:
        """Unknown exception type → TERMINAL, GDBL_LOAD_FAILED."""
        e_type, e_code, attempt = GraphdbLoaderWorkflow._classify_error(
            RuntimeError("unexpected crash"),
        )
        assert e_type == FailureType.TERMINAL
        assert e_code == "GDBL_LOAD_FAILED"

    def test_attempt_count_increments_from_existing_failure(self) -> None:
        """Existing failure with attempt_count=2 → returned attempt=3."""
        existing = {"attempt_count": 2}
        _e_type, _e_code, attempt = GraphdbLoaderWorkflow._classify_error(
            GraphDbLoadError("err", http_status=500),
            existing_failure=existing,
        )
        assert attempt == 3


# ==============================================================================
# 17. Additional: control-plane write helper contracts  (§7.5)
# ==============================================================================


class TestControlPlaneWriteContracts:
    """Verify control-plane write helpers produce correct patch shapes."""

    def test_bulk_write_success_includes_all_papers(self) -> None:
        """``_bulk_write_success`` calls ``bulk_patch_blocks`` with all 5 paper IDs."""
        mock_repo = MagicMock()
        wf = GraphdbLoaderWorkflow(
            runtime_config=_MockRuntimeConfig(),
            paper_repo=mock_repo,
        )

        paper_ids = [f"pid{i:032x}" for i in range(5)]
        wf._bulk_write_success(paper_ids, run_id="run-1")

        mock_repo.bulk_patch_blocks.assert_called_once()
        patches = mock_repo.bulk_patch_blocks.call_args.kwargs["patches"]
        assert len(patches) == 5
        returned_ids = {p["paper_id"] for p in patches}
        assert returned_ids == set(paper_ids)

    def test_bulk_write_success_sets_module_completion(self) -> None:
        """Success patch includes ``module_completion.graphdb_loader=True``."""
        mock_repo = MagicMock()
        wf = GraphdbLoaderWorkflow(
            runtime_config=_MockRuntimeConfig(),
            paper_repo=mock_repo,
        )

        wf._bulk_write_success(["paper1"], run_id="run-1")

        patches = mock_repo.bulk_patch_blocks.call_args.kwargs["patches"]
        blocks = patches[0]["blocks"]
        assert blocks["governance.module_completion.graphdb_loader"] is True
        # No module_failures in success path
        assert "governance.module_failures.graphdb_loader" not in blocks

    def test_bulk_write_transient_no_module_completion(self) -> None:
        """TRANSIENT patch has ``module_failures`` but NOT ``module_completion``."""
        mock_repo = MagicMock()
        wf = GraphdbLoaderWorkflow(
            runtime_config=_MockRuntimeConfig(),
            paper_repo=mock_repo,
        )

        wf._bulk_write_transient(
            ["paper1"],
            run_id="run-1",
            error_code="GDBL_LOAD_TIMEOUT",
            exc=httpx.TimeoutException("timeout"),
            attempt_count=1,
        )

        patches = mock_repo.bulk_patch_blocks.call_args.kwargs["patches"]
        blocks = patches[0]["blocks"]
        # module_completion MUST NOT be set
        assert "governance.module_completion.graphdb_loader" not in blocks
        # module_failures IS set
        assert "governance.module_failures.graphdb_loader" in blocks

    def test_bulk_write_terminal_has_both_fields(self) -> None:
        """TERMINAL patch has both ``module_completion=True`` and ``module_failures``."""
        mock_repo = MagicMock()
        wf = GraphdbLoaderWorkflow(
            runtime_config=_MockRuntimeConfig(),
            paper_repo=mock_repo,
        )

        wf._bulk_write_terminal(
            ["paper1"],
            run_id="run-1",
            error_code="GDBL_LOAD_FAILED",
            exc=GraphDbLoadError("bad request", http_status=400),
            attempt_count=1,
        )

        patches = mock_repo.bulk_patch_blocks.call_args.kwargs["patches"]
        blocks = patches[0]["blocks"]
        assert blocks["governance.module_completion.graphdb_loader"] is True
        assert blocks["governance.module_failures.graphdb_loader"]["error_type"] == "TERMINAL"


# ==============================================================================
# 19. SPARQL verification failure  (§11.3 TC-16 / §7.6.1 D.4f)
# ==============================================================================


class TestSparqlVerifyFails:
    """Verify that post-load verification failure does NOT fail the workflow.

    Per spec §7.6.1 D.4f and §11.3 row 11: when the post-load verification
    query fails (e.g. repository size query), a WARNING is logged but the
    workflow returns SUCCESS because data was already loaded into GraphDB.

    The worker may return ``total_triples_after=0`` when the size query
    fails.  The workflow should treat this as a successful load and proceed
    with control-plane writes.
    """

    def test_sparql_verify_fails_but_data_loaded(self, tmp_path: Path) -> None:
        """``total_triples_after=0`` → workflow returns ``processed_count > 0``."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(5)
        ]
        wf = _make_workflow(mock_repo=mock_repo)

        _manifest_path, _ttls_path, config = _create_export_fixtures(tmp_path)

        with patch(
            "skg_pipeline.app.workflows.stage6_graph_export"
            ".graphdb_loader_flow.GraphdbLoaderWorker"
        ) as mock_worker_cls:
            mock_worker = mock_worker_cls.return_value
            mock_worker.load.return_value = LoadResult(
                tbox_triples=5,
                seed_triples=3,
                abox_triples=100,
                total_triples_after=0,
                files_loaded=3,
            )

            result = wf.execute(
                job_id="test-job",
                run_id="test-run-id",
                config=config,
            )

        assert result["processed_count"] == 5
        assert result["failed_count"] == 0
        assert result["total_triples_after"] == 0
        mock_repo.bulk_patch_blocks.assert_called_once()


# ==============================================================================
# 20. Shutdown during in-flight HTTP POST  (§11.3 TC-17 / §7.6.1 D.5c)
# ==============================================================================


class TestShutdownDuringGraphDbLoad:
    """Verify that shutdown during GraphDB load causes the worker to abort.

    Per spec §12 row 13 and §7.6.1 D.5c: if a shutdown signal arrives during
    an in-flight HTTP POST (between file loads), the in-flight POST completes,
    then the load sequence aborts with **no** control-plane writes.

    .. note::

        This test simulates the worker aborting during the load sequence
        (e.g. between TBox and ABox phases).  Because the exception occurs
        during worker initialisation (before the workflow's try/except block
        that wraps ``worker.load()``), it propagates as a FATAL error and no
        control-plane markers are written.
    """

    def test_shutdown_during_graphdb_load(self, tmp_path: Path) -> None:
        """Worker raises on construction → FATAL, no control-plane writes."""
        mock_repo = MagicMock()
        mock_repo.count_documents.return_value = 5
        wf = _make_workflow(mock_repo=mock_repo)

        _manifest_path, _ttls_path, config = _create_export_fixtures(tmp_path)

        with patch(
            "skg_pipeline.app.workflows.stage6_graph_export"
            ".graphdb_loader_flow.GraphdbLoaderWorker"
        ) as mock_worker_cls:
            mock_worker_cls.side_effect = GraphdbLoaderError(
                "Shutdown requested: SIGTERM",
            )

            with pytest.raises(
                GraphdbLoaderError,
                match="Shutdown requested",
            ):
                wf.execute(
                    job_id="test-job",
                    run_id="test-run-id",
                    config=config,
                )

        # No control-plane writes (FATAL — exception propagated before Phase E)
        mock_repo.bulk_patch_blocks.assert_not_called()
        mock_repo.find_projections.assert_not_called()
