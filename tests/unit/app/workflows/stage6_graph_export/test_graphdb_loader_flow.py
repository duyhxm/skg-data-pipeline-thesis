"""Comprehensive tests for GraphdbLoaderWorkflow.

Covers query filter shapes, execution modes, error classification,
config materialization, and execute() flow with mocked dependencies.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow import (
    GraphdbLoaderWorkflow,
)
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType
from skg_pipeline.infrastructure.graphdb.errors import (
    GraphDbConnectionError,
    GraphDbLoadError,
)
from skg_pipeline.infrastructure.graphdb.port import GraphDbPort
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.modules.stage6_graph_export.graphdb_loader import (
    GraphdbLoaderError,
    LoadResult,
)

# ==============================================================================
# Mock config models
# ==============================================================================


class _MockGraphdbConfig:
    """Simulates GraphdbConnectionConfig without Pydantic dependency."""

    def __init__(self) -> None:
        self.endpoint_url = "http://localhost:7200"
        self.repository_id_template = "skg-{venue}"
        self.username: str | None = None
        self.password_env: str | None = None
        self.timeout_seconds: float = 300.0
        self.max_retries: int = 0

    def model_dump(self, exclude_none: bool = True) -> dict:  # noqa: ARG002
        return {
            "endpoint_url": self.endpoint_url,
            "repository_id_template": self.repository_id_template,
            "username": self.username,
            "password_env": self.password_env,
        }


class _MockOntologyConfig:
    """Simulates OntologyLoadingConfig."""

    def __init__(self) -> None:
        self.core_ttl = "src/skg_pipeline/infrastructure/ontology/skg-core.ttl"
        self.extension_ttl_by_venue = {"neurips": "src/skg_pipeline/infrastructure/ontology/skg-neurips-extension.ttl"}
        self.seed = _MockSeedConfig()

    def model_dump(self, exclude_none: bool = True) -> dict:  # noqa: ARG002
        return {
            "core_ttl": self.core_ttl,
            "extension_ttl_by_venue": self.extension_ttl_by_venue,
            "seed": self.seed.model_dump(),
        }


class _MockSeedConfig:
    """Simulates SeedLoadingConfig."""

    enabled: bool = False
    seed_ttl_by_venue: dict[str, str] = {"neurips": "src/skg_pipeline/infrastructure/ontology/skg-neurips-seed.ttl"}

    def model_dump(self, exclude_none: bool = True) -> dict:  # noqa: ARG002
        return {
            "enabled": self.enabled,
            "seed_ttl_by_venue": self.seed_ttl_by_venue,
        }


class _MockOutputDiscoveryConfig:
    """Simulates GraphdbOutputDiscoveryConfig."""

    base_dir: str = "/tmp/test_pipeline"
    rdf_run_id: str | None = None

    def model_dump(self, exclude_none: bool = True) -> dict:  # noqa: ARG002
        result: dict = {"base_dir": self.base_dir}
        if self.rdf_run_id is not None:
            result["rdf_run_id"] = self.rdf_run_id
        return result


class MockGraphdbLoaderConfig:
    """Simulates GraphdbLoaderModuleConfig without Pydantic dependency."""

    enabled: bool = True
    batch_size: int = 5000
    auto_create_repo: bool = True
    clear_before_load: bool = False
    timeout_seconds: float = 300.0
    max_retries: int = 3

    def __init__(self) -> None:
        self.graphdb = _MockGraphdbConfig()
        self.ontology = _MockOntologyConfig()
        self.output = _MockOutputDiscoveryConfig()

    def model_dump(self, exclude_none: bool = True) -> dict:  # noqa: ARG002
        return {
            "enabled": self.enabled,
            "batch_size": self.batch_size,
            "auto_create_repo": self.auto_create_repo,
            "clear_before_load": self.clear_before_load,
            "graphdb": self.graphdb.model_dump(),
            "ontology": self.ontology.model_dump(),
            "output": self.output.model_dump(),
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
        }


class MockExportStageConfig:
    """Simulates ExportStageConfig."""

    graphdb_loader: MockGraphdbLoaderConfig = MockGraphdbLoaderConfig()


class MockStageConfigBundle:
    """Simulates StageConfigBundle."""

    export: MockExportStageConfig = MockExportStageConfig()


class MockRuntimeConfig:
    """Minimal mock for RuntimeConfig used by GraphdbLoaderWorkflow."""

    stages: MockStageConfigBundle = MockStageConfigBundle()


# ==============================================================================
# Helpers
# ==============================================================================


def make_workflow_instance() -> GraphdbLoaderWorkflow:
    """Create a minimal GraphdbLoaderWorkflow instance with minimal mock config.

    Uses __new__() to bypass __init__(), then manually sets required attrs.
    The execute() tests use their own fixtures with proper mocks.
    """
    wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
    wf.runtime_config = MockRuntimeConfig()
    wf.paper_repo = MagicMock(spec=PaperRepository)
    return wf


@pytest.fixture
def mock_paper_repo() -> MagicMock:
    """Create a standard mock PaperRepository for execute() tests."""
    repo = MagicMock(spec=PaperRepository)
    repo.count_documents.return_value = 10
    repo.find_projections.return_value = [
        {"paper_id": f"pid{i:032x}"} for i in range(10)
    ]
    repo.bulk_patch_blocks.return_value = None
    repo.bulk_write.return_value = None
    return repo


@pytest.fixture
def mock_graphdb_client() -> MagicMock:
    """Create a standard mock GraphDbPort client for execute() tests."""
    client = MagicMock(spec=GraphDbPort)
    client.repository_exists.return_value = True
    client.load_file.return_value = 200
    client.get_repository_size.return_value = 1000
    return client


def make_load_result(
    tbox_triples: int = 50,
    seed_triples: int = 10,
    abox_triples: int = 500,
    total_triples_after: int = 560,
    files_loaded: int = 3,
) -> LoadResult:
    """Create a LoadResult with default test values."""
    return LoadResult(
        tbox_triples=tbox_triples,
        seed_triples=seed_triples,
        abox_triples=abox_triples,
        total_triples_after=total_triples_after,
        files_loaded=files_loaded,
    )


def create_manifest_data(
    papers_processed: int = 10,
    job_id: str = "test_job",
    run_id: str = "run1",
) -> dict:
    """Create realistic manifest data for file discovery mocking."""
    return {
        "job_id": job_id,
        "run_id": run_id,
        "filename": "skg-test.ttls",
        "papers_processed": papers_processed,
        "exported_at": "2025-01-15T10:00:00Z",
        "store_stats": {"named_nodes": 100, "quads": 500, "quoted_triples": 5},
    }


# ==============================================================================
# 1. Query filter shapes (§7.3 Mode Truth Table)
# ==============================================================================


class TestQueryFilter:
    """Verify mode-aware MongoDB query filter construction per §7.3."""

    def test_query_filter_run_mode(self) -> None:
        """Run mode: job_id + rdf_converter complete + graphdb_loader not done + no terminal failure."""
        q = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.RUN,
        )
        assert q["audit.job_id"] == "test_job"
        assert q["governance.module_completion.rdf_converter"] is True
        assert q["governance.module_completion.graphdb_loader"] == {"$ne": True}
        assert q["governance.module_failures.graphdb_loader.error_type"] == {
            "$ne": "TERMINAL",
        }

    def test_query_filter_continue_mode(self) -> None:
        """Continue mode: same filter as run mode (identical eligibility)."""
        q_run = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.RUN,
        )
        q_cont = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.CONTINUE,
        )
        assert q_run == q_cont

    def test_query_filter_reprocess_mode(self) -> None:
        """Reprocess mode: only job_id + rdf_converter completion predicate."""
        q = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.REPROCESS,
        )
        expected = {
            "audit.job_id": "test_job",
            "governance.module_completion.rdf_converter": True,
        }
        assert q == expected

    def test_query_filter_run_skips_completed(self) -> None:
        """Run mode excludes papers with graphdb_loader already completed."""
        q = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.RUN,
        )
        assert q["governance.module_completion.graphdb_loader"] == {"$ne": True}

    def test_query_filter_run_excludes_no_rdf(self) -> None:
        """Run mode: papers without rdf_converter are excluded."""
        q = GraphdbLoaderWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.RUN,
        )
        assert q["governance.module_completion.rdf_converter"] is True

    def test_no_job_id_omits_audit_field(self) -> None:
        """Without job_id, audit.job_id is not added to the filter."""
        q = GraphdbLoaderWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.RUN,
        )
        assert "audit.job_id" not in q
        assert q["governance.module_completion.rdf_converter"] is True

    def test_unknown_mode_raises_value_error(self) -> None:
        """Unrecognized execution mode raises ValueError."""
        with pytest.raises(ValueError, match="Unknown execution mode"):
            GraphdbLoaderWorkflow._build_query_filter(
                job_id="test",
                execution_mode="INVALID",  # type: ignore[arg-type]
            )


# ==============================================================================
# 2. Error classification (§5.4)
# ==============================================================================


class TestClassifyError:
    """Verify _classify_error maps exception types correctly."""

    def test_classify_connection_error(self) -> None:
        """GraphDbConnectionError raises ValueError (FATAL guard)."""
        wf = make_workflow_instance()
        with pytest.raises(ValueError, match="FATAL error"):
            wf._classify_error(
                GraphDbConnectionError("unreachable"),
            )

    def test_classify_file_not_found_defensive_guard(self) -> None:
        """FileNotFoundError raises ValueError (FATAL guard)."""
        wf = make_workflow_instance()
        with pytest.raises(ValueError, match="FATAL error"):
            wf._classify_error(
                FileNotFoundError("file missing"),
            )

    def test_classify_timeout_transient(self) -> None:
        """httpx.TimeoutException maps to TRANSIENT / GDBL_LOAD_TIMEOUT."""
        wf = make_workflow_instance()
        e_type, e_code, attempt = wf._classify_error(
            httpx.TimeoutException("connection timed out"),
        )
        assert e_type == FailureType.TRANSIENT
        assert e_code == "GDBL_LOAD_TIMEOUT"
        assert attempt == 1

    def test_classify_server_error_transient(self) -> None:
        """GraphDbLoadError with HTTP 503 maps to TRANSIENT / GDBL_SERVER_ERROR."""
        wf = make_workflow_instance()
        e_type, e_code, attempt = wf._classify_error(
            GraphDbLoadError("server overload", http_status=503),
        )
        assert e_type == FailureType.TRANSIENT
        assert e_code == "GDBL_SERVER_ERROR"
        assert attempt == 1

    def test_classify_client_error_terminal(self) -> None:
        """GraphDbLoadError with HTTP 400 maps to TERMINAL / GDBL_LOAD_FAILED."""
        wf = make_workflow_instance()
        e_type, e_code, attempt = wf._classify_error(
            GraphDbLoadError("bad request", http_status=400),
        )
        assert e_type == FailureType.TERMINAL
        assert e_code == "GDBL_LOAD_FAILED"
        assert attempt == 1

    def test_classify_auto_upgrade(self) -> None:
        """TRANSIENT with attempt_count >= max_retries upgrades to TERMINAL."""
        wf = make_workflow_instance()
        e_type, e_code, attempt = wf._classify_error(
            httpx.TimeoutException("timeout"),
            existing_failure={"attempt_count": 3},
            max_retries=3,
        )
        assert e_type == FailureType.TERMINAL
        assert e_code == "GDBL_RETRIES_EXHAUSTED"
        assert attempt == 4

    def test_classify_auto_upgrade_not_exhausted(self) -> None:
        """TRANSIENT with attempt_count < max_retries stays TRANSIENT."""
        wf = make_workflow_instance()
        e_type, e_code, attempt = wf._classify_error(
            httpx.TimeoutException("timeout"),
            existing_failure={"attempt_count": 1},
            max_retries=3,
        )
        assert e_type == FailureType.TRANSIENT
        assert e_code == "GDBL_LOAD_TIMEOUT"
        assert attempt == 2

    def test_classify_auto_upgrade_zero_max_retries(self) -> None:
        """When max_retries=0, TRANSIENT stays TRANSIENT regardless of attempts."""
        wf = make_workflow_instance()
        e_type, e_code, attempt = wf._classify_error(
            httpx.TimeoutException("timeout"),
            existing_failure={"attempt_count": 5},
            max_retries=0,
        )
        assert e_type == FailureType.TRANSIENT
        assert e_code == "GDBL_LOAD_TIMEOUT"
        assert attempt == 6

    def test_classify_attempt_count_increment(self) -> None:
        """existing_failure attempt_count is incremented by 1."""
        wf = make_workflow_instance()
        _, _, attempt = wf._classify_error(
            RuntimeError("generic"),
            existing_failure={"attempt_count": 2},
        )
        assert attempt == 3

    def test_classify_attempt_starts_at_one(self) -> None:
        """No existing_failure → attempt_count starts at 1."""
        wf = make_workflow_instance()
        _, _, attempt = wf._classify_error(
            RuntimeError("generic"),
        )
        assert attempt == 1

    def test_classify_generic_error_terminal(self) -> None:
        """Unclassified exceptions map to TERMINAL / GDBL_LOAD_FAILED."""
        wf = make_workflow_instance()
        e_type, e_code, attempt = wf._classify_error(
            RuntimeError("unexpected"),
        )
        assert e_type == FailureType.TERMINAL
        assert e_code == "GDBL_LOAD_FAILED"
        assert attempt == 1

    def test_classify_load_error_no_http_status_terminal(self) -> None:
        """GraphDbLoadError with no http_status maps to TERMINAL."""
        wf = make_workflow_instance()
        e_type, e_code, attempt = wf._classify_error(
            GraphDbLoadError("generic load error"),
        )
        assert e_type == FailureType.TERMINAL
        assert e_code == "GDBL_LOAD_FAILED"
        assert attempt == 1


# ==============================================================================
# 3. Config helpers
# ==============================================================================


class TestConfigHelpers:
    """Verify _merge_config_defaults and _materialize_stage_defaults."""

    def test_merge_simple_overrides(self) -> None:
        """Simple key-value overrides work."""
        merged = GraphdbLoaderWorkflow._merge_config_defaults(
            {"a": 1, "b": 2},
            {"b": 3, "c": 4},
        )
        assert merged == {"a": 1, "b": 3, "c": 4}

    def test_merge_config_deep(self) -> None:
        """Nested dicts are deep-merged, scalars overridden."""
        defaults = {"output": {"dir": "/tmp", "format": "ttl"}, "batch_size": 5000}
        overrides = {"output": {"dir": "/new/path"}}
        merged = GraphdbLoaderWorkflow._merge_config_defaults(defaults, overrides)
        assert merged["output"]["dir"] == "/new/path"
        assert merged["output"]["format"] == "ttl"
        assert merged["batch_size"] == 5000

    def test_merge_empty_overrides(self) -> None:
        """Empty overrides return defaults unchanged."""
        merged = GraphdbLoaderWorkflow._merge_config_defaults({"a": 1}, {})
        assert merged == {"a": 1}

    def test_merge_empty_defaults(self) -> None:
        """Empty defaults with overrides return overrides."""
        merged = GraphdbLoaderWorkflow._merge_config_defaults({}, {"a": 1})
        assert merged == {"a": 1}

    def test_materialize_stage_defaults_pydantic(self) -> None:
        """Pydantic model with model_dump() returns flat dict."""
        cfg = MockGraphdbLoaderConfig()
        result = GraphdbLoaderWorkflow._materialize_stage_defaults(cfg)
        assert result["enabled"] is True
        assert result["batch_size"] == 5000
        assert "graphdb" in result
        assert "ontology" in result

    def test_materialize_stage_defaults_mapping(self) -> None:
        """Plain dict → same dict returned."""
        data = {"enabled": True, "batch_size": 100, "timeout_seconds": 60.0}
        result = GraphdbLoaderWorkflow._materialize_stage_defaults(data)
        assert result == data

    def test_materialize_none_returns_empty(self) -> None:
        """None input returns empty dict."""
        result = GraphdbLoaderWorkflow._materialize_stage_defaults(None)
        assert result == {}

    def test_materialize_empty_mapping(self) -> None:
        """Empty dict returns empty dict."""
        result = GraphdbLoaderWorkflow._materialize_stage_defaults({})
        assert result == {}


# ==============================================================================
# 4. Execute flow — integration tests with mocked dependencies
# ==============================================================================


def _setup_file_discovery_patches(
    tmp_path: Path,
    job_id: str = "test_job",
    run_id: str = "run1",
    manifest_data: dict | None = None,
) -> dict:
    """Set up file discovery so execute() finds a valid manifest.

    Creates directories and files at the path that the workflow resolves:
    ``{base_dir}/{job_id}/graph_export/{run_id}/manifest.json``.

    Returns a dict with ``ttls_path``, ``manifest_path``, and
    ``manifest_data``.
    """
    if manifest_data is None:
        manifest_data = create_manifest_data(job_id=job_id, run_id=run_id)

    # The workflow resolves: Path(base_dir) / str(job_id) / "graph_export"
    # then tries candidate_run_ids including run_id.
    graph_export_run_dir = tmp_path / job_id / "graph_export" / run_id
    graph_export_run_dir.mkdir(parents=True, exist_ok=True)

    # Create the .ttls file referenced in the manifest
    ttls_filename = manifest_data.get("filename", "skg-test.ttls")
    ttls_file = graph_export_run_dir / ttls_filename
    ttls_file.write_text("some turtle content")

    manifest_path = graph_export_run_dir / "manifest.json"

    return {
        "ttls_path": ttls_file,
        "manifest_path": manifest_path,
        "manifest_data": manifest_data,
    }


class TestExecuteFlow:
    """Execute() flow tests with all dependencies mocked."""

    # ------------------------------------------------------------------
    # 4a. Disabled short-circuit
    # ------------------------------------------------------------------

    def test_disabled_short_circuit(self) -> None:
        """enabled=False returns immediately, no DB or GraphDB calls."""
        runtime = MockRuntimeConfig()
        runtime.stages.export.graphdb_loader.enabled = False
        mock_repo = MagicMock(spec=PaperRepository)

        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.runtime_config = runtime
        wf.paper_repo = mock_repo

        result = wf.execute(job_id="test_job", run_id="run1", config={})

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "disabled by config" in result["message"].lower()
        mock_repo.count_documents.assert_not_called()
        mock_repo.find_projections.assert_not_called()
        mock_repo.bulk_patch_blocks.assert_not_called()

    # ------------------------------------------------------------------
    # 4b. Empty corpus
    # ------------------------------------------------------------------

    def test_empty_corpus_skipped(self) -> None:
        """count_documents returns 0 → zero counters, no GraphDB calls."""
        runtime = MockRuntimeConfig()
        runtime.stages.export.graphdb_loader.enabled = True
        mock_repo = MagicMock(spec=PaperRepository)
        mock_repo.count_documents.return_value = 0

        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.runtime_config = runtime
        wf.paper_repo = mock_repo

        result = wf.execute(job_id="test_job", run_id="run1", config={})

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "eligible" in result["message"].lower() or "skipped" in result["message"].lower()
        mock_repo.count_documents.assert_called_once()
        mock_repo.find_projections.assert_not_called()

    # ------------------------------------------------------------------
    # 4c. Successful full execution
    # ------------------------------------------------------------------

    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphDbClient")
    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphdbLoaderWorker")
    def test_successful_load_writes_completion(
        self,
        mock_worker_cls: MagicMock,
        mock_client_cls: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Successful load: module_completion=True, module_failures unset."""
        # Configure runtime to point at tmp_path for file discovery
        runtime = MockRuntimeConfig()
        runtime.stages.export.graphdb_loader.output.base_dir = str(tmp_path)
        runtime.stages.export.graphdb_loader.enabled = True

        mock_repo = MagicMock(spec=PaperRepository)
        mock_repo.count_documents.return_value = 10
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(10)
        ]

        # Set up file discovery
        files = _setup_file_discovery_patches(tmp_path)
        files["manifest_path"].write_text(
            __import__("json").dumps(files["manifest_data"]),
        )

        # Mock worker to succeed
        mock_worker = mock_worker_cls.return_value
        mock_worker.load.return_value = make_load_result()

        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.runtime_config = runtime
        wf.paper_repo = mock_repo

        result = wf.execute(job_id="test_job", run_id="run1", config={})

        assert result["processed_count"] == 10
        assert result["failed_count"] == 0
        assert result["tbox_triples"] == 50
        assert result["seed_triples"] == 10
        assert result["abox_triples"] == 500
        assert result["total_triples_after"] == 560

        # Verify bulk_patch_blocks was called for success
        assert mock_repo.bulk_patch_blocks.called
        assert mock_repo.bulk_write.called

    # ------------------------------------------------------------------
    # 4d. Success unsets previous failures (test 18)
    # ------------------------------------------------------------------

    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphDbClient")
    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphdbLoaderWorker")
    def test_success_unsets_previous_failures(
        self,
        mock_worker_cls: MagicMock,
        mock_client_cls: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Successful load: _bulk_write_success calls _bulk_unset_failures."""
        runtime = MockRuntimeConfig()
        runtime.stages.export.graphdb_loader.output.base_dir = str(tmp_path)
        runtime.stages.export.graphdb_loader.enabled = True

        mock_repo = MagicMock(spec=PaperRepository)
        mock_repo.count_documents.return_value = 5
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(5)
        ]

        files = _setup_file_discovery_patches(tmp_path)
        files["manifest_path"].write_text(
            __import__("json").dumps(files["manifest_data"]),
        )

        mock_worker = mock_worker_cls.return_value
        mock_worker.load.return_value = make_load_result()

        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.runtime_config = runtime
        wf.paper_repo = mock_repo

        # Spy on _bulk_unset_failures
        with patch.object(wf, "_bulk_unset_failures") as mock_unset:
            wf.execute(job_id="test_job", run_id="run1", config={})

        # _bulk_write_success calls _bulk_unset_failures for all paper_ids
        mock_unset.assert_called_once()

    # ------------------------------------------------------------------
    # 4e. All paths update audit trail (test 19)
    # ------------------------------------------------------------------

    def _check_audit_fields_in_patches(self, mock_repo: MagicMock) -> bool:
        """Check that bulk_patch_blocks patches include audit fields."""
        if not mock_repo.bulk_patch_blocks.called:
            return False
        for call_args in mock_repo.bulk_patch_blocks.call_args_list:
            _args, kwargs = call_args
            patches = kwargs.get("patches", [])
            if not patches:
                continue
            for p in patches:
                blocks = p.get("blocks", {})
                if "audit.last_updated_at" not in blocks:
                    return False
                if "audit.last_updated_by_run_id" not in blocks:
                    return False
        return True

    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphDbClient")
    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphdbLoaderWorker")
    def test_all_paths_update_audit_trail_success(
        self,
        mock_worker_cls: MagicMock,
        mock_client_cls: MagicMock,
        tmp_path: Path,
    ) -> None:
        """SUCCESS path: audit.last_updated_at and audit.last_updated_by_run_id set."""
        runtime = MockRuntimeConfig()
        runtime.stages.export.graphdb_loader.output.base_dir = str(tmp_path)
        runtime.stages.export.graphdb_loader.enabled = True

        mock_repo = MagicMock(spec=PaperRepository)
        mock_repo.count_documents.return_value = 5
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(5)
        ]

        files = _setup_file_discovery_patches(tmp_path)
        files["manifest_path"].write_text(
            __import__("json").dumps(files["manifest_data"]),
        )

        mock_worker = mock_worker_cls.return_value
        mock_worker.load.return_value = make_load_result()

        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.runtime_config = runtime
        wf.paper_repo = mock_repo

        wf.execute(job_id="test_job", run_id="run1", config={})

        # Capture the bulk_patch_blocks calls and check audit fields
        found_audit = False
        for call_args in mock_repo.bulk_patch_blocks.call_args_list:
            _args, kwargs = call_args
            patches = kwargs.get("patches", [])
            for p in patches:
                blocks = p.get("blocks", {})
                if "audit.last_updated_at" in blocks and "audit.last_updated_by_run_id" in blocks:
                    found_audit = True
        assert found_audit, "SUCCESS patches must include audit trail fields"

    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphDbClient")
    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphdbLoaderWorker")
    def test_all_paths_update_audit_trail_transient(
        self,
        mock_worker_cls: MagicMock,
        mock_client_cls: MagicMock,
        tmp_path: Path,
    ) -> None:
        """TRANSIENT path: audit.last_updated_at and audit.last_updated_by_run_id set."""
        runtime = MockRuntimeConfig()
        runtime.stages.export.graphdb_loader.output.base_dir = str(tmp_path)
        runtime.stages.export.graphdb_loader.enabled = True

        mock_repo = MagicMock(spec=PaperRepository)
        mock_repo.count_documents.return_value = 5
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(5)
        ]

        files = _setup_file_discovery_patches(tmp_path)
        files["manifest_path"].write_text(
            __import__("json").dumps(files["manifest_data"]),
        )

        # Worker raises TRANSIENT error
        mock_worker = mock_worker_cls.return_value
        mock_worker.load.side_effect = GraphdbLoaderError("timeout")
        # The GraphdbLoaderError wraps an httpx.TimeoutException
        mock_worker.load.side_effect = GraphdbLoaderError("timeout")
        mock_worker.load.side_effect.__cause__ = httpx.TimeoutException("connection timed out")

        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.runtime_config = runtime
        wf.paper_repo = mock_repo

        wf.execute(job_id="test_job", run_id="run1", config={})

        found_audit = False
        for call_args in mock_repo.bulk_patch_blocks.call_args_list:
            _args, kwargs = call_args
            patches = kwargs.get("patches", [])
            for p in patches:
                blocks = p.get("blocks", {})
                if "audit.last_updated_at" in blocks and "audit.last_updated_by_run_id" in blocks:
                    found_audit = True
        assert found_audit, "TRANSIENT patches must include audit trail fields"

    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphDbClient")
    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphdbLoaderWorker")
    def test_all_paths_update_audit_trail_terminal(
        self,
        mock_worker_cls: MagicMock,
        mock_client_cls: MagicMock,
        tmp_path: Path,
    ) -> None:
        """TERMINAL path: audit.last_updated_at and audit.last_updated_by_run_id set."""
        runtime = MockRuntimeConfig()
        runtime.stages.export.graphdb_loader.output.base_dir = str(tmp_path)
        runtime.stages.export.graphdb_loader.enabled = True

        mock_repo = MagicMock(spec=PaperRepository)
        mock_repo.count_documents.return_value = 5
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(5)
        ]

        files = _setup_file_discovery_patches(tmp_path)
        files["manifest_path"].write_text(
            __import__("json").dumps(files["manifest_data"]),
        )

        # Worker raises TERMINAL error
        mock_worker = mock_worker_cls.return_value
        mock_worker.load.side_effect = GraphdbLoaderError("bad request")
        mock_worker.load.side_effect.__cause__ = GraphDbLoadError("bad request", http_status=400)

        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.runtime_config = runtime
        wf.paper_repo = mock_repo

        wf.execute(job_id="test_job", run_id="run1", config={})

        found_audit = False
        for call_args in mock_repo.bulk_patch_blocks.call_args_list:
            _args, kwargs = call_args
            patches = kwargs.get("patches", [])
            for p in patches:
                blocks = p.get("blocks", {})
                if "audit.last_updated_at" in blocks and "audit.last_updated_by_run_id" in blocks:
                    found_audit = True
        assert found_audit, "TERMINAL patches must include audit trail fields"

    # ------------------------------------------------------------------
    # 4f. job_id=None raises ValueError (test 20)
    # ------------------------------------------------------------------

    def test_job_id_none_raises(self) -> None:
        """job_id=None in execute() raises ValueError."""
        runtime = MockRuntimeConfig()
        runtime.stages.export.graphdb_loader.enabled = True
        mock_repo = MagicMock(spec=PaperRepository)
        mock_repo.count_documents.return_value = 10

        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.runtime_config = runtime
        wf.paper_repo = mock_repo

        with pytest.raises(ValueError, match="job_id"):
            wf.execute(job_id=None, run_id="run1", config={})

    # ------------------------------------------------------------------
    # 4g. _build_query_filter with job_id=None (test 20 extension)
    # ------------------------------------------------------------------

    def test_build_query_filter_job_id_none(self) -> None:
        """_build_query_filter with job_id=None omits audit.job_id (graceful)."""
        q = GraphdbLoaderWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.RUN,
        )
        assert "audit.job_id" not in q
        assert q["governance.module_completion.rdf_converter"] is True

    # ------------------------------------------------------------------
    # 4h. Control-plane write: _bulk_write_success with $unset
    # ------------------------------------------------------------------

    def test_bulk_write_success_unsets_failures(self) -> None:
        """_bulk_write_success includes $unset for module_failures.graphdb_loader."""
        mock_repo = MagicMock(spec=PaperRepository)
        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.paper_repo = mock_repo

        wf._bulk_write_success(
            paper_ids=["pid1", "pid2"],
            run_id="run1",
        )

        # bulk_patch_blocks should have been called for success patches
        assert mock_repo.bulk_patch_blocks.called
        # bulk_write should have been called for $unset operations
        assert mock_repo.bulk_write.called

    # ------------------------------------------------------------------
    # 4i. _bulk_write_transient writes failure without completion
    # ------------------------------------------------------------------

    def test_bulk_write_transient_no_completion(self) -> None:
        """TRANSIENT write sets module_failures but not module_completion."""
        mock_repo = MagicMock(spec=PaperRepository)
        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.paper_repo = mock_repo

        wf._bulk_write_transient(
            paper_ids=["pid1"],
            run_id="run1",
            error_code="GDBL_LOAD_TIMEOUT",
            exc=httpx.TimeoutException("timeout"),
            attempt_count=1,
        )

        mock_repo.bulk_patch_blocks.assert_called_once()
        _args, kwargs = mock_repo.bulk_patch_blocks.call_args
        patches = kwargs["patches"]
        blocks = patches[0]["blocks"]
        # Should have module_failures
        assert "governance.module_failures.graphdb_loader" in blocks
        # Should NOT have module_completion set to True
        assert "governance.module_completion.graphdb_loader" not in blocks

    # ------------------------------------------------------------------
    # 4j. _bulk_write_terminal sets completion + failure
    # ------------------------------------------------------------------

    def test_bulk_write_terminal_sets_completion_and_failure(self) -> None:
        """TERMINAL write sets both module_completion and module_failures."""
        mock_repo = MagicMock(spec=PaperRepository)
        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.paper_repo = mock_repo

        wf._bulk_write_terminal(
            paper_ids=["pid1"],
            run_id="run1",
            error_code="GDBL_LOAD_FAILED",
            exc=RuntimeError("fail"),
            attempt_count=2,
        )

        mock_repo.bulk_patch_blocks.assert_called_once()
        _args, kwargs = mock_repo.bulk_patch_blocks.call_args
        patches = kwargs["patches"]
        blocks = patches[0]["blocks"]
        assert "governance.module_completion.graphdb_loader" in blocks
        assert "governance.module_failures.graphdb_loader" in blocks
        assert blocks["governance.module_completion.graphdb_loader"] is True

    # ------------------------------------------------------------------
    # 4k. Return value structure
    # ------------------------------------------------------------------

    def test_disabled_return_has_expected_keys(self) -> None:
        """Disabled return dict has processed_count, failed_count, message."""
        runtime = MockRuntimeConfig()
        runtime.stages.export.graphdb_loader.enabled = False
        mock_repo = MagicMock()
        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.runtime_config = runtime
        wf.paper_repo = mock_repo

        result = wf.execute(job_id="test", run_id="run1", config={})

        assert "processed_count" in result
        assert "failed_count" in result
        assert "message" in result

    # ------------------------------------------------------------------
    # 4l. Empty corpus return values
    # ------------------------------------------------------------------

    def test_empty_corpus_return_values(self) -> None:
        """Empty corpus returns processed=0, failed=0, meaningful message."""
        runtime = MockRuntimeConfig()
        runtime.stages.export.graphdb_loader.enabled = True
        mock_repo = MagicMock(spec=PaperRepository)
        mock_repo.count_documents.return_value = 0

        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.runtime_config = runtime
        wf.paper_repo = mock_repo

        result = wf.execute(job_id="test", run_id="run1", config={})

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert isinstance(result["message"], str)

    # ------------------------------------------------------------------
    # 4m. Shutdown guard before worker call
    # ------------------------------------------------------------------

    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphdbLoaderWorker")
    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphDbClient")
    def test_shutdown_before_worker(
        self,
        mock_client_cls: MagicMock,
        mock_worker_cls: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Shutdown requested before GraphDB call → aborts gracefully.

        The GraphDbClient IS instantiated in D1 (before the shutdown check),
        but the worker.load() is NOT called.
        """
        runtime = MockRuntimeConfig()
        runtime.stages.export.graphdb_loader.output.base_dir = str(tmp_path)
        runtime.stages.export.graphdb_loader.enabled = True

        mock_repo = MagicMock(spec=PaperRepository)
        mock_repo.count_documents.return_value = 10

        files = _setup_file_discovery_patches(tmp_path)
        files["manifest_path"].write_text(
            __import__("json").dumps(files["manifest_data"]),
        )

        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.runtime_config = runtime
        wf.paper_repo = mock_repo

        # Request shutdown
        shutdown_mock = MagicMock()
        shutdown_mock.is_shutdown_requested.return_value = True
        shutdown_mock.reason = "SIGTERM"
        wf._shutdown = shutdown_mock

        result = wf.execute(job_id="test_job", run_id="run1", config={})

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "shutdown" in result["message"].lower()
        # GraphDbClient IS instantiated (D1 runs before D2 shutdown check)
        # but worker.load() MUST NOT be called
        mock_worker_cls.assert_not_called()

    # ------------------------------------------------------------------
    # 4n. repository_id_template resolution (§7.4)
    # ------------------------------------------------------------------

    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphdbLoaderWorker")
    @patch("skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow.GraphDbClient")
    def test_repository_id_template_resolves_correctly(
        self,
        mock_client_cls: MagicMock,
        mock_worker_cls: MagicMock,
        tmp_path: Path,
    ) -> None:
        """repository_id_template resolves with custom venue and template.

        The ``{venue}`` placeholder in ``repository_id_template`` is
        replaced at runtime using the ``venue`` field from config.
        """
        runtime = MockRuntimeConfig()
        runtime.stages.export.graphdb_loader.output.base_dir = str(tmp_path)
        runtime.stages.export.graphdb_loader.enabled = True

        mock_repo = MagicMock(spec=PaperRepository)
        mock_repo.count_documents.return_value = 10
        mock_repo.find_projections.return_value = [
            {"paper_id": f"pid{i:032x}"} for i in range(10)
        ]

        files = _setup_file_discovery_patches(tmp_path)
        files["manifest_path"].write_text(
            __import__("json").dumps(files["manifest_data"]),
        )

        mock_worker = mock_worker_cls.return_value
        mock_worker.load.return_value = make_load_result()

        wf = GraphdbLoaderWorkflow.__new__(GraphdbLoaderWorkflow)
        wf.runtime_config = runtime
        wf.paper_repo = mock_repo

        wf.execute(
            job_id="test_job",
            run_id="run1",
            config={
                "venue": "icml",
                "graphdb": {
                    "repository_id_template": "custom-{venue}",
                },
                "ontology": {
                    "extension_ttl_by_venue": {
                        "icml": str(tmp_path / "skg-icml-extension.ttl"),
                    },
                    "seed": {
                        "seed_ttl_by_venue": {
                            "icml": str(tmp_path / "skg-icml-seed.ttl"),
                        },
                    },
                },
            },
        )

        mock_worker.load.assert_called_once()
        call_kwargs = mock_worker.load.call_args[1]
        assert call_kwargs["repository_id"] == "custom-icml"
