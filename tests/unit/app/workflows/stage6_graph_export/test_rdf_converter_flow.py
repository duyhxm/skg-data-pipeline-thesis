"""Comprehensive tests for RdfConverterWorkflow.

Covers query filter shapes, execution modes, error classification,
config materialization, and execute() flow with mocked dependencies.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pymongo
import pytest

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.stage6_graph_export.rdf_converter_flow import (
    PROJECTION_FIELDS,
    RdfConverterWorkflow,
)
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType

# ==============================================================================
# Mock config models
# ==============================================================================


class MockRdfConverterConfig:
    """Simulates RdfConverterModuleConfig without Pydantic dependency."""

    enabled: bool = True
    batch_size: int = 200
    store_backend: str = "memory"

    def __init__(self) -> None:
        self.output = _MockOutputConfig()
        self.mappers = _MockMappersConfig()
        self.canonical_identifier_priority = ["doi", "arxiv", "openreview"]
        self.track_mapping = {"neurips:main": "skgr-neurips:trackMain"}
        self.presentation_mapping = {"neurips:Oral": "skgr-neurips:presentationOral"}

    def model_dump(self, exclude_none: bool = True) -> dict:  # noqa: ARG002
        return {
            "enabled": self.enabled,
            "batch_size": self.batch_size,
            "store_backend": self.store_backend,
            "output": {
                "output_dir": self.output.output_dir,
                "base_iri_resource": self.output.base_iri_resource,
                "base_iri_neurips": self.output.base_iri_neurips,
                "base_iri_by_venue": self.output.base_iri_by_venue or {},
            },
            "mappers": {
                "core": {"enabled": self.mappers.core.enabled},
                "source": {"enabled": self.mappers.source.enabled},
                "affiliations": {"enabled": self.mappers.affiliations.enabled},
                "semantics": {"enabled": self.mappers.semantics.enabled},
                "citations": {"enabled": self.mappers.citations.enabled},
            },
            "canonical_identifier_priority": self.canonical_identifier_priority,
            "track_mapping": self.track_mapping,
            "presentation_mapping": self.presentation_mapping,
        }


class _MockOutputConfig:
    output_dir: str = "/tmp/test_rdf_output"
    base_iri_resource: str = "https://example.org/resource/"
    base_iri_neurips: str = "https://example.org/resource/neurips/"
    base_iri_by_venue: dict[str, str] | None = None


class _MockMapperItem:
    enabled: bool = True


class _MockMappersConfig:
    core: _MockMapperItem = _MockMapperItem()
    source: _MockMapperItem = _MockMapperItem()
    affiliations: _MockMapperItem = _MockMapperItem()
    semantics: _MockMapperItem = _MockMapperItem()
    citations: _MockMapperItem = _MockMapperItem()


class MockExportStageConfig:
    rdf_converter: MockRdfConverterConfig = MockRdfConverterConfig()


class MockStageConfigBundle:
    export: MockExportStageConfig = MockExportStageConfig()


class MockRuntimeConfig:
    """Minimal mock for RuntimeConfig used by RdfConverterWorkflow."""

    stages: MockStageConfigBundle = MockStageConfigBundle()


# ==============================================================================
# Helpers
# ==============================================================================


def make_projection(paper_id: str, **overrides: dict) -> dict:
    """Build a realistic paper projection for test purposes.

    Args:
        paper_id: The paper identifier.
        **overrides: Any key-value pair to override in the projection dict.

    Returns:
        A dict shaped like a MongoDB paper projection.
    """
    proj: dict = {
        "paper_id": paper_id,
        "core": {
            "title": f"Paper {paper_id}",
            "abstract": f"Abstract of {paper_id}",
            "publication_year": 2023,
            "venue": {"name": "NeurIPS", "track": "main"},
            "authors": [{"author_id": "a1", "name": "Author One"}],
            "primary_source": "openreview",
            "keywords": ["keyword1"],
        },
        "source": {
            "openreview": {"openreview_id": "abc123"},
            "arxiv": {"arxiv_id": "2301.001"},
        },
        "affiliations": {
            "extracted_affiliations": {},
            "author_affiliation_links": [],
        },
        "semantics": {
            "cso_topics": [],
            "entities": [],
            "relationships": [],
        },
        "citations": {
            "resolved_citations": [],
        },
    }
    proj.update(overrides)
    return proj


def make_runtime_config(tmp_path: Path, enabled: bool = True) -> MockRuntimeConfig:
    """Create a MockRuntimeConfig pointed at a temp directory."""
    runtime = MockRuntimeConfig()
    runtime.stages.export.rdf_converter.enabled = enabled
    runtime.stages.export.rdf_converter.store_backend = "memory"
    runtime.stages.export.rdf_converter.output.output_dir = str(tmp_path)
    return runtime


# ==============================================================================
# 1. Query filter shapes (§7.3 Mode Truth Table)
# ==============================================================================


class TestQueryFilter:
    """Verify mode-aware MongoDB query filter construction per §7.3."""

    def test_run_mode_includes_control_plane_predicates(self) -> None:
        """run mode includes module_completion.$ne:True + module_failures.$ne:TERMINAL."""
        q = RdfConverterWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.RUN,
        )
        assert q["audit.job_id"] == "test_job"
        assert q["governance.module_completion.rdf_converter"] == {"$ne": True}
        assert q["governance.module_failures.rdf_converter.error_type"] == {
            "$ne": "TERMINAL",
        }

    def test_continue_mode_same_as_run(self) -> None:
        """continue has identical eligibility filter to run."""
        q_run = RdfConverterWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.RUN,
        )
        q_cont = RdfConverterWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.CONTINUE,
        )
        assert q_run == q_cont

    def test_reprocess_mode_only_job_id(self) -> None:
        """reprocess filter contains only audit.job_id — no control-plane predicates."""
        q = RdfConverterWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.REPROCESS,
        )
        assert q == {"audit.job_id": "test_job"}

    def test_reprocess_i7_proof(self) -> None:
        """I7: reprocess query does NOT reference module_completion or module_failures."""
        q = RdfConverterWorkflow._build_query_filter(
            job_id="test_job",
            execution_mode=ExecutionMode.REPROCESS,
        )
        fields = set(str(q))
        assert "module_completion" not in fields
        assert "module_failures" not in fields

    def test_no_job_id_returns_tempty_reprocess(self) -> None:
        """When job_id is None and mode is reprocess, filter is empty."""
        q = RdfConverterWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.REPROCESS,
        )
        assert q == {}

    def test_run_without_job_id_omits_audit_field(self) -> None:
        """Without job_id, audit.job_id is NOT added to the filter.

        Per implementation: the base filter only includes audit.job_id when
        job_id is truthy. None/NULL job_id means no job scoping.
        """
        q = RdfConverterWorkflow._build_query_filter(
            job_id=None,
            execution_mode=ExecutionMode.RUN,
        )
        assert "audit.job_id" not in q
        assert q["governance.module_completion.rdf_converter"] == {"$ne": True}

    def test_unknown_mode_raises_value_error(self) -> None:
        """Unrecognized execution mode raises ValueError."""
        with pytest.raises(ValueError, match="Unknown execution mode"):
            RdfConverterWorkflow._build_query_filter(
                job_id="test",
                execution_mode="INVALID",  # type: ignore[arg-type]
            )


# ==============================================================================
# 2. Error classification (§7.6.1 Error Classification by Execution Phase)
# ==============================================================================


class TestClassifyError:
    """Verify _classify_error maps exception types correctly."""

    def test_key_error_maps_to_data_corrupt(self) -> None:
        e_type, e_code, attempt = RdfConverterWorkflow._classify_error(
            KeyError("missing field"),
            paper_id="p1",
        )
        assert e_type == FailureType.TERMINAL
        assert e_code == "RCONV_DATA_CORRUPT"
        assert attempt == 1

    def test_type_error_maps_to_data_corrupt(self) -> None:
        e_type, e_code, attempt = RdfConverterWorkflow._classify_error(
            TypeError("wrong type"),
            paper_id="p1",
        )
        assert e_type == FailureType.TERMINAL
        assert e_code == "RCONV_DATA_CORRUPT"

    def test_attribute_error_maps_to_data_corrupt(self) -> None:
        e_type, e_code, attempt = RdfConverterWorkflow._classify_error(
            AttributeError("no attr"),
            paper_id="p1",
        )
        assert e_type == FailureType.TERMINAL
        assert e_code == "RCONV_DATA_CORRUPT"

    def test_memory_error_maps_to_oom(self) -> None:
        e_type, e_code, attempt = RdfConverterWorkflow._classify_error(
            MemoryError("OOM"),
            paper_id="p1",
        )
        assert e_type == FailureType.TERMINAL
        assert e_code == "RCONV_OOM"

    def test_generic_error_maps_to_internal(self) -> None:
        e_type, e_code, attempt = RdfConverterWorkflow._classify_error(
            RuntimeError("unexpected"),
            paper_id="p1",
        )
        assert e_type == FailureType.TERMINAL
        assert e_code == "RCONV_INTERNAL"

    def test_attempt_count_starts_at_one(self) -> None:
        _, _, attempt = RdfConverterWorkflow._classify_error(
            ValueError("x"),
            paper_id="p1",
        )
        assert attempt == 1

    def test_existing_failure_increments_attempt(self) -> None:
        existing = {"attempt_count": 3}
        _, _, attempt = RdfConverterWorkflow._classify_error(
            ValueError("x"),
            paper_id="p1",
            existing_failure=existing,
        )
        assert attempt == 4

    def test_existing_failure_missing_attempt_defaults_to_zero(self) -> None:
        existing: dict = {}
        _, _, attempt = RdfConverterWorkflow._classify_error(
            ValueError("x"),
            paper_id="p1",
            existing_failure=existing,
        )
        assert attempt == 1  # 0 + 1 = 1


# ==============================================================================
# 3. Config helpers
# ==============================================================================


class TestConfigHelpers:
    """Verify _merge_config_defaults and _materialize_stage_defaults."""

    def test_merge_simple_overrides(self) -> None:
        defaults = {"a": 1, "b": 2}
        overrides = {"b": 3, "c": 4}
        merged = RdfConverterWorkflow._merge_config_defaults(defaults, overrides)
        assert merged == {"a": 1, "b": 3, "c": 4}

    def test_merge_nested_dicts(self) -> None:
        defaults = {"output": {"dir": "/tmp", "format": "ttl"}}
        overrides = {"output": {"dir": "/new"}}
        merged = RdfConverterWorkflow._merge_config_defaults(defaults, overrides)
        assert merged["output"]["dir"] == "/new"
        assert merged["output"]["format"] == "ttl"

    def test_merge_empty_overrides(self) -> None:
        merged = RdfConverterWorkflow._merge_config_defaults({"a": 1}, {})
        assert merged == {"a": 1}

    def test_merge_empty_defaults(self) -> None:
        merged = RdfConverterWorkflow._merge_config_defaults({}, {"a": 1})
        assert merged == {"a": 1}

    def test_materialize_plain_dict(self) -> None:
        result = RdfConverterWorkflow._materialize_stage_defaults({"a": 1, "b": None})
        assert result == {"a": 1, "b": None}

    def test_materialize_mock_model(self) -> None:
        """Plain class with model_dump() method behaves like a config model."""
        obj = MockRdfConverterConfig()
        result = RdfConverterWorkflow._materialize_stage_defaults(obj)
        assert result["enabled"] is True
        assert result["batch_size"] == 200
        assert "mappers" in result
        assert "output" in result

    def test_materialize_none_returns_empty(self) -> None:
        result = RdfConverterWorkflow._materialize_stage_defaults(None)
        assert result == {}

    def test_materialize_empty_mapping(self) -> None:
        result = RdfConverterWorkflow._materialize_stage_defaults({})
        assert result == {}


# ==============================================================================
# 4. Projection fields contract (§0.4)
# ==============================================================================


class TestProjectionFields:
    """PROJECTION_FIELDS must contain all fields specified in §0.4."""

    REQUIRED_FIELDS = [
        "paper_id",
        "governance.module_completion",
        "governance.module_failures",
        "core.title",
        "core.abstract",
        "core.publication_year",
        "core.venue",
        "core.authors",
        "core.primary_source",
        "core.keywords",
        "source.openreview",
        "source.arxiv",
        "affiliations.extracted_affiliations",
        "affiliations.author_affiliation_links",
        "semantics.cso_topics",
        "semantics.entities",
        "semantics.relationships",
        "citations.resolved_citations",
    ]

    def test_all_required_fields_present(self) -> None:
        for field in self.REQUIRED_FIELDS:
            assert field in PROJECTION_FIELDS, f"Missing required projection field: {field}"

    def test_no_extra_fields(self) -> None:
        assert len(PROJECTION_FIELDS) == len(self.REQUIRED_FIELDS), (
            f"Expected {len(self.REQUIRED_FIELDS)} fields, got {len(PROJECTION_FIELDS)}"
        )


# ==============================================================================
# 5. Execute flow — integration tests with patched lazy imports
# ==============================================================================


def _make_worker_success(paper_id: str = "paper1", **kwargs) -> MagicMock:
    """Create a mock WorkerPaperResult-like object for a successful paper."""
    result = MagicMock()
    result.success = True
    result.paper_id = paper_id
    result.total_quads = kwargs.get("total_quads", 10)
    result.total_quoted = kwargs.get("total_quoted", 2)
    result.predicate_invalid_count = kwargs.get("predicate_invalid_count", 0)
    result.failed_mappers = kwargs.get("failed_mappers", [])
    return result


class TestExecuteFlow:
    """Execute() flow tests with all lazy imports patched."""

    # Lazy import patches needed by execute()
    # These import from skg_pipeline.modules.* (source modules), not from
    # rdf_converter_flow itself. The patch targets below are the source-level
    # locations.
    _STORE_BUILDER = "skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder"
    _WORKER = "skg_pipeline.modules.stage6_graph_export.rdf_converter.worker"
    _SERIALIZER = "skg_pipeline.modules.stage6_graph_export.rdf_converter.serializer"
    _NAMESPACES = "skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces"
    _IRI_FACTORY = "skg_pipeline.modules.stage6_graph_export.rdf_converter.iri_factory"
    _MAPPERS_BASE = "skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base"

    @pytest.fixture(autouse=True)
    def _setup_patches(self) -> None:
        """Set up default mock returns for all lazy imports."""
        self._patches = {}

    def _setup_serializer_mock(self, mock_serializer_cls: MagicMock, tmp_path: Path) -> MagicMock:
        """Configure a Serializer mock with sensible defaults."""
        instance = mock_serializer_cls.return_value
        ttls_path = Path(tmp_path) / "skg-test.ttls"
        instance.write_ttls.return_value = ttls_path
        instance.build_manifest.return_value = {
            "job_id": "test",
            "run_id": "run1",
            "papers_processed": 0,
        }
        instance.compute_store_stats.return_value = {
            "named_nodes": 0,
            "quads": 0,
            "quoted_triples": 0,
        }
        instance.write_manifest.return_value = Path(tmp_path) / "manifest.json"
        instance.maybe_link_latest.return_value = None
        return instance

    # ------------------------------------------------------------------
    # 5a. Enabled short-circuit
    # ------------------------------------------------------------------

    def test_enabled_false_short_circuits(self, tmp_path: Path) -> None:
        """enabled=False returns immediately, no DB or worker calls."""
        runtime = make_runtime_config(tmp_path, enabled=False)
        mock_repo = MagicMock()
        wf = RdfConverterWorkflow(runtime_config=runtime, paper_repo=mock_repo)

        result = wf.execute(job_id="test", run_id="run1", config={})

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "disabled by config" in result["message"]
        mock_repo.find_projections.assert_not_called()
        mock_repo.bulk_patch_blocks.assert_not_called()

    # ------------------------------------------------------------------
    # 5b. Empty corpus
    # ------------------------------------------------------------------

    def test_empty_corpus_returns_zero(self, tmp_path: Path) -> None:
        """0 papers matched returns processed_count=0 with an output_path."""
        runtime = make_runtime_config(tmp_path, enabled=True)
        mock_repo = MagicMock()
        mock_repo.find_projections.return_value = []
        wf = RdfConverterWorkflow(runtime_config=runtime, paper_repo=mock_repo)

        result = wf.execute(job_id="test", run_id="run1", config={})

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "output_path" in result
        mock_repo.bulk_patch_blocks.assert_not_called()

    # ------------------------------------------------------------------
    # 5c. Successful execution with bulk write
    # ------------------------------------------------------------------

    def test_successful_papers_get_module_completion(self, tmp_path: Path) -> None:
        """Success papers have module_completion.rdf_converter=True written."""
        with (
            patch(f"{self._STORE_BUILDER}.open_store") as mock_open_store,
            patch(f"{self._WORKER}.RdfConverterWorker") as mock_worker_cls,
            patch(f"{self._SERIALIZER}.Serializer") as mock_serializer_cls,
        ):
            mock_store = MagicMock()
            mock_open_store.return_value.__enter__.return_value = mock_store

            mock_worker = mock_worker_cls.return_value
            mock_worker.process_paper.return_value = _make_worker_success("paper1")

            self._setup_serializer_mock(mock_serializer_cls, tmp_path)
            mock_serializer_cls.return_value.build_manifest.return_value = {
                "job_id": "test",
                "run_id": "run1",
                "papers_processed": 1,
            }

            runtime = make_runtime_config(tmp_path, enabled=True)
            mock_repo = MagicMock()
            mock_repo.find_projections.return_value = [make_projection("paper1")]

            wf = RdfConverterWorkflow(runtime_config=runtime, paper_repo=mock_repo)
            result = wf.execute(job_id="test", run_id="run1", config={})

        assert result["processed_count"] == 1
        assert result["failed_count"] == 0
        assert mock_repo.bulk_patch_blocks.called

        # Verify module_completion.rdf_converter = True is in patches list
        found_completion = False
        for call_args in mock_repo.bulk_patch_blocks.call_args_list:
            _args, kwargs = call_args
            patches_list = kwargs.get("patches", [])
            for entry in patches_list:
                blocks = entry.get("blocks", {})
                if blocks.get("governance.module_completion.rdf_converter") is True:
                    found_completion = True
        assert found_completion, (
            "bulk_patch_blocks should include module_completion.rdf_converter = True"
        )

    # ------------------------------------------------------------------
    # 5d. TERMINAL paper handling
    # ------------------------------------------------------------------

    def test_terminal_paper_writes_failure_and_continues(self, tmp_path: Path) -> None:
        """TERMINAL paper gets module_completion=True + module_failures; others continue."""
        with (
            patch(f"{self._STORE_BUILDER}.open_store") as mock_open_store,
            patch(f"{self._WORKER}.RdfConverterWorker") as mock_worker_cls,
            patch(f"{self._SERIALIZER}.Serializer") as mock_serializer_cls,
        ):
            mock_store = MagicMock()
            mock_open_store.return_value.__enter__.return_value = mock_store

            mock_worker = mock_worker_cls.return_value
            # paper1 succeeds, paper2 crashes
            mock_worker.process_paper.side_effect = [
                _make_worker_success("paper1"),
                KeyError("missing core field"),
            ]

            self._setup_serializer_mock(mock_serializer_cls, tmp_path)

            runtime = make_runtime_config(tmp_path, enabled=True)
            mock_repo = MagicMock()
            mock_repo.find_projections.return_value = [
                make_projection("paper1"),
                make_projection("paper2"),
            ]

            wf = RdfConverterWorkflow(runtime_config=runtime, paper_repo=mock_repo)
            result = wf.execute(job_id="test", run_id="run1", config={})

        assert result["processed_count"] == 1
        assert result["failed_count"] == 1

        # Verify two separate bulk_patch_blocks calls
        assert mock_repo.bulk_patch_blocks.call_count == 2

        # First call (success papers): module_completion + auto-injected audit
        first_call_kwargs = mock_repo.bulk_patch_blocks.call_args_list[0].kwargs
        first_patches_list = first_call_kwargs["patches"]
        assert isinstance(first_patches_list, list)
        assert len(first_patches_list) == 1
        first_blocks = first_patches_list[0]["blocks"]
        assert first_blocks["governance.module_completion.rdf_converter"] is True
        assert "audit.last_updated_at" in first_blocks
        assert first_blocks["audit.last_updated_by_run_id"] == "run1"

        # Second call (failed papers): module_completion + module_failures + audit
        second_call_kwargs = mock_repo.bulk_patch_blocks.call_args_list[1].kwargs
        second_patches_list = second_call_kwargs["patches"]
        assert isinstance(second_patches_list, list)
        assert len(second_patches_list) == 1
        second_blocks = second_patches_list[0]["blocks"]
        assert second_blocks["governance.module_completion.rdf_converter"] is True
        assert second_blocks["governance.module_failures.rdf_converter"]["error_type"] == "TERMINAL"
        assert (
            second_blocks["governance.module_failures.rdf_converter"]["error_code"]
            == "RCONV_DATA_CORRUPT"
        )

    # ------------------------------------------------------------------
    # 5e. Shutdown abort (before serialization)
    # ------------------------------------------------------------------

    def test_shutdown_abort_before_serialization(self, tmp_path: Path) -> None:
        """Shutdown before serialization → partial counts, no serialize, no writes."""
        with (
            patch(f"{self._STORE_BUILDER}.open_store") as mock_open_store,
            patch(f"{self._WORKER}.RdfConverterWorker") as mock_worker_cls,
            patch(f"{self._SERIALIZER}.Serializer") as mock_serializer_cls,
        ):
            mock_store = MagicMock()
            mock_open_store.return_value.__enter__.return_value = mock_store

            mock_worker = mock_worker_cls.return_value
            mock_worker.process_paper.return_value = _make_worker_success("paper1")

            self._setup_serializer_mock(mock_serializer_cls, tmp_path)

            runtime = make_runtime_config(tmp_path, enabled=True)
            mock_repo = MagicMock()
            mock_repo.find_projections.return_value = [
                make_projection("paper1"),
                make_projection("paper2"),
            ]

            wf = RdfConverterWorkflow(runtime_config=runtime, paper_repo=mock_repo)
            # Shutdown fires AFTER per-paper loop completes (not per-paper).
            # Side-effect order: paper1-check(False) → paper2-check(False) → post-loop-check(True)
            shutdown_mock = MagicMock()
            shutdown_mock.is_shutdown_requested.side_effect = [False, False, True]
            wf._shutdown = shutdown_mock

            result = wf.execute(job_id="test", run_id="run1", config={})

        # Both papers were processed, but shutdown before serialize
        assert result["processed_count"] == 2
        assert result["failed_count"] == 0
        assert "shutdown" in result["message"]
        # No control-plane writes
        mock_repo.bulk_patch_blocks.assert_not_called()

    # ------------------------------------------------------------------
    # 5f. Shutdown abort (per-paper loop)
    # ------------------------------------------------------------------

    def test_shutdown_abort_during_loop(self, tmp_path: Path) -> None:
        """Shutdown during per-paper loop → partial counts, no further processing."""
        with (
            patch(f"{self._STORE_BUILDER}.open_store") as mock_open_store,
            patch(f"{self._WORKER}.RdfConverterWorker") as mock_worker_cls,
            patch(f"{self._SERIALIZER}.Serializer") as mock_serializer_cls,
        ):
            mock_store = MagicMock()
            mock_open_store.return_value.__enter__.return_value = mock_store

            mock_worker = mock_worker_cls.return_value
            mock_worker.process_paper.return_value = _make_worker_success()

            self._setup_serializer_mock(mock_serializer_cls, tmp_path)

            runtime = make_runtime_config(tmp_path, enabled=True)
            mock_repo = MagicMock()
            mock_repo.find_projections.return_value = [
                make_projection("p1"),
                make_projection("p2"),
                make_projection("p3"),
            ]

            wf = RdfConverterWorkflow(runtime_config=runtime, paper_repo=mock_repo)
            # Shutdown after first paper
            shutdown_mock = MagicMock()
            shutdown_mock.is_shutdown_requested.side_effect = [False, True]
            wf._shutdown = shutdown_mock

            result = wf.execute(job_id="test", run_id="run1", config={})

        # Only first paper was processed
        assert result["processed_count"] == 1
        assert result["failed_count"] == 0
        assert "shutdown" in result["message"]
        mock_repo.bulk_patch_blocks.assert_not_called()

    # ------------------------------------------------------------------
    # 5g. Orphaned .ttls — control-plane write failure
    # ------------------------------------------------------------------

    def test_orphaned_ttls_on_control_plane_failure(self, tmp_path: Path) -> None:
        """bulk_patch_blocks failure returns orphaned .ttls with zero counters."""
        with (
            patch(f"{self._STORE_BUILDER}.open_store") as mock_open_store,
            patch(f"{self._WORKER}.RdfConverterWorker") as mock_worker_cls,
            patch(f"{self._SERIALIZER}.Serializer") as mock_serializer_cls,
        ):
            mock_store = MagicMock()
            mock_open_store.return_value.__enter__.return_value = mock_store

            mock_worker = mock_worker_cls.return_value
            mock_worker.process_paper.return_value = _make_worker_success("paper1")

            self._setup_serializer_mock(mock_serializer_cls, tmp_path)

            runtime = make_runtime_config(tmp_path, enabled=True)
            mock_repo = MagicMock()
            mock_repo.find_projections.return_value = [make_projection("paper1")]
            # Simulate PyMongoError on bulk_patch_blocks
            mock_repo.bulk_patch_blocks.side_effect = pymongo.errors.PyMongoError(
                "connection lost"
            )

            wf = RdfConverterWorkflow(runtime_config=runtime, paper_repo=mock_repo)
            result = wf.execute(job_id="test", run_id="run1", config={})

        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "orphaned" in result["message"] or "control-plane" in result["message"]
        assert "output_path" in result

    # ------------------------------------------------------------------
    # 5h. Reprocess mode execution
    # ------------------------------------------------------------------

    def test_reprocess_mode_executes(self, tmp_path: Path) -> None:
        """Reprocess mode processes all papers without control-plane predicates."""
        with (
            patch(f"{self._STORE_BUILDER}.open_store") as mock_open_store,
            patch(f"{self._WORKER}.RdfConverterWorker") as mock_worker_cls,
            patch(f"{self._SERIALIZER}.Serializer") as mock_serializer_cls,
        ):
            mock_store = MagicMock()
            mock_open_store.return_value.__enter__.return_value = mock_store

            mock_worker = mock_worker_cls.return_value
            mock_worker.process_paper.return_value = _make_worker_success("paper1")

            self._setup_serializer_mock(mock_serializer_cls, tmp_path)

            runtime = make_runtime_config(tmp_path, enabled=True)
            mock_repo = MagicMock()
            mock_repo.find_projections.return_value = [make_projection("paper1")]

            wf = RdfConverterWorkflow(runtime_config=runtime, paper_repo=mock_repo)
            result = wf.execute(
                job_id="test",
                run_id="run1",
                config={"execution_mode": "reprocess"},
            )

        assert result["processed_count"] == 1
        assert result["failed_count"] == 0
        assert mock_repo.bulk_patch_blocks.called

    # ------------------------------------------------------------------
    # 5i. Return value structure
    # ------------------------------------------------------------------

    def test_return_dict_has_expected_keys(self, tmp_path: Path) -> None:
        """Execute returns all expected keys in result dict."""
        runtime = make_runtime_config(tmp_path, enabled=False)
        mock_repo = MagicMock()
        wf = RdfConverterWorkflow(runtime_config=runtime, paper_repo=mock_repo)

        result = wf.execute(job_id="test", run_id="run1", config={})

        assert "processed_count" in result
        assert "failed_count" in result
        assert "message" in result

    def test_successful_return_has_all_counters(self, tmp_path: Path) -> None:
        """Successful run includes quads_total, output_path, etc."""
        with (
            patch(f"{self._STORE_BUILDER}.open_store") as mock_open_store,
            patch(f"{self._WORKER}.RdfConverterWorker") as mock_worker_cls,
            patch(f"{self._SERIALIZER}.Serializer") as mock_serializer_cls,
        ):
            mock_store = MagicMock()
            mock_open_store.return_value.__enter__.return_value = mock_store

            mock_worker = mock_worker_cls.return_value
            mock_worker.process_paper.return_value = _make_worker_success(
                "paper1",
                total_quads=15,
                total_quoted=3,
                predicate_invalid_count=1,
            )

            self._setup_serializer_mock(mock_serializer_cls, tmp_path)

            runtime = make_runtime_config(tmp_path, enabled=True)
            mock_repo = MagicMock()
            mock_repo.find_projections.return_value = [make_projection("paper1")]

            wf = RdfConverterWorkflow(runtime_config=runtime, paper_repo=mock_repo)
            result = wf.execute(job_id="test", run_id="run1", config={})

        # Successful return should include all counters
        assert result["quads_total"] == 15
        assert result["quoted_triples_total"] == 3
        assert result["predicate_invalid_count"] == 1
        assert "output_path" in result
        assert "completed" in result["message"]

    # ------------------------------------------------------------------
    # 5j. find_projections called with correct args
    # ------------------------------------------------------------------

    def test_find_projections_called_with_correct_args(self, tmp_path: Path) -> None:
        """find_projections is called with query_filter and PROJECTION_FIELDS."""
        with (
            patch(f"{self._STORE_BUILDER}.open_store") as mock_open_store,
            patch(f"{self._WORKER}.RdfConverterWorker") as mock_worker_cls,
            patch(f"{self._SERIALIZER}.Serializer") as mock_serializer_cls,
        ):
            mock_store = MagicMock()
            mock_open_store.return_value.__enter__.return_value = mock_store

            mock_worker = mock_worker_cls.return_value
            mock_worker.process_paper.return_value = _make_worker_success("paper1")

            self._setup_serializer_mock(mock_serializer_cls, tmp_path)

            runtime = make_runtime_config(tmp_path, enabled=True)
            mock_repo = MagicMock()
            mock_repo.find_projections.return_value = [make_projection("paper1")]

            wf = RdfConverterWorkflow(runtime_config=runtime, paper_repo=mock_repo)
            wf.execute(job_id="test", run_id="run1", config={})

        mock_repo.find_projections.assert_called_once()
        call_kwargs = mock_repo.find_projections.call_args.kwargs
        assert "fields" in call_kwargs
        assert "paper_id" in call_kwargs["fields"]
        assert "query_filter" in call_kwargs


# ==============================================================================
# 6. Control-plane helper
# ==============================================================================


class TestPatchControlPlane:
    """Verify _patch_control_plane behavior."""

    def test_empty_paper_ids_returns_early(self) -> None:
        """No paper_ids → no call to bulk_patch_blocks."""
        mock_repo = MagicMock()
        RdfConverterWorkflow._patch_control_plane(
            paper_repo=mock_repo,
            job_id="test",
            run_id="test_run",
            paper_ids=[],
            patches={"governance.module_completion.rdf_converter": True},
        )
        mock_repo.bulk_patch_blocks.assert_not_called()

    def test_forwards_patches_to_repo(self) -> None:
        """Patches are forwarded to paper_repo.bulk_patch_blocks with auto-injected audit fields."""
        mock_repo = MagicMock()
        patches = {"governance.module_completion.rdf_converter": True}
        RdfConverterWorkflow._patch_control_plane(
            paper_repo=mock_repo,
            job_id="test",
            run_id="test_run",
            paper_ids=["p1", "p2"],
            patches=patches,
        )
        mock_repo.bulk_patch_blocks.assert_called_once()
        call_kwargs = mock_repo.bulk_patch_blocks.call_args.kwargs
        patches_list = call_kwargs["patches"]
        assert isinstance(patches_list, list)
        assert len(patches_list) == 2
        # Verify each paper has its own patches entry
        assert patches_list[0]["paper_id"] == "p1"
        assert patches_list[1]["paper_id"] == "p2"
        # Original patch fields preserved in each entry's blocks
        assert patches_list[0]["blocks"]["governance.module_completion.rdf_converter"] is True
        assert patches_list[1]["blocks"]["governance.module_completion.rdf_converter"] is True
        # Audit fields auto-injected via setdefault
        assert "audit.last_updated_at" in patches_list[0]["blocks"]
        assert patches_list[0]["blocks"]["audit.last_updated_by_run_id"] == "test_run"


# ==============================================================================
# 7. Config materialization with overrides
# ==============================================================================


class TestConfigMaterialization:
    """Verify config overrides merge correctly with defaults."""

    def test_overrides_override_defaults(self) -> None:
        """When config dict provides overrides, they take precedence."""
        runtime = MockRuntimeConfig()
        runtime.stages.export.rdf_converter.enabled = True
        runtime.stages.export.rdf_converter.batch_size = 500

        defaults = RdfConverterWorkflow._materialize_stage_defaults(
            runtime.stages.export.rdf_converter,
        )
        assert defaults["batch_size"] == 500

    def test_run_mode_explicit_in_config(self) -> None:
        """Explicit execution_mode config is respected."""
        runtime = make_runtime_config(Path("/tmp/test"), enabled=True)
        mock_repo = MagicMock()
        wf = RdfConverterWorkflow(runtime_config=runtime, paper_repo=mock_repo)

        result = wf.execute(
            job_id="test",
            run_id="run1",
            config={"execution_mode": "reprocess"},
        )

        assert result is not None
        mock_repo.find_projections.assert_called_once()

    def test_mappers_config_defaults_true(self) -> None:
        """Mapper defaults have all mappers enabled."""
        cfg = MockRdfConverterConfig()
        assert cfg.mappers.core.enabled is True
        assert cfg.mappers.source.enabled is True
        assert cfg.mappers.affiliations.enabled is True
        assert cfg.mappers.semantics.enabled is True
        assert cfg.mappers.citations.enabled is True
