"""Unit tests for GraphdbLoaderWorker.

Tests the full load sequence orchestration:

    1. Repository existence checks (create vs. skip).
    2. TBox/seed/ABox file loading (file discovery, rdflib counting).
    3. Shutdown polling between files (graceful abort).
    4. Configuration-driven behavior (auto_create_repo, seed.enabled).
    5. LoadResult triple counting and metadata.

See ``docs/designs/pipelines/06-graph-export/modules/graphdb-loader.md`` §11.1
for the test specification matrix (rows 10-15: Worker tests).
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from skg_pipeline.config.models import (
    GraphdbLoaderModuleConfig,
    OntologyLoadingConfig,
    SeedLoadingConfig,
)
from skg_pipeline.infrastructure.graphdb.port import GraphDbPort
from skg_pipeline.modules.stage6_graph_export.graphdb_loader import (
    GraphdbLoaderError,
    GraphdbLoaderWorker,
    LoadResult,
)

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def mock_client() -> MagicMock:
    """Mock GraphDbPort with all methods returning successful defaults.

    * ``repository_exists`` → ``False`` (repo absent; worker will create it).
    * ``create_repository`` → ``None`` (success).
    * ``load_file`` → ``200`` (HTTP OK).
    * ``get_repository_size`` → ``500`` (predictable triple count).
    """
    client = MagicMock(spec=GraphDbPort)
    client.repository_exists.return_value = False
    client.create_repository.return_value = None
    client.load_file.return_value = 200
    client.get_repository_size.return_value = 500
    return client


@pytest.fixture
def mock_shutdown() -> MagicMock:
    """ShutdownCoordinator that never signals shutdown by default."""
    shutdown = MagicMock()
    shutdown.is_shutdown_requested.return_value = False
    shutdown.reason = "SIGINT"  # used when shutdown IS requested
    return shutdown


@pytest.fixture
def mock_logger() -> MagicMock:
    """Logger mock that accepts any ``logging.Logger`` method call."""
    return MagicMock(spec=logging.Logger)


@pytest.fixture
def temp_tbox_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create minimal valid TTL files that rdflib can parse.

    Returns:
        Tuple of ``(core_ttl, extension_ttl, seed_ttl)`` paths.
    """
    core = tmp_path / "skg-core.ttl"
    core.write_text(
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n\n"
        "<http://example.org/ClassA> a rdfs:Class ."
    )

    ext = tmp_path / "skg-neurips-ext.ttl"
    ext.write_text(
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n\n"
        "<http://example.org/ClassB> a rdfs:Class ."
    )

    seed = tmp_path / "skg-neurips-seed.ttl"
    seed.write_text(
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n\n"
        "<http://example.org/IndividualA> a rdfs:Resource ."
    )

    return core, ext, seed


@pytest.fixture
def config(temp_tbox_files: tuple[Path, Path, Path]) -> GraphdbLoaderModuleConfig:
    """Module config wired to the temp TBox/seed files.

    * ``auto_create_repo=True``.
    * ``seed.enabled=True`` — seed file will be loaded in addition to TBox.
    * All three TTL paths point to files created by ``temp_tbox_files``.
    """
    core, ext, seed = temp_tbox_files
    return GraphdbLoaderModuleConfig(
        auto_create_repo=True,
        ontology=OntologyLoadingConfig(
            core_ttl=str(core),
            extension_ttl_by_venue={"neurips": str(ext)},
            seed=SeedLoadingConfig(
                enabled=True, seed_ttl_by_venue={"neurips": str(seed)}
            ),
        ),
    )


@pytest.fixture
def worker(
    mock_client: MagicMock,
    config: GraphdbLoaderModuleConfig,
    mock_logger: MagicMock,
    mock_shutdown: MagicMock,
) -> GraphdbLoaderWorker:
    """Fully-wired worker with mocked client, shutdown, and logger."""
    return GraphdbLoaderWorker(
        mock_client, config, mock_logger, shutdown=mock_shutdown
    )


# ============================================================================
# Tests
# ============================================================================


class TestLoadSequence:
    """Tests for the ``GraphdbLoaderWorker.load()`` public method."""

    # ------------------------------------------------------------------
    # Test 1: Full happy path
    # ------------------------------------------------------------------

    def test_full_load_sequence(
        self,
        worker: GraphdbLoaderWorker,
        mock_client: MagicMock,
        temp_tbox_files: tuple[Path, Path, Path],
    ) -> None:
        """Full happy path: repo absent → auto-create → TBox → seed → ABox → verify.

        Validates:
        - Repository creation called when repo absent.
        - All 4 files loaded (2 TBox + 1 seed + 1 ABox).
        - Post-load verification queried.
        - ``LoadResult`` fields correctly populated.
        """
        # Arrange: create a temporary ABox file that exists on disk
        _, _, seed_dir = temp_tbox_files
        abox = seed_dir.parent / "abox.ttls"
        abox.write_text("@prefix : <http://example.org/> .\n\n:Subj :pred :Obj .")

        # Act
        result = worker.load(repository_id="test-repo", abox_path=abox)

        # Assert
        assert isinstance(result, LoadResult)
        mock_client.repository_exists.assert_called_once_with("test-repo")
        mock_client.create_repository.assert_called_once()
        assert mock_client.load_file.call_count == 4  # 2 TBox + 1 seed + 1 ABox
        mock_client.get_repository_size.assert_called_once_with("test-repo")

        # Triple counts from rdflib parsing
        assert result.tbox_triples == 2  # 1 triple per TBox file
        assert result.seed_triples == 1  # 1 triple in seed
        assert result.total_triples_after == 500  # mock return value
        assert result.files_loaded == 3  # 2 TBox + 1 seed
        assert result.abox_triples == 0  # set by caller workflow, not worker

    # ------------------------------------------------------------------
    # Test 2: Repository already exists
    # ------------------------------------------------------------------

    def test_repo_already_exists(
        self,
        worker: GraphdbLoaderWorker,
        mock_client: MagicMock,
    ) -> None:
        """Repository already exists → ``create_repository()`` NOT called.

        Verifies that the worker skips creation and proceeds directly to
        file loading when the repository is already present.
        """
        # Arrange
        mock_client.repository_exists.return_value = True

        # Act
        result = worker.load(repository_id="test-repo", abox_path=None)

        # Assert
        mock_client.repository_exists.assert_called_once_with("test-repo")
        mock_client.create_repository.assert_not_called()
        # TBox (2) + seed (1) — 3 files still loaded
        assert mock_client.load_file.call_count == 3
        assert result.tbox_triples == 2
        assert result.seed_triples == 1

    # ------------------------------------------------------------------
    # Test 3: Seed loading disabled
    # ------------------------------------------------------------------

    def test_seed_disabled(
        self,
        mock_client: MagicMock,
        config: GraphdbLoaderModuleConfig,
        mock_logger: MagicMock,
        mock_shutdown: MagicMock,
    ) -> None:
        """Seed ``enabled=False`` → seed ``load_file()`` NOT called.

        Verifies that the seed loading step is skipped when the config
        flag is disabled.
        """
        # Arrange
        config.ontology.seed.enabled = False
        worker = GraphdbLoaderWorker(
            mock_client, config, mock_logger, shutdown=mock_shutdown
        )

        # Act
        result = worker.load(repository_id="test-repo", abox_path=None)

        # Assert
        assert mock_client.load_file.call_count == 2  # 2 TBox only
        assert result.seed_triples == 0
        assert result.files_loaded == 2  # 2 TBox only

    # ------------------------------------------------------------------
    # Test 4: ABox path is None
    # ------------------------------------------------------------------

    def test_abox_none(
        self,
        worker: GraphdbLoaderWorker,
        mock_client: MagicMock,
    ) -> None:
        """``abox_path=None`` → ABox NOT loaded.

        Verifies that the ABox loading step is skipped and that none
        of the ``load_file`` calls used the Turtle-Star content type.
        """
        # Act
        _ = worker.load(repository_id="test-repo", abox_path=None)

        # Assert
        assert mock_client.load_file.call_count == 3  # 2 TBox + 1 seed
        # Verify none of the file loads used ABox content type
        for call_args in mock_client.load_file.call_args_list:
            if len(call_args) >= 2:  # has kwargs
                content_type = call_args[1].get("content_type", "")
                assert content_type != "application/x-turtlestar", (
                    f"ABox content type used unexpectedly in {call_args}"
                )

    # ------------------------------------------------------------------
    # Test 5: Repo missing and auto_create_repo disabled
    # ------------------------------------------------------------------

    def test_repo_missing_no_auto_create(
        self,
        mock_client: MagicMock,
        config: GraphdbLoaderModuleConfig,
        mock_logger: MagicMock,
        mock_shutdown: MagicMock,
    ) -> None:
        """``auto_create_repo=False`` + repo absent → raises ``GraphdbLoaderError``.

        Verifies the defensive guard that prevents the load sequence
        when no repository exists and auto-creation is disabled.
        """
        # Arrange
        config.auto_create_repo = False
        worker = GraphdbLoaderWorker(
            mock_client, config, mock_logger, shutdown=mock_shutdown
        )

        # Act / Assert
        with pytest.raises(GraphdbLoaderError, match="auto_create_repo is disabled"):
            worker.load(repository_id="test-repo", abox_path=None)

        mock_client.repository_exists.assert_called_once_with("test-repo")
        mock_client.create_repository.assert_not_called()
        mock_client.load_file.assert_not_called()

    # ------------------------------------------------------------------
    # Test 6: Shutdown between files
    # ------------------------------------------------------------------

    def test_shutdown_between_files(
        self,
        worker: GraphdbLoaderWorker,
        mock_client: MagicMock,
        mock_shutdown: MagicMock,
    ) -> None:
        """Shutdown after first TBox → remaining loads skipped + exception raised.

        The first ``_check_shutdown()`` returns ``False`` (before core TBox),
        the second returns ``True`` (before extension TBox). Only the core
        TBox file should have been loaded.
        """
        # Arrange: shutdown after the first file load
        mock_shutdown.is_shutdown_requested.side_effect = [False, True]

        # Act / Assert
        with pytest.raises(GraphdbLoaderError):
            worker.load(
                repository_id="test-repo",
                abox_path=Path("/tmp/fake/abox.ttls"),  # never reached
            )

        # Only the core TBox file was loaded (1 call)
        assert mock_client.load_file.call_count == 1

    # ------------------------------------------------------------------
    # Test 7: LoadResult count verification
    # ------------------------------------------------------------------

    def test_load_result_counts(
        self,
        worker: GraphdbLoaderWorker,
        mock_client: MagicMock,
        temp_tbox_files: tuple[Path, Path, Path],
    ) -> None:
        """Verify ``LoadResult`` triple counts are correctly populated.

        Separate test focusing specifically on the numeric fields of
        ``LoadResult`` after a complete load cycle.
        """
        # Arrange: create a minimal ABox file
        _, _, seed_dir = temp_tbox_files
        abox = seed_dir.parent / "abox.ttls"
        abox.write_text("@prefix : <http://example.org/> .\n\n:Subj :pred :Obj .")

        # Act
        result = worker.load(repository_id="test-repo", abox_path=abox)

        # Assert — strict > 0 checks as required by the spec
        assert result.tbox_triples > 0, "Should have loaded TBox triples"
        assert result.seed_triples > 0, "Should have loaded seed triples"
        assert result.total_triples_after > 0, (
            "Should have post-load repository size"
        )
        # Exact-value assertions for deterministic validation
        assert result.tbox_triples == 2
        assert result.seed_triples == 1
        assert result.total_triples_after == 500
        assert result.files_loaded == 3

    # ------------------------------------------------------------------
    # Edge case: Empty corpus (abox_path=None + files still loaded)
    # ------------------------------------------------------------------

    def test_load_without_abox_tbox_and_seed_still_load(
        self,
        worker: GraphdbLoaderWorker,
        mock_client: MagicMock,
        mock_shutdown: MagicMock,
    ) -> None:
        """Even with ``abox_path=None``, TBox and seed files are still loaded.

        Verifies the invariant that ontology loading is independent of
        ABox availability.
        """
        result = worker.load(repository_id="test-repo", abox_path=None)

        assert result.tbox_triples > 0
        assert result.seed_triples > 0
        assert mock_client.load_file.call_count == 3  # 2 TBox + 1 seed
        assert result.files_loaded == 3
