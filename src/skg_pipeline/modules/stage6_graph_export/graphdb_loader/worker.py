"""GraphdbLoaderWorker: orchestrate the GraphDB load sequence.

The worker executes the full load sequence:

    1. Repository existence check (create if ``auto_create_repo`` is enabled).
    2. TBox ontology files (``skg-core.ttl``, ``skg-neurips-extension.ttl``).
    3. Seed individuals (``skg-neurips-seed.ttl``) if enabled.
    4. ABox ``.ttls`` file produced by ``rdf_converter``.
    5. Post-load verification via ``get_repository_size()``.

See ``docs/designs/pipelines/06-graph-export/modules/graphdb-loader.md`` §5.3
for the class contract and §6.1 Phase D for the execution sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from logging import Logger
from pathlib import Path

from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.config.models import GraphdbLoaderModuleConfig
from skg_pipeline.infrastructure.graphdb.client import GraphDbClient
from skg_pipeline.infrastructure.graphdb.errors import (
    GraphDbConnectionError,
    GraphDbError,
    GraphDbLoadError,
    GraphDbRepositoryError,
)
from skg_pipeline.infrastructure.graphdb.port import GraphDbPort
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger, scoped_log_context

from skg_pipeline.modules.stage6_graph_export.graphdb_loader.errors import (
    GraphdbLoaderError,
    RdfOutputNotFoundError,
)

logger = get_logger(__name__)


@dataclass
class LoadResult:
    """Result of a full GraphDB load operation.

    Attributes:
        tbox_triples: Number of triples loaded from TBox ontology files
            (``skg-core.ttl`` + ``skg-neurips-extension.ttl``).  Computed
            via ``rdflib`` parsing (safe because TBox files are small).
        seed_triples: Number of triples loaded from the seed individuals
            file (``skg-neurips-seed.ttl``).  Also computed via ``rdflib``.
        abox_triples: Number of triples loaded from the ABox ``.ttls`` file.
            **Not** computed via ``rdflib`` (ABox can be 500 MB+) — this
            field is set by the caller from ``manifest.json`` stats.
        total_triples_after: Total triple count in the GraphDB repository
            after the load sequence completes, queried via the native
            ``GET /rest/repositories/{id}/size`` endpoint.
        files_loaded: Number of individual files successfully loaded
            (TBox core + extension + seed, not including ABox).
    """

    tbox_triples: int = 0
    seed_triples: int = 0
    abox_triples: int = 0
    total_triples_after: int = 0
    files_loaded: int = 0


class GraphdbLoaderWorker:
    """Orchestrate the GraphDB load sequence: TBox -> seed -> ABox -> verify.

    The worker polls a :class:`ShutdownCoordinator` before each file load
    to support graceful shutdown during long upload sequences.  It does
    **not** handle per-paper errors — the load is an all-or-nothing operation;
    the caller (workflow) classifies the outcome for the entire scope.

    Args:
        client: A :class:`GraphDbPort` adapter for GraphDB REST API calls.
        config: Module configuration with ontology paths, connection settings,
            and auto-creation policy.
        logger: A :class:`logging.Logger` instance for structured logging.
        shutdown: Optional :class:`ShutdownCoordinator` for cooperative
            shutdown support.  When ``None``, shutdown checks are skipped.
    """

    def __init__(
        self,
        client: GraphDbPort,
        config: GraphdbLoaderModuleConfig,
        logger: Logger,
        *,
        shutdown: ShutdownCoordinator | None = None,
    ) -> None:
        self._client = client
        self._config = config
        self._logger = logger
        self._shutdown = shutdown

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(
        self,
        *,
        repository_id: str,
        abox_path: Path | None,
        venue: str = "neurips",
    ) -> LoadResult:
        """Execute the full GraphDB load sequence.

        Steps:
            1. Ensure the target repository exists (create if
               ``auto_create_repo`` is enabled, raise if disabled).
            2. Load TBox: ``skg-core.ttl``.
            3. Load TBox: ``skg-neurips-extension.ttl`` (or per-venue
               extension loaded from ``extension_ttl_by_venue``).
            4. Load seed: ``skg-neurips-seed.ttl`` (or per-venue seed
               loaded from ``seed_ttl_by_venue``), if ``seed.enabled``.
            5. Load ABox: ``{abox_path}`` (if provided).
            6. Verify by querying ``get_repository_size()``.

        Each file load is preceded by a shutdown check.  If shutdown is
        requested, a :class:`GraphdbLoaderError` is raised immediately
        without contacting GraphDB.

        Args:
            repository_id: GraphDB repository identifier (e.g.
                ``"skg-neurips"``).
            abox_path: Path to the ABox ``.ttls`` file produced by
                ``rdf_converter``.  May be ``None`` in dry-run or
                empty-corpus scenarios.
            venue: Venue key for per-venue config lookup (e.g.
                ``"neurips"``, ``"icml"``).  Defaults to ``"neurips"``.

        Returns:
            :class:`LoadResult` with triple counts for each phase and
            the post-load repository size.

        Raises:
            GraphdbLoaderError: If any phase fails — repo creation,
                file load, repository size query.  Wraps underlying
                :class:`GraphDbError` exceptions with context.
        """
        with scoped_log_context(repository_id=repository_id):
            self._logger.info(
                "GraphDB load starting",
                extra=build_event_extra(
                    event="stage6_graphdb_loader_started",
                    status="started",
                    payload={"repository_id": repository_id},
                ),
            )

            # ---- Phase 1: Repository existence ----
            self._ensure_repository(repository_id)

            result = LoadResult()

            # ---- Phase 2: Load TBox core ----
            self._check_shutdown()
            result.tbox_triples += self._load_tbox_file(
                repository_id,
                self._config.ontology.core_ttl,
                "core_ttl",
            )

            # ---- Phase 3: Load TBox venue extension ----
            self._check_shutdown()
            ext_path = self._config.ontology.extension_ttl_by_venue.get(
                venue
            )
            if ext_path is None:
                raise GraphdbLoaderError(
                    f"Venue '{venue}' not found in extension_ttl_by_venue config"
                )
            result.tbox_triples += self._load_tbox_file(
                repository_id,
                ext_path,
                "extension_ttl",
            )

            # ---- Phase 4: Load seed individuals ----
            if self._config.ontology.seed.enabled:
                self._check_shutdown()
                seed_path = self._config.ontology.seed.seed_ttl_by_venue.get(
                    venue
                )
                if seed_path is None:
                    raise GraphdbLoaderError(
                        f"Venue '{venue}' not found in seed_ttl_by_venue config"
                    )
                result.seed_triples += self._load_seed_file(
                    repository_id,
                    seed_path,
                )

            # ---- Phase 5: Load ABox ----
            if abox_path is not None:
                self._check_shutdown()
                self._load_abox_file(repository_id, abox_path)

            # ---- Phase 6: Verify repository size ----
            self._check_shutdown()
            result.total_triples_after = self._get_size(repository_id)
            result.files_loaded = self._count_loaded_files()

            self._logger.info(
                "GraphDB load completed",
                extra=build_event_extra(
                    event="stage6_graphdb_loader_completed",
                    status="completed",
                    payload={
                        "repository_id": repository_id,
                        "tbox_triples": result.tbox_triples,
                        "seed_triples": result.seed_triples,
                        "total_triples_after": result.total_triples_after,
                        "files_loaded": result.files_loaded,
                    },
                ),
            )

            return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_repository(self, repository_id: str) -> None:
        """Ensure the target repository exists, creating it if needed.

        Behavior depends on ``config.auto_create_repo``:
        - ``True``: create the repository if it does not exist.
        - ``False``: raise :class:`GraphdbLoaderError` if the repository
          does not exist.

        Args:
            repository_id: GraphDB repository identifier to check or create.

        Raises:
            GraphdbLoaderError: If the repository does not exist and
                ``auto_create_repo`` is disabled, or if creation fails.
        """
        try:
            exists = self._client.repository_exists(repository_id)
        except GraphDbConnectionError as exc:
            raise GraphdbLoaderError(
                f"GraphDB unreachable while checking repository "
                f"'{repository_id}' existence: {exc}"
            ) from exc

        if exists:
            self._logger.debug(
                "Repository '%s' already exists, proceeding", repository_id
            )
            return

        if not self._config.auto_create_repo:
            raise GraphdbLoaderError(
                f"Repository '{repository_id}' does not exist on GraphDB "
                f"and auto_create_repo is disabled"
            )

        # Interpolate the default repository configuration template
        config_ttl = GraphDbClient.REPO_CONFIG_TEMPLATE.format(
            repository_id=repository_id,
            repository_label=f"SKG {repository_id}",
        )

        self._logger.info(
            "Creating repository '%s' on %s",
            repository_id,
            self._config.graphdb.endpoint_url,
        )
        try:
            self._client.create_repository(repository_id, config_ttl)
        except GraphDbRepositoryError as exc:
            raise GraphdbLoaderError(
                f"Failed to create repository '{repository_id}': {exc}"
            ) from exc
        except GraphDbConnectionError as exc:
            raise GraphdbLoaderError(
                f"GraphDB unreachable while creating repository "
                f"'{repository_id}': {exc}"
            ) from exc

    def _load_tbox_file(
        self,
        repository_id: str,
        ttl_path_str: str,
        file_label: str,
    ) -> int:
        """Load a single TBox Turtle file into GraphDB and count its triples.

        Args:
            repository_id: Target repository.
            ttl_path_str: Filesystem path to the Turtle file.
            file_label: Descriptive label for logging (e.g. ``"core_ttl"``).

        Returns:
            Number of triples in the loaded file (computed via ``rdflib``).

        Raises:
            GraphdbLoaderError: If the file cannot be found or loaded.
        """
        ttl_path = Path(ttl_path_str)
        if not ttl_path.exists():
            raise GraphdbLoaderError(
                f"TBox file '{file_label}' not found at '{ttl_path}'. "
                f"Ensure the ontology files are present in the project."
            )

        triple_count = self._count_triples_via_rdflib(ttl_path)

        self._logger.info(
            "Loading TBox file '%s' (%d triples) into repository '%s'",
            file_label,
            triple_count,
            repository_id,
        )
        try:
            self._client.load_file(
                repository_id,
                ttl_path,
                content_type="text/turtle",
            )
        except GraphDbLoadError as exc:
            raise GraphdbLoaderError(
                f"Failed to load TBox file '{file_label}' into "
                f"repository '{repository_id}': {exc}",
            ) from exc
        except GraphDbConnectionError as exc:
            raise GraphdbLoaderError(
                f"GraphDB unreachable while loading TBox file "
                f"'{file_label}': {exc}",
            ) from exc

        return triple_count

    def _load_seed_file(
        self,
        repository_id: str,
        seed_path_str: str,
    ) -> int:
        """Load the seed individuals Turtle file into GraphDB.

        Args:
            repository_id: Target repository.
            seed_path_str: Filesystem path to the seed Turtle file.

        Returns:
            Number of triples in the seed file (computed via ``rdflib``).

        Raises:
            GraphdbLoaderError: If the file cannot be found or loaded.
        """
        seed_path = Path(seed_path_str)
        if not seed_path.exists():
            raise GraphdbLoaderError(
                f"Seed file not found at '{seed_path}'. "
                f"Ensure the ontology seed file is present in the project."
            )

        triple_count = self._count_triples_via_rdflib(seed_path)

        self._logger.info(
            "Loading seed file (%d triples) into repository '%s'",
            triple_count,
            repository_id,
        )
        try:
            self._client.load_file(
                repository_id,
                seed_path,
                content_type="text/turtle",
            )
        except GraphDbLoadError as exc:
            raise GraphdbLoaderError(
                f"Failed to load seed file into repository "
                f"'{repository_id}': {exc}",
            ) from exc
        except GraphDbConnectionError as exc:
            raise GraphdbLoaderError(
                f"GraphDB unreachable while loading seed file: {exc}",
            ) from exc

        return triple_count

    def _load_abox_file(
        self,
        repository_id: str,
        abox_path: Path,
    ) -> None:
        """Load the ABox ``.ttls`` Turtle-Star file into GraphDB.

        The ABox file can be very large (500 MB+), so it is streamed and
        **not** parsed with ``rdflib``.  The triple count is determined
        from the ``manifest.json`` (set by the caller workflow).

        Args:
            repository_id: Target repository.
            abox_path: Path to the ABox ``.ttls`` file.

        Raises:
            GraphdbLoaderError: If the file cannot be found or loaded.
        """
        if not abox_path.exists():
            raise RdfOutputNotFoundError(
                f"ABox .ttls file not found at '{abox_path}'. "
                f"Ensure rdf_converter has completed successfully."
            )

        self._logger.info(
            "Loading ABox file '%s' into repository '%s'",
            abox_path,
            repository_id,
        )
        try:
            self._client.load_file(
                repository_id,
                abox_path,
                content_type="application/x-turtlestar",
            )
        except GraphDbLoadError as exc:
            raise GraphdbLoaderError(
                f"Failed to load ABox file into repository "
                f"'{repository_id}': {exc}",
            ) from exc
        except GraphDbConnectionError as exc:
            raise GraphdbLoaderError(
                f"GraphDB unreachable while loading ABox file: {exc}",
            ) from exc

    def _get_size(self, repository_id: str) -> int:
        """Query the repository triple count via GraphDB REST API.

        Raises:
            GraphdbLoaderError: If the size query fails.
        """
        try:
            return self._client.get_repository_size(repository_id)
        except GraphDbError as exc:
            raise GraphdbLoaderError(
                f"Failed to query repository size for "
                f"'{repository_id}': {exc}",
            ) from exc

    def _check_shutdown(self) -> None:
        """Check whether a shutdown has been requested and abort if so.

        Raises:
            GraphdbLoaderError: If shutdown has been requested.
        """
        if self._shutdown is not None and self._shutdown.is_shutdown_requested():
            raise GraphdbLoaderError(
                f"Shutdown requested: {self._shutdown.reason}"
            )

    def _count_loaded_files(self) -> int:
        """Count how many files were loaded in this sequence.

        Returns an integer from 0 to 3 (TBox core + extension + seed).
        ABox file count is tracked separately.
        """
        count = 2  # core_ttl + extension_ttl (both always loaded)
        if self._config.ontology.seed.enabled:
            count += 1
        # The ABox file count is tracked separately by the workflow
        return count

    @staticmethod
    def _count_triples_via_rdflib(file_path: Path) -> int:
        """Parse a Turtle file with ``rdflib`` and return its triple count.

        **Only** safe for small files (TBox/seed, typically KB range).
        Do **not** use for ABox ``.ttls`` files which can be 500 MB+ and
        may contain RDF-star syntax that ``rdflib`` does not support.

        ``rdflib`` is imported lazily because it is only needed when
        TBox or seed files are loaded.
        """
        import rdflib  # noqa: PLC0415 — lazy import for small-file parsing

        graph = rdflib.Graph()
        graph.parse(str(file_path))
        return len(graph)
