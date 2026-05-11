"""Hexagonal port for GraphDB triplestore operations.

``GraphDbPort`` is a :class:`Protocol` — any class implementing the methods
below satisfies the contract without explicit inheritance. This enables
swapping the HTTP adapter (``GraphDbClient``) with a mock or alternative
triplestore adapter without changing callers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class GraphDbPort(Protocol):
    """Hexagonal port for GraphDB triplestore operations.

    All methods raise :class:`skg_pipeline.infrastructure.graphdb.errors.GraphDbConnectionError`
    when the GraphDB instance is unreachable.
    """

    def repository_exists(self, repository_id: str) -> bool:
        """Check if a repository exists on the GraphDB instance.

        Args:
            repository_id: Unique repository identifier.

        Returns:
            ``True`` if the repository exists, ``False`` otherwise.

        Raises:
            GraphDbConnectionError: If the GraphDB instance is unreachable.
        """

    def list_repositories(self) -> list[str]:
        """List all repository IDs on the GraphDB instance.

        Returns:
            Sorted list of repository IDs currently configured.

        Raises:
            GraphDbConnectionError: If the GraphDB instance is unreachable.
        """

    def create_repository(self, repository_id: str, config_ttl: str) -> None:
        """Create a new repository with the given Turtle configuration.

        The ``config_ttl`` string is a Turtle-serialized repository configuration
        (see the embedded :attr:`GraphDbClient.REPO_CONFIG_TEMPLATE` for the
        default template used by the HTTP adapter).

        Args:
            repository_id: Unique repository identifier (e.g. ``"neurips-kg"``).
            config_ttl: Turtle serialization of repository configuration parameters.

        Raises:
            GraphDbRepositoryError: If the repository already exists or creation fails.
            GraphDbConnectionError: If the GraphDB instance is unreachable.
        """

    def load_file(
        self,
        repository_id: str,
        file_path: Path,
        *,
        content_type: str = "text/turtle",
        base_iri: str | None = None,
    ) -> int:
        """Load an RDF file into the repository via HTTP POST.

        The file is streamed to avoid loading the entire file into memory.
        Suitable for large ABox files (500 MB+).

        Args:
            repository_id: Target repository.
            file_path: Path to the RDF file (``.ttl``, ``.nt``, ``.ttls``, etc.).
            content_type: MIME type of the file content.
            base_iri: Optional base URI for resolving relative IRIs in the file.
                Maps to the ``baseURI`` query parameter of the GraphDB REST endpoint.

        Returns:
            HTTP status code from the server (``200`` = success).

        Raises:
            GraphDbLoadError: If the file does not exist, is unreadable,
                or the GraphDB server returns an error (4xx/5xx).
            GraphDbConnectionError: If the GraphDB instance is unreachable.
        """

    def get_repository_size(self, repository_id: str) -> int:
        """Get the total number of triples in the repository.

        Uses the native GraphDB REST endpoint ``GET /rest/repositories/{id}/size``
        which returns the triple count in O(1) without a full SPARQL index scan.

        Args:
            repository_id: Target repository.

        Returns:
            Integer triple count.

        Raises:
            GraphDbQueryError: If the REST call fails.
            GraphDbConnectionError: If the GraphDB instance is unreachable.
        """
