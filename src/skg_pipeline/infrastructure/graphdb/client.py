"""HTTP adapter implementing ``GraphDbPort`` via ``httpx``.

``GraphDbClient`` communicates with GraphDB's REST API for repository
management and RDF data loading.  It follows the hexagonal port-adapter
pattern — the port is defined in :mod:`skg_pipeline.infrastructure.graphdb.port`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx

from skg_pipeline.infrastructure.graphdb.errors import (
    GraphDbConnectionError,
    GraphDbLoadError,
    GraphDbQueryError,
    GraphDbRepositoryError,
)
from skg_pipeline.infrastructure.logging import get_logger

logger = get_logger(__name__)


class GraphDbClient:
    """HTTP adapter implementing :class:`GraphDbPort` via ``httpx``.

    Communicates with GraphDB's REST API:
        - Repository management: ``GET /rest/repositories``,
          ``POST /rest/repositories``, ``GET /rest/repositories/{id}``
        - Data loading: ``POST /repositories/{id}/statements``
        - Repository size: ``GET /rest/repositories/{id}/size``

    Example::

        client = GraphDbClient(
            "http://localhost:7200",
            timeout=300.0,
            username="admin",
            password_env="GRAPHDB_PASSWORD",
        )
        exists = client.repository_exists("skg-neurips")
        if not exists:
            client.create_repository(
                "skg-neurips",
                GraphDbClient.REPO_CONFIG_TEMPLATE.format(
                    repository_id="skg-neurips",
                    repository_label="SKG NeurIPS Knowledge Graph",
                ),
            )
        status = client.load_file(
            "skg-neurips",
            Path("/tmp/abox.ttls"),
            content_type="application/x-turtlestar",
        )
        size = client.get_repository_size("skg-neurips")
    """

    REPO_CONFIG_TEMPLATE = (
        '@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n'
        '@prefix rep: <http://www.openrdf.org/config/repository#> .\n'
        '@prefix sr: <http://www.openrdf.org/config/repository/sail#> .\n'
        '@prefix sail: <http://www.openrdf.org/config/sail#> .\n'
        '@prefix owlim: <http://www.ontotext.com/trree/owlim#> .\n'
        '\n'
        '[] a rep:Repository ;\n'
        '    rep:repositoryID "{repository_id}" ;\n'
        '    rdfs:label "{repository_label}" ;\n'
        '    rep:repositoryImpl [\n'
        '    rep:repositoryType "graphdb:SailRepository" ;\n'
        '        sr:sailImpl [\n'
        '            sail:sailType "graphdb:Sail" ;\n'
        '            owlim:base-URL "https://duyhxm.github.io/skg-ontology/core#" ;\n'
        '            owlim:defaultNS "https://duyhxm.github.io/skg-ontology/core#" ;\n'
        '            owlim:ruleset "rdfsplus-optimized" ;\n'
        '            owlim:read-only "false" ;\n'
        '            owlim:enable-literal-index "true" ;\n'
        '            owlim:enable-context-index "false" ;\n'
        '            owlim:entity-id-size "32" ;\n'
        '        ]\n'
        '    ] .\n'
    )

    def __init__(
        self,
        endpoint_url: str,
        *,
        timeout: float = 300.0,
        max_retries: int = 3,
        username: str | None = None,
        password: str | None = None,
        password_env: str | None = None,
    ) -> None:
        """Initialize the GraphDB HTTP client.

        Args:
            endpoint_url: Base URL of the GraphDB instance
                (e.g. ``"http://localhost:7200"``).
            timeout: HTTP request timeout in seconds.  Default is 300 s
                (5 minutes) to accommodate large file uploads.
            max_retries: Number of connection-level retries for transient
                network failures.  Set to ``0`` to disable retries (the
                orchestrator handles retry via ``TRANSIENT`` error
                classification + ``continue`` mode).
            username: Basic auth username.  ``None`` = no authentication.
            password: Basic auth password.  Takes precedence over
                ``password_env`` when both are provided.
            password_env: Environment variable name containing the password.
                Only used when ``password`` is ``None``.
        """
        self._endpoint_url = endpoint_url.rstrip("/")

        # Resolve password: explicit value > env var > no auth
        resolved_password: str | None = password
        if resolved_password is None and password_env is not None:
            resolved_password = os.environ.get(password_env)

        self._username = username
        self._max_retries = max_retries

        transport = httpx.HTTPTransport(retries=max_retries)

        self._client = httpx.Client(
            base_url=self._endpoint_url,
            transport=transport,
            timeout=timeout,
            auth=(username, resolved_password)
            if username is not None and resolved_password is not None
            else None,
        )

    # ------------------------------------------------------------------
    # Public API — implements GraphDbPort
    # ------------------------------------------------------------------

    def repository_exists(self, repository_id: str) -> bool:
        """Check if a repository exists via ``GET /rest/repositories/{id}``.

        Returns ``True`` for HTTP 200, ``False`` for HTTP 404.
        All other status codes and network errors become exceptions.
        """
        path = f"/rest/repositories/{repository_id}"
        logger.debug("GraphDB API: GET %s", path)

        try:
            response = self._client.get(path)
        except httpx.ConnectError as exc:
            raise GraphDbConnectionError(
                f"Connection failed to GraphDB at {self._endpoint_url}: {exc}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise GraphDbConnectionError(
                f"Timeout connecting to GraphDB at {self._endpoint_url}: {exc}"
            ) from exc
        except httpx.RequestError as exc:
            raise GraphDbConnectionError(
                f"Request error connecting to GraphDB: {exc}"
            ) from exc

        if response.status_code == 200:
            return True
        if response.status_code == 404:
            return False

        raise GraphDbRepositoryError(
            f"Unexpected HTTP {response.status_code} checking repository "
            f"'{repository_id}' existence"
        )

    def list_repositories(self) -> list[str]:
        """List all repository IDs via ``GET /rest/repositories``."""
        path = "/rest/repositories"
        logger.debug("GraphDB API: GET %s", path)

        try:
            response = self._client.get(path)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise GraphDbConnectionError(
                f"Connection failed to GraphDB at {self._endpoint_url}: {exc}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise GraphDbConnectionError(
                f"Timeout connecting to GraphDB at {self._endpoint_url}: {exc}"
            ) from exc
        except httpx.RequestError as exc:
            raise GraphDbConnectionError(
                f"Request error connecting to GraphDB: {exc}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise GraphDbRepositoryError(
                f"Failed to list repositories: HTTP {exc.response.status_code}"
            ) from exc

        data: list[dict[str, Any]] = response.json()
        return sorted(item["id"] for item in data)

    def create_repository(self, repository_id: str, config_ttl: str) -> None:
        """Create a repository via ``POST /rest/repositories``.

        The ``config_ttl`` string is sent as a multipart form field named
        ``config`` with filename ``repo-config.ttl``.

        Raises:
            GraphDbRepositoryError: If creation fails (including HTTP 409
                conflict when the repository already exists).
        """
        path = "/rest/repositories"
        logger.debug("GraphDB API: POST %s (repository_id=%s)", path, repository_id)

        files: dict[str, tuple[str, bytes, str]] = {
            "config": ("repo-config.ttl", config_ttl.encode("utf-8"), "text/turtle"),
        }

        try:
            response = self._client.post(path, files=files)
        except httpx.ConnectError as exc:
            raise GraphDbConnectionError(
                f"Connection failed to GraphDB at {self._endpoint_url}: {exc}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise GraphDbConnectionError(
                f"Timeout connecting to GraphDB at {self._endpoint_url}: {exc}"
            ) from exc
        except httpx.RequestError as exc:
            raise GraphDbConnectionError(
                f"Request error connecting to GraphDB: {exc}"
            ) from exc

        if response.is_success:
            logger.info(
                "Repository '%s' created successfully on %s",
                repository_id,
                self._endpoint_url,
            )
            return

        if response.status_code == 409:
            raise GraphDbRepositoryError(
                f"Repository '{repository_id}' already exists on "
                f"{self._endpoint_url}"
            )

        raise GraphDbRepositoryError(
            f"Failed to create repository '{repository_id}' on "
            f"{self._endpoint_url}: HTTP {response.status_code} "
            f"{response.text[:500]}"
        )

    def load_file(
        self,
        repository_id: str,
        file_path: Path,
        *,
        content_type: str = "text/turtle",
        base_iri: str | None = None,
    ) -> int:
        """Load an RDF file via ``POST /repositories/{id}/statements``.

        The file content is streamed directly as the request body (not
        multipart), with the ``Content-Type`` header set to ``content_type``.

        Returns:
            HTTP status code (``200`` on success).

        Raises:
            GraphDbLoadError: If the file does not exist or the server
                returns an error (4xx/5xx).
        """
        if not file_path.exists():
            raise GraphDbLoadError(
                f"File not found for loading into repository '{repository_id}': "
                f"{file_path}"
            )

        params: dict[str, str] = {}
        if base_iri is not None:
            params["baseURI"] = base_iri

        path = f"/repositories/{repository_id}/statements"
        logger.debug(
            "GraphDB API: POST %s (content_type=%s, file=%s, size=%d)",
            path,
            content_type,
            file_path,
            file_path.stat().st_size,
        )

        try:
            with open(file_path, "rb") as f:
                response = self._client.post(
                    path,
                    content=f,
                    headers={"Content-Type": content_type},
                    params=params,
                )
        except httpx.ConnectError as exc:
            raise GraphDbConnectionError(
                f"Connection failed to GraphDB at {self._endpoint_url}"
                f" while loading file '{file_path}': {exc}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise GraphDbConnectionError(
                f"Timeout connecting to GraphDB at {self._endpoint_url}"
                f" while loading file '{file_path}': {exc}"
            ) from exc
        except httpx.RequestError as exc:
            raise GraphDbConnectionError(
                f"Request error while loading file '{file_path}' "
                f"into repository '{repository_id}': {exc}"
            ) from exc

        if response.is_success:
            logger.debug(
                "File '%s' loaded successfully into repository '%s' "
                "(HTTP %d)",
                file_path,
                repository_id,
                response.status_code,
            )
            return response.status_code

        raise GraphDbLoadError(
            f"Failed to load file '{file_path}' into repository "
            f"'{repository_id}': HTTP {response.status_code} "
            f"{response.text[:500]}",
            http_status=response.status_code,
        )

    def get_repository_size(self, repository_id: str) -> int:
        """Get the triple count via ``GET /rest/repositories/{id}/size``.

        GraphDB 10.x returns a JSON object with ``total``, ``explicit``,
        and ``inferred`` keys.  Older versions return a plain integer as
        text.  This method handles both formats.

        Returns:
            Integer triple count (``total`` from JSON, or direct int).

        Raises:
            GraphDbQueryError: If the REST call fails or the response
                cannot be parsed.
        """
        path = f"/rest/repositories/{repository_id}/size"
        logger.debug("GraphDB API: GET %s", path)

        try:
            response = self._client.get(path)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise GraphDbConnectionError(
                f"Connection failed to GraphDB at {self._endpoint_url}"
                f" while getting size for repository '{repository_id}': {exc}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise GraphDbConnectionError(
                f"Timeout connecting to GraphDB at {self._endpoint_url}"
                f" while getting size for repository '{repository_id}': {exc}"
            ) from exc
        except httpx.RequestError as exc:
            raise GraphDbConnectionError(
                f"Request error while getting size for repository "
                f"'{repository_id}': {exc}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise GraphDbQueryError(
                f"Failed to get size for repository '{repository_id}': "
                f"HTTP {exc.response.status_code}",
                http_status=exc.response.status_code,
            ) from exc

        # Handle both plain integer text and JSON object responses
        text = response.text.strip()
        try:
            return int(text)
        except (ValueError, TypeError):
            pass

        # Try JSON format: {"total": N, "explicit": N, "inferred": N}
        try:
            data = response.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise GraphDbQueryError(
                f"Invalid response from size endpoint for repository "
                f"'{repository_id}': expected integer or JSON, got '{text[:200]}'"
            ) from exc

        total = data.get("total")
        if total is not None:
            try:
                return int(total)
            except (ValueError, TypeError) as exc:
                raise GraphDbQueryError(
                    f"Invalid 'total' field in JSON response from size endpoint "
                    f"for repository '{repository_id}': {total}"
                ) from exc

        raise GraphDbQueryError(
            f"JSON response from size endpoint for repository "
            f"'{repository_id}' missing 'total' key: got {text[:200]}"
        )

    # ------------------------------------------------------------------
    # Context manager support for explicit cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying HTTP client session."""
        self._client.close()

    def __enter__(self) -> GraphDbClient:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()
