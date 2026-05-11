"""GraphDB client error hierarchy.

All exceptions inherit from ``GraphDbError`` to allow callers to catch
a single base type while preserving specific error semantics.
"""

from __future__ import annotations


class GraphDbError(Exception):
    """Base exception for all GraphDB client errors."""


class GraphDbConnectionError(GraphDbError):
    """GraphDB instance unreachable (DNS, network, port closed)."""


class GraphDbRepositoryError(GraphDbError):
    """Repository operation failed (create, delete, check existence)."""


class GraphDbLoadError(GraphDbError):
    """RDF data load failed (invalid file, server error during import).

    Attributes:
        http_status: The HTTP status code returned by the server, if available.
            ``None`` when the error occurred before an HTTP response was received
            (e.g. file not found on disk).
    """

    def __init__(self, message: str, *, http_status: int | None = None) -> None:
        self.http_status = http_status
        super().__init__(message)


class GraphDbQueryError(GraphDbError):
    """SPARQL query or repository status query failed.

    Attributes:
        http_status: The HTTP status code returned by the server, if available.
    """

    def __init__(self, message: str, *, http_status: int | None = None) -> None:
        self.http_status = http_status
        super().__init__(message)
