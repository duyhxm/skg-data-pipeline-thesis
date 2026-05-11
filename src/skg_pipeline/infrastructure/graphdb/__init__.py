"""GraphDB triplestore client — hexagonal port + HTTP adapter.

Provides :class:`GraphDbPort` (protocol interface) and :class:`GraphDbClient`
(``httpx``-based adapter) for repository management and RDF data loading
via the GraphDB REST API.

Usage::

    from skg_pipeline.infrastructure.graphdb import (
        GraphDbClient,
        GraphDbConnectionError,
        GraphDbError,
        GraphDbLoadError,
        GraphDbPort,
        GraphDbQueryError,
        GraphDbRepositoryError,
    )
"""

from skg_pipeline.infrastructure.graphdb.client import GraphDbClient
from skg_pipeline.infrastructure.graphdb.errors import (
    GraphDbConnectionError,
    GraphDbError,
    GraphDbLoadError,
    GraphDbQueryError,
    GraphDbRepositoryError,
)
from skg_pipeline.infrastructure.graphdb.port import GraphDbPort

__all__ = [
    "GraphDbClient",
    "GraphDbConnectionError",
    "GraphDbError",
    "GraphDbLoadError",
    "GraphDbPort",
    "GraphDbQueryError",
    "GraphDbRepositoryError",
]
