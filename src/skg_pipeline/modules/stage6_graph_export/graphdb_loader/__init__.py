"""GraphDB Loader module — Stage 6 terminal pipeline module.

Loads the RDF knowledge graph (TBox ontology, seed individuals, and ABox
``.ttls`` file) into a live GraphDB triplestore via the GraphDB REST API.

Public API
----------
- :class:`GraphdbLoaderError` — base exception for module errors.
- :class:`RdfOutputNotFoundError` — upstream ``rdf_converter`` artifact
  not found on the filesystem.
- :class:`ManifestParseError` — ``manifest.json`` parse failure.
- :class:`GraphdbLoaderWorker` — orchestrates the full load sequence:
  repository creation, ontology loading, ABox loading, post-load verification.
- :class:`LoadResult` — dataclass holding triple counts for each phase
  and the final repository size.

See ``docs/designs/pipelines/06-graph-export/modules/graphdb-loader.md``
for the full module specification.
"""

from skg_pipeline.modules.stage6_graph_export.graphdb_loader.errors import (
    GraphdbLoaderError,
    ManifestParseError,
    RdfOutputNotFoundError,
)
from skg_pipeline.modules.stage6_graph_export.graphdb_loader.worker import (
    GraphdbLoaderWorker,
    LoadResult,
)

__all__ = [
    "GraphdbLoaderError",
    "GraphdbLoaderWorker",
    "LoadResult",
    "ManifestParseError",
    "RdfOutputNotFoundError",
]
