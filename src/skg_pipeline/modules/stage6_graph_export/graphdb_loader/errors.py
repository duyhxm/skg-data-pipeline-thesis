"""Error hierarchy for the graphdb_loader module.

All exceptions inherit from ``GraphdbLoaderError`` to allow callers to catch
a single base type while preserving specific error semantics:

- ``RdfOutputNotFoundError`` — the ``rdf_converter`` output file (``.ttls``
  or ``manifest.json``) was not found on the filesystem.
- ``ManifestParseError`` — the ``manifest.json`` file is invalid or
  unparseable JSON.

See ``docs/designs/pipelines/06-graph-export/modules/graphdb-loader.md`` §5.5
for the full error hierarchy.
"""

from __future__ import annotations


class GraphdbLoaderError(Exception):
    """Base exception for all graphdb_loader module errors."""


class RdfOutputNotFoundError(GraphdbLoaderError):
    """The rdf_converter output file (.ttls or manifest.json) was not found.

    This is a FATAL error — the pipeline cannot proceed without the upstream
    artifact.  The operator should verify that ``rdf_converter`` has completed
    successfully before retrying.
    """


class ManifestParseError(GraphdbLoaderError):
    """Failed to parse the manifest.json file.

    This is a FATAL error — the manifest provides essential metadata
    (``run_id``, ``filename``, ``papers_processed``) required for the
    GraphDB load sequence.
    """
