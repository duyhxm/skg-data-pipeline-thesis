"""Store serialization and manifest writer for rdf_converter."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pyoxigraph import Store

from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import (
    Namespaces,
    ONTOLOGY_VERSIONS,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder import (
    count_named_nodes,
    count_quads,
    count_quoted_triples,
    serialize_store,
)


class Serializer:
    """Serialize pyoxigraph Store to .ttls and emit manifest.json.

    Attributes:
        output_dir: Root output directory.
        job_id: Job identifier for path construction.
        namespaces: Namespace definitions for Turtle prefix declarations.
    """

    def __init__(
        self,
        output_dir: str | Path = Path("data/pipeline"),
        job_id: str = "",
        namespaces: Namespaces | None = None,
    ) -> None:
        """Initialize the serializer.

        Args:
            output_dir: Root output directory.
            job_id: Job identifier (e.g., ``"neurips_2017"``).
            namespaces: Namespace definitions for prefix declarations.
        """
        self._output_dir = Path(output_dir)
        self._job_id = str(job_id) if job_id else "unknown"
        self._ns = namespaces or Namespaces()

    def _run_dir(self, run_id: str) -> Path:
        """Get the output directory for a specific run.

        Path: ``{output_dir}/{job_id}/graph_export/{run_id}/``
        """
        return self._output_dir / self._job_id / "graph_export" / run_id

    def write_ttls(self, store: Store, run_id: str) -> Path:
        """Serialize the store to a .ttls file.

        Writes atomically: write to .tmp first, then rename.
        Auto-creates parent directories.

        Args:
            store: The pyoxigraph Store to serialize.
            run_id: Run identifier (UUID v4 string).

        Returns:
            Path to the written .ttls file.

        Raises:
            OSError: If disk I/O fails.
        """
        run_dir = self._run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        filename = f"skg-{self._job_id}.ttls"
        output_path = run_dir / filename
        tmp_path = run_dir / f".{filename}.tmp"

        # Serialize store to bytes
        data = serialize_store(store)

        # Prepend Turtle prefix declarations
        prefixes = self._ns.prefixes()
        full_content = prefixes + data.decode("utf-8")

        # Atomic write
        tmp_path.write_text(full_content, encoding="utf-8")
        os.replace(str(tmp_path), str(output_path))

        return output_path

    def write_manifest(
        self,
        manifest: dict[str, Any],
        run_id: str,
    ) -> Path:
        """Write manifest.json alongside the .ttls file.

        Args:
            manifest: Manifest data dict.
            run_id: Run identifier.

        Returns:
            Path to the written manifest.json file.
        """
        run_dir = self._run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = run_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return manifest_path

    def _build_iri_namespaces(self) -> dict[str, str]:
        """Build the ``iri_namespaces`` section of the manifest.

        Includes the core ``skgr`` namespace and per-venue resource
        namespaces (``skgr-{venue}``).

        Returns:
            Dict mapping prefix keys to IRI strings.
        """
        ns_map: dict[str, str] = {"skgr": self._ns.skgr}
        for venue_key in self._ns.venue_resource_ns:
            iri = self._ns.resource_ns(venue_key)
            if iri:
                ns_map[f"skgr-{venue_key}"] = iri
        return ns_map

    def build_manifest(
        self,
        *,
        run_id: str,
        execution_mode: str,
        is_reprocess: bool,
        papers_total_in_filter: int,
        papers_processed: int,
        papers_failed: int,
        store_stats: dict[str, int] | None = None,
        predicate_invalid_count: int = 0,
    ) -> dict[str, Any]:
        """Build a manifest dict matching the spec schema.

        Args:
            run_id: Run identifier.
            execution_mode: Execution mode string (``"run"``, ``"continue"``,
                ``"reprocess"``).
            is_reprocess: Whether this is a reprocess run.
            papers_total_in_filter: Number of papers matching the query filter.
            papers_processed: Number of successfully processed papers.
            papers_failed: Number of failed papers.
            store_stats: Store statistics (named_nodes, quads, quoted_triples).
            predicate_invalid_count: Number of domain/range validation failures.

        Returns:
            Manifest dict ready for JSON serialization.
        """
        filename = f"skg-{self._job_id}.ttls"

        manifest: dict[str, Any] = {
            "job_id": self._job_id,
            "run_id": run_id,
            "exported_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "execution_mode": execution_mode,
            "reprocess": is_reprocess,
            "papers_total_in_filter": papers_total_in_filter,
            "papers_processed": papers_processed,
            "papers_failed": papers_failed,
            "store_stats": store_stats or {
                "named_nodes": 0,
                "quads": 0,
                "quoted_triples": 0,
            },
            "ontology_versions": dict(ONTOLOGY_VERSIONS),
            "iri_namespaces": self._build_iri_namespaces(),
            "output_format": "TURTLE-STAR",
            "filename": filename,
            "predicate_invalid_count": predicate_invalid_count,
        }
        return manifest

    def compute_store_stats(self, store: Store) -> dict[str, int]:
        """Compute store statistics for the manifest.

        Args:
            store: The pyoxigraph Store.

        Returns:
            Dict with ``named_nodes``, ``quads``, ``quoted_triples`` counts.
        """
        return {
            "named_nodes": count_named_nodes(store),
            "quads": count_quads(store),
            "quoted_triples": count_quoted_triples(store),
        }

    def maybe_link_latest(self, run_id: str) -> Path | None:
        """Create a best-effort symlink ``latest -> {run_id}``.

        Args:
            run_id: Run identifier.

        Returns:
            Path to the symlink, or ``None`` if creation failed.
        """
        try:
            run_dir = self._run_dir(run_id)
            latest_link = run_dir.parent / "latest"
            # Remove existing symlink if present
            if latest_link.is_symlink() or latest_link.exists():
                latest_link.unlink()
            os.symlink(run_id, str(latest_link), target_is_directory=True)
            return latest_link
        except OSError:
            return None
