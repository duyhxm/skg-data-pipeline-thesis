"""Tests for rdf_converter serializer."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from pyoxigraph import (
    Literal,
    NamedNode,
    RdfFormat,
    Store,
    parse as oxi_parse,
)

from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import (
    Namespaces,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.serializer import (
    Serializer,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder import (
    add_annotation,
    add_triple,
)

# ── Test fixtures ─────────────────────────────────────────────────────────────

S = NamedNode("https://example.org/subject")
P = NamedNode("https://example.org/predicate")
OBJ = NamedNode("https://example.org/object")
ANNOT_P = NamedNode("https://example.org/ann")
ANNOT_O = Literal("val")


# ── write_ttls ────────────────────────────────────────────────────────────────


class TestWriteTtls:
    def test_round_trip_preserves_quads(self, tmp_path: Path) -> None:
        """Regular triples survive serialization -> parse round-trip."""
        store = Store()
        add_triple(store, S, P, OBJ)

        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        path = serializer.write_ttls(store, "run_001")

        assert path.exists()
        assert path.suffix == ".ttls"

        # Parse back and verify quad
        parsed = Store()
        for quad in oxi_parse(path.read_bytes(), format=RdfFormat.TURTLE):
            parsed.add(quad)

        quads = list(parsed.quads_for_pattern(S, P, OBJ, None))
        assert len(quads) == 1

    def test_reified_triples_survive_round_trip(self, tmp_path: Path) -> None:
        """RDF 1.2 reified triples survive serialization -> parse round-trip."""
        store = Store()
        add_annotation(store, S, P, OBJ, ANNOT_P, ANNOT_O)

        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        path = serializer.write_ttls(store, "run_001")

        # Parse back and check for annotation content
        parsed = Store()
        for quad in oxi_parse(path.read_bytes(), format=RdfFormat.TURTLE):
            parsed.add(quad)

        # The annotation should exist in the re-parsed store
        found = False
        for quad in parsed.quads_for_pattern(None, None, None, None):
            if quad.predicate == ANNOT_P and quad.object == ANNOT_O:
                found = True
        assert found, (
            f"Annotation ({ANNOT_P.value}, {ANNOT_O.value}) "
            f"not found after round-trip"
        )

    def test_atomic_write_no_tmp_file_on_success(self, tmp_path: Path) -> None:
        """No .tmp file should remain after success."""
        store = Store()
        add_triple(store, S, P, OBJ)

        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        path = serializer.write_ttls(store, "run_001")

        # No .tmp file should remain
        tmp_files = list(path.parent.glob(".*.tmp"))
        assert len(tmp_files) == 0

    def test_output_directory_auto_created(self, tmp_path: Path) -> None:
        """Parent directories are created when they don't exist."""
        store = Store()
        add_triple(store, S, P, OBJ)

        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        path = serializer.write_ttls(store, "run_001")

        assert path.parent.exists()
        assert path.parent.is_dir()


# ── Empty store ───────────────────────────────────────────────────────────────


class TestEmptyStore:
    def test_empty_store_produces_valid_turtle(self, tmp_path: Path) -> None:
        """Empty store should produce a valid Turtle file with @prefix."""
        store = Store()

        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        path = serializer.write_ttls(store, "run_001")

        content = path.read_text("utf-8")
        assert "@prefix" in content

        # Should parse without error
        parsed = Store()
        for quad in oxi_parse(path.read_bytes(), format=RdfFormat.TURTLE):
            parsed.add(quad)

        # Valid but empty (only prefix declarations)
        counts = list(parsed.quads_for_pattern(None, None, None, None))
        assert len(counts) == 0


# ── Manifest ──────────────────────────────────────────────────────────────────


class TestManifest:
    def test_manifest_all_fields_present(self, tmp_path: Path) -> None:
        """build_manifest returns dict with all fields matching the spec schema."""
        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        manifest = serializer.build_manifest(
            run_id="run_001",
            execution_mode="run",
            is_reprocess=False,
            papers_total_in_filter=100,
            papers_processed=98,
            papers_failed=2,
            store_stats={
                "named_nodes": 50,
                "quads": 200,
                "quoted_triples": 10,
            },
            predicate_invalid_count=1,
        )

        assert manifest["job_id"] == "test_job"
        assert manifest["run_id"] == "run_001"
        assert manifest["execution_mode"] == "run"
        assert manifest["reprocess"] is False
        assert manifest["papers_total_in_filter"] == 100
        assert manifest["papers_processed"] == 98
        assert manifest["papers_failed"] == 2
        assert manifest["store_stats"]["named_nodes"] == 50
        assert manifest["store_stats"]["quads"] == 200
        assert manifest["store_stats"]["quoted_triples"] == 10
        assert manifest["output_format"] == "TURTLE-STAR"
        assert manifest["filename"] == "skg-test_job.ttls"
        assert manifest["predicate_invalid_count"] == 1
        assert "ontology_versions" in manifest
        assert "iri_namespaces" in manifest
        assert "exported_at" in manifest

    def test_manifest_store_stats_defaults(self, tmp_path: Path) -> None:
        """When store_stats is None, defaults to zero counts."""
        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        manifest = serializer.build_manifest(
            run_id="run_001",
            execution_mode="run",
            is_reprocess=False,
            papers_total_in_filter=10,
            papers_processed=10,
            papers_failed=0,
        )
        assert manifest["store_stats"] == {
            "named_nodes": 0,
            "quads": 0,
            "quoted_triples": 0,
        }

    def test_manifest_written_to_disk(self, tmp_path: Path) -> None:
        """write_manifest produces a valid JSON file at the expected location."""
        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        manifest = serializer.build_manifest(
            run_id="run_001",
            execution_mode="run",
            is_reprocess=False,
            papers_total_in_filter=10,
            papers_processed=10,
            papers_failed=0,
        )
        path = serializer.write_manifest(manifest, "run_001")

        assert path.exists()
        assert path.name == "manifest.json"

        # Verify it is valid JSON
        with open(path) as f:
            loaded = json.load(f)
        assert loaded["job_id"] == "test_job"

    def test_compute_store_stats(self) -> None:
        """compute_store_stats returns correct counts for a store with triples."""
        store = Store()
        add_triple(store, S, P, OBJ)

        serializer = Serializer(output_dir="/tmp", job_id="test")
        stats = serializer.compute_store_stats(store)

        assert stats["quads"] >= 1
        assert stats["named_nodes"] >= 3
        assert "quoted_triples" in stats

    def test_compute_store_stats_empty(self) -> None:
        """compute_store_stats returns zeros for an empty store."""
        store = Store()

        serializer = Serializer(output_dir="/tmp", job_id="test")
        stats = serializer.compute_store_stats(store)

        assert stats["quads"] == 0
        assert stats["named_nodes"] == 0
        assert stats["quoted_triples"] == 0


# ── iri_namespaces (dynamic venue namespace) ─────────────────────────────────


class TestIriNamespaces:
    """Test _build_iri_namespaces builds dynamic venue namespaces."""

    def test_default_no_venue_ns(self, tmp_path: Path) -> None:
        """When no venue namespaces configured, only skgr is present."""
        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        ns = serializer._build_iri_namespaces()

        assert ns == {"skgr": "https://duyhxm.github.io/skg-ontology/resource/core/"}

    def test_single_venue(self, tmp_path: Path) -> None:
        """Single venue adds skgr-{venue} namespace."""
        custom_ns = Namespaces(
            venue_resource_ns={"neurips": "https://example.org/resource/neurips/"},
        )
        serializer = Serializer(
            output_dir=tmp_path,
            job_id="test_job",
            namespaces=custom_ns,
        )
        ns = serializer._build_iri_namespaces()

        assert ns["skgr"] == "https://duyhxm.github.io/skg-ontology/resource/core/"
        assert ns["skgr-neurips"] == "https://example.org/resource/neurips/"

    def test_multiple_venues(self, tmp_path: Path) -> None:
        """Multiple venues all add skgr-{venue} namespaces."""
        custom_ns = Namespaces(
            venue_resource_ns={
                "neurips": "https://example.org/resource/neurips/",
                "icml": "https://example.org/resource/icml/",
            },
        )
        serializer = Serializer(
            output_dir=tmp_path,
            job_id="test_job",
            namespaces=custom_ns,
        )
        ns = serializer._build_iri_namespaces()

        assert ns["skgr"] == "https://duyhxm.github.io/skg-ontology/resource/core/"
        assert ns["skgr-neurips"] == "https://example.org/resource/neurips/"
        assert ns["skgr-icml"] == "https://example.org/resource/icml/"

    def test_venue_namespace_in_manifest(self, tmp_path: Path) -> None:
        """iri_namespaces appears in manifest with correct content."""
        custom_ns = Namespaces(
            venue_resource_ns={"neurips": "https://example.org/resource/neurips/"},
        )
        serializer = Serializer(
            output_dir=tmp_path,
            job_id="test_job",
            namespaces=custom_ns,
        )
        manifest = serializer.build_manifest(
            run_id="run_001",
            execution_mode="run",
            is_reprocess=False,
            papers_total_in_filter=10,
            papers_processed=10,
            papers_failed=0,
        )

        iri_ns = manifest["iri_namespaces"]
        assert iri_ns["skgr"] == "https://duyhxm.github.io/skg-ontology/resource/core/"
        assert iri_ns["skgr-neurips"] == "https://example.org/resource/neurips/"


# ── Symlink ───────────────────────────────────────────────────────────────────


class TestSymlink:
    def test_maybe_link_latest_creates_symlink(self, tmp_path: Path) -> None:
        """maybe_link_latest creates a 'latest' symlink to the run directory."""
        if sys.platform == "win32":
            pytest.skip("Symlink test requires Unix-like OS")

        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        # Create the run dir first
        run_dir = tmp_path / "test_job" / "graph_export" / "run_001"
        run_dir.mkdir(parents=True)

        link = serializer.maybe_link_latest("run_001")

        assert link is not None
        assert link.exists()
        assert link.is_symlink()
        assert os.readlink(str(link)) == "run_001"

    def test_maybe_link_latest_replaces_existing(
        self, tmp_path: Path
    ) -> None:
        """Calling maybe_link_latest again replaces the existing symlink."""
        if sys.platform == "win32":
            pytest.skip("Symlink test requires Unix-like OS")

        serializer = Serializer(output_dir=tmp_path, job_id="test_job")

        # First run
        (tmp_path / "test_job" / "graph_export" / "run_001").mkdir(parents=True)
        link1 = serializer.maybe_link_latest("run_001")
        assert link1 is not None
        assert os.readlink(str(link1)) == "run_001"

        # Second run - should replace
        (tmp_path / "test_job" / "graph_export" / "run_002").mkdir(parents=True)
        link2 = serializer.maybe_link_latest("run_002")
        assert link2 is not None
        assert os.readlink(str(link2)) == "run_002"

    def test_maybe_link_latest_no_run_dir(self, tmp_path: Path) -> None:
        """When the parent directory does not exist, returns None."""
        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        link = serializer.maybe_link_latest("run_001")
        # Should return None because parent dir does not exist
        assert link is None


# ── Naming ────────────────────────────────────────────────────────────────────


class TestNaming:
    def test_default_job_id(self, tmp_path: Path) -> None:
        """When job_id is empty string, defaults to 'unknown'."""
        serializer = Serializer(output_dir=tmp_path, job_id="")
        assert serializer._job_id == "unknown"

    def test_filename_contains_job_id(self, tmp_path: Path) -> None:
        """The .ttls filename includes the job_id."""
        store = Store()
        add_triple(store, S, P, OBJ)

        serializer = Serializer(output_dir=tmp_path, job_id="neurips_2017")
        path = serializer.write_ttls(store, "run_001")

        assert path.name == "skg-neurips_2017.ttls"

    def test_run_dir_structure(self, tmp_path: Path) -> None:
        """The run directory follows the spec path layout."""
        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        run_dir = serializer._run_dir("run_001")

        assert str(run_dir).endswith(
            "test_job/graph_export/run_001"
        ), f"Unexpected path: {run_dir}"


# ── Prefixes ──────────────────────────────────────────────────────────────────


class TestPrefixes:
    def test_prefixes_included_in_output(self, tmp_path: Path) -> None:
        """The .ttls file should start with @prefix declarations."""
        store = Store()
        add_triple(store, S, P, OBJ)

        serializer = Serializer(output_dir=tmp_path, job_id="test_job")
        path = serializer.write_ttls(store, "run_001")

        content = path.read_text("utf-8")
        assert content.startswith("@prefix")
        # Should have all namespace prefixes
        assert "@prefix skg:" in content
        assert "@prefix dcterms:" in content
        assert "@prefix skgr:" in content

    def test_custom_namespaces(self, tmp_path: Path) -> None:
        """Custom Namespaces instance can be passed to Serializer."""
        custom_ns = Namespaces()
        store = Store()
        add_triple(store, S, P, OBJ)

        serializer = Serializer(
            output_dir=tmp_path,
            job_id="test_job",
            namespaces=custom_ns,
        )
        path = serializer.write_ttls(store, "run_001")

        content = path.read_text("utf-8")
        assert content.startswith("@prefix")
