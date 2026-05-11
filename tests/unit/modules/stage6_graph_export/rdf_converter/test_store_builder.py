"""Tests for rdf_converter store builder utilities."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from pyoxigraph import (
    NamedNode,
    Literal,
    RdfFormat,
    Store,
    Triple,
    parse as oxi_parse,
)

from skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder import (
    add_triple,
    add_annotation,
    add_annotations,
    count_quads,
    count_quoted_triples,
    count_named_nodes,
    open_store,
    serialize_store,
)


# ── Test Fixtures ───────────────────────────────────────────────────────────────

S = NamedNode("https://example.org/subject")
P = NamedNode("https://example.org/predicate")
OBJ = NamedNode("https://example.org/object")
ANNOT_P = NamedNode("https://example.org/annotationPredicate")
ANNOT_O = Literal("annotation_value")
LITERAL_O = Literal("hello", language="en")


# ── add_triple ──────────────────────────────────────────────────────────────────


class TestAddTriple:
    def test_adds_regular_quad(self) -> None:
        store = Store()
        add_triple(store, S, P, OBJ)
        quads = list(store.quads_for_pattern(S, P, OBJ, None))
        assert len(quads) == 1
        assert quads[0].subject == S
        assert quads[0].predicate == P
        assert quads[0].object == OBJ

    def test_adds_with_literal_object(self) -> None:
        store = Store()
        add_triple(store, S, P, LITERAL_O)
        quads = list(store.quads_for_pattern(S, P, None, None))
        assert len(quads) == 1
        assert quads[0].object == LITERAL_O

    def test_dedup_idempotent(self) -> None:
        store = Store()
        add_triple(store, S, P, OBJ)
        add_triple(store, S, P, OBJ)  # Same triple again
        quads = list(store.quads_for_pattern(S, P, OBJ, None))
        assert len(quads) == 1  # pyoxigraph deduplicates


# ── add_annotation ──────────────────────────────────────────────────────────────


class TestAddAnnotation:
    def test_adds_reified_triple(self) -> None:
        store = Store()
        add_annotation(store, S, P, OBJ, ANNOT_P, ANNOT_O)
        # Check: a reified triple should exist (quad with Triple as object)
        found_reified = False
        found_annotation = False
        for quad in store.quads_for_pattern(None, None, None, None):
            if isinstance(quad.object, Triple):
                inner = quad.object
                assert inner.subject == S
                assert inner.predicate == P
                assert inner.object == OBJ
                found_reified = True
            if quad.predicate == ANNOT_P and quad.object == ANNOT_O:
                # The annotation should be on a BlankNode reifier
                found_annotation = True
        assert found_reified, "No reified triple found"
        assert found_annotation, "No annotation found on reifier"

    def test_round_trip_serialize_parse(self) -> None:
        store = Store()
        add_annotation(store, S, P, OBJ, ANNOT_P, ANNOT_O)

        # Serialize and re-parse
        data = serialize_store(store)
        parsed = Store()
        for quad in oxi_parse(input=io.BytesIO(data), format=RdfFormat.TURTLE):
            parsed.add(quad)

        # Should have the same reified triple content after round-trip
        found = False
        for quad in parsed.quads_for_pattern(None, None, None, None):
            if isinstance(quad.object, Triple):
                inner = quad.object
                if inner.subject == S and inner.predicate == P and inner.object == OBJ:
                    found = True
        assert found, "Reified triple content not preserved after round-trip"


# ── add_annotations ─────────────────────────────────────────────────────────────


class TestAddAnnotations:
    def test_multiple_annotations(self) -> None:
        store = Store()
        annots = [
            (NamedNode("https://example.org/ann1"), Literal("val1")),
            (NamedNode("https://example.org/ann2"), Literal("val2")),
        ]
        add_annotations(store, S, P, OBJ, annots)

        # Check both annotations exist
        ann1_found = False
        ann2_found = False
        for quad in store.quads_for_pattern(None, None, None, None):
            if quad.predicate == NamedNode("https://example.org/ann1"):
                ann1_found = True
            if quad.predicate == NamedNode("https://example.org/ann2"):
                ann2_found = True
        assert ann1_found
        assert ann2_found


# ── Count Functions ─────────────────────────────────────────────────────────────


class TestCountFunctions:
    def test_count_quads(self) -> None:
        store = Store()
        add_triple(store, S, P, OBJ)
        add_triple(store, S, P, LITERAL_O)
        assert count_quads(store) == 2

    def test_count_quoted_triples(self) -> None:
        store = Store()
        add_triple(store, S, P, OBJ)
        add_annotation(store, S, P, OBJ, ANNOT_P, ANNOT_O)
        assert count_quoted_triples(store) == 1

    def test_count_named_nodes(self) -> None:
        store = Store()
        add_triple(store, S, P, OBJ)
        add_triple(
            store, NamedNode("https://example.org/other"), P, OBJ
        )
        # Named nodes: S, P, OBJ, other = 4
        assert count_named_nodes(store) == 4

    def test_count_functions_empty_store(self) -> None:
        store = Store()
        assert count_quads(store) == 0
        assert count_quoted_triples(store) == 0
        assert count_named_nodes(store) == 0


# ── open_store ──────────────────────────────────────────────────────────────────


class TestOpenStore:
    def test_memory_store_is_usable(self) -> None:
        with open_store("memory") as store:
            add_triple(store, S, P, OBJ)
            assert count_quads(store) == 1

    def test_invalid_backend_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported store backend"):
            with open_store("invalid"):
                pass  # pragma: no cover

    def test_disk_store_creates_and_cleans_up(self, tmp_path: Path) -> None:
        store_path = tmp_path / "rdf_store"
        with open_store("disk", path=store_path) as store:
            assert store_path.exists()
            add_triple(store, S, P, OBJ)
        # After context exit on success, directory should be cleaned up
        assert not store_path.exists()


# ── serialize_store ─────────────────────────────────────────────────────────────


class TestSerializeStore:
    def test_serialize_returns_bytes(self) -> None:
        store = Store()
        add_triple(store, S, P, OBJ)
        data = serialize_store(store)
        assert isinstance(data, bytes)
        assert len(data) > 0

    def test_serialize_empty_store(self) -> None:
        store = Store()
        data = serialize_store(store)
        assert isinstance(data, bytes)

    def test_reified_serialize_contains_reified_syntax(self) -> None:
        store = Store()
        add_annotation(store, S, P, OBJ, ANNOT_P, ANNOT_O)
        data = serialize_store(store)
        text = data.decode("utf-8")
        # The output should contain reified triple syntax
        assert "<<" in text or "reifies" in text.lower()
