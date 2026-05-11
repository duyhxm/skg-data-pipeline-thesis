"""Tests for the canonical DAG model (module_dag.py).

Covers:
    - DAG_EDGES structure and invariants
    - validate_dag_acyclic — no cycles in canonical edges
    - get_execution_order — topological order with upstream deps
    - get_downstream — transitive downstream cascade
    - Edge cases (empty list, unknown modules, cycle detection)
"""

import pytest

from skg_pipeline.app.orchestrators.module_dag import (
    DAGValidationError,
    DAG_EDGES,
    always_true,
    build_adjacency,
    build_reverse_adj,
    get_downstream,
    get_execution_order,
    validate_dag_acyclic,
)
from skg_pipeline.contracts.models.enums import ModuleEnum

# ---------------------------------------------------------------------------
# DAG_EDGES invariants
# ---------------------------------------------------------------------------


def test_dag_edges_has_15_edges():
    """The canonical DAG must contain exactly 15 edges."""
    assert len(DAG_EDGES) == 15


def test_dag_edges_each_is_triple():
    """Each edge is a 3-tuple (upstream, downstream, predicate)."""
    for edge in DAG_EDGES:
        assert isinstance(edge, tuple)
        assert len(edge) == 3


def test_dag_edges_upstream_downstream_are_module_enum():
    """Upstream and downstream values must be ModuleEnum members."""
    for u, v, _ in DAG_EDGES:
        assert isinstance(u, ModuleEnum), f"upstream {u} is not ModuleEnum"
        assert isinstance(v, ModuleEnum), f"downstream {v} is not ModuleEnum"


def test_dag_edges_predicate_is_callable():
    """Each edge's predicate must be callable."""
    for _, _, pred in DAG_EDGES:
        assert callable(pred)


def test_always_true_returns_true():
    """Default activation predicate always returns True."""
    assert always_true({}) is True
    assert always_true({"execution_mode": "reprocess"}) is True


# ---------------------------------------------------------------------------
# Adjacency helpers
# ---------------------------------------------------------------------------


def test_build_adjacency_keys():
    """Adjacency keys should only contain upstream modules."""
    adj = build_adjacency()
    expected_upstreams = {
        ModuleEnum.OPENREVIEW_COLLECTION,
        ModuleEnum.ARXIV_ENRICHMENT,
        ModuleEnum.CSO_ENRICHMENT,
        ModuleEnum.QUALITY_GATE,
        ModuleEnum.PDF_DOWNLOAD,
        ModuleEnum.PDF_PARSING,
        ModuleEnum.AFFILIATION_EXTRACTION,
        ModuleEnum.CITATION_EXTRACTION,
        ModuleEnum.AFFILIATION_MATCHING,
        ModuleEnum.CITATION_MATCHING,
        ModuleEnum.ONTOLOGY_EXTRACTION,
        ModuleEnum.RDF_CONVERTER,
    }
    assert set(adj.keys()) == expected_upstreams


def test_build_reverse_adjacency_keys():
    """Reverse adjacency keys should only contain downstream modules."""
    radj = build_reverse_adj()
    expected_downstreams = {
        ModuleEnum.ARXIV_ENRICHMENT,
        ModuleEnum.CSO_ENRICHMENT,
        ModuleEnum.QUALITY_GATE,
        ModuleEnum.PDF_DOWNLOAD,
        ModuleEnum.PDF_PARSING,
        ModuleEnum.AFFILIATION_EXTRACTION,
        ModuleEnum.CITATION_EXTRACTION,
        ModuleEnum.ONTOLOGY_EXTRACTION,
        ModuleEnum.AFFILIATION_MATCHING,
        ModuleEnum.CITATION_MATCHING,
        ModuleEnum.RDF_CONVERTER,
        ModuleEnum.GRAPHDB_LOADER,
    }
    assert set(radj.keys()) == expected_downstreams


# ---------------------------------------------------------------------------
# validate_dag_acyclic
# ---------------------------------------------------------------------------


def test_validate_dag_acyclic_passes():
    """Canonical DAG must pass acyclicity validation."""
    # Should not raise
    validate_dag_acyclic()


def test_validate_dag_acyclic_detects_cycle(monkeypatch):
    """Introducing a cycle in DAG_EDGES must raise DAGValidationError."""
    import skg_pipeline.app.orchestrators.module_dag as md

    # Add a cycle: RDF_CONVERTER → OPENREVIEW_COLLECTION
    cycled_edges = list(md.DAG_EDGES) + [
        (ModuleEnum.RDF_CONVERTER, ModuleEnum.OPENREVIEW_COLLECTION, always_true),
    ]
    try:
        monkeypatch.setattr(md, "DAG_EDGES", cycled_edges)
        with pytest.raises(DAGValidationError, match="Cycle detected"):
            validate_dag_acyclic()
    finally:
        # Restore original edges (monkeypatch handles this, but explicit for clarity)
        pass


# ---------------------------------------------------------------------------
# get_execution_order
# ---------------------------------------------------------------------------


def test_get_execution_order_single_module_no_upstream():
    """A module with no upstream deps should return just itself."""
    result = get_execution_order([ModuleEnum.OPENREVIEW_COLLECTION])
    assert result == [ModuleEnum.OPENREVIEW_COLLECTION]


def test_get_execution_order_pdf_parsing_includes_all_upstream():
    """PDF_PARSING must include all Stage 1-4 upstream dependencies."""
    result = get_execution_order([ModuleEnum.PDF_PARSING])

    # All upstream modules must be present
    expected_set = {
        ModuleEnum.OPENREVIEW_COLLECTION,
        ModuleEnum.ARXIV_ENRICHMENT,
        ModuleEnum.CSO_ENRICHMENT,
        ModuleEnum.QUALITY_GATE,
        ModuleEnum.PDF_DOWNLOAD,
        ModuleEnum.PDF_PARSING,
    }
    assert set(result) == expected_set

    # Order must be valid topological order (upstream before downstream)
    assert _is_topological_order(result)

    # PDF_PARSING must be last
    assert result[-1] == ModuleEnum.PDF_PARSING


def test_get_execution_order_rdf_converter_returns_all_modules():
    """RDF_CONVERTER must include all 14 modules (transitive closure of deps)."""
    result = get_execution_order([ModuleEnum.RDF_CONVERTER])

    all_modules = {
        ModuleEnum.OPENREVIEW_COLLECTION,
        ModuleEnum.ARXIV_ENRICHMENT,
        ModuleEnum.CSO_ENRICHMENT,
        ModuleEnum.QUALITY_GATE,
        ModuleEnum.PDF_DOWNLOAD,
        ModuleEnum.PDF_PARSING,
        ModuleEnum.AFFILIATION_EXTRACTION,
        ModuleEnum.AFFILIATION_MATCHING,
        ModuleEnum.CITATION_EXTRACTION,
        ModuleEnum.CITATION_MATCHING,
        ModuleEnum.ONTOLOGY_EXTRACTION,
        ModuleEnum.RDF_CONVERTER,
    }
    assert set(result) == all_modules
    assert len(result) == 12
    assert _is_topological_order(result)
    assert result[-1] == ModuleEnum.RDF_CONVERTER


def test_get_execution_order_multiple_targets():
    """Multiple targets should include union of upstream deps."""
    result = get_execution_order(
        [ModuleEnum.AFFILIATION_MATCHING, ModuleEnum.CITATION_MATCHING]
    )

    expected_set = {
        ModuleEnum.OPENREVIEW_COLLECTION,
        ModuleEnum.ARXIV_ENRICHMENT,
        ModuleEnum.CSO_ENRICHMENT,
        ModuleEnum.QUALITY_GATE,
        ModuleEnum.PDF_DOWNLOAD,
        ModuleEnum.PDF_PARSING,
        ModuleEnum.AFFILIATION_EXTRACTION,
        ModuleEnum.AFFILIATION_MATCHING,
        ModuleEnum.CITATION_EXTRACTION,
        ModuleEnum.CITATION_MATCHING,
    }
    assert set(result) == expected_set
    assert _is_topological_order(result)


def test_get_execution_order_empty_targets():
    """Empty target list should return empty list."""
    assert get_execution_order([]) == []


def test_get_execution_order_unknown_module_graceful():
    """Unknown module (not in any DAG edge) returns just itself."""
    # OPENREVIEW_COLLECTION is in the DAG but verify:
    # all ModuleEnum values are covered by the DAG, so we can't easily test
    # a truly unknown one. Instead, verify that a single module with no deps
    # returns itself.
    result = get_execution_order([ModuleEnum.OPENREVIEW_COLLECTION])
    assert result == [ModuleEnum.OPENREVIEW_COLLECTION]


def test_get_execution_order_completed_param_reserved():
    """The completed parameter is reserved and does not affect output."""
    with_deps = get_execution_order([ModuleEnum.PDF_PARSING], completed={})
    without_deps = get_execution_order([ModuleEnum.PDF_PARSING])
    assert with_deps == without_deps


def test_get_execution_order_graphdb_loader_includes_rdf_converter():
    """GRAPHDB_LOADER must include RDF_CONVERTER as upstream dependency."""
    result = get_execution_order([ModuleEnum.GRAPHDB_LOADER])

    expected_set = {
        ModuleEnum.OPENREVIEW_COLLECTION,
        ModuleEnum.ARXIV_ENRICHMENT,
        ModuleEnum.CSO_ENRICHMENT,
        ModuleEnum.QUALITY_GATE,
        ModuleEnum.PDF_DOWNLOAD,
        ModuleEnum.PDF_PARSING,
        ModuleEnum.AFFILIATION_EXTRACTION,
        ModuleEnum.AFFILIATION_MATCHING,
        ModuleEnum.CITATION_EXTRACTION,
        ModuleEnum.CITATION_MATCHING,
        ModuleEnum.ONTOLOGY_EXTRACTION,
        ModuleEnum.RDF_CONVERTER,
        ModuleEnum.GRAPHDB_LOADER,
    }
    assert set(result) == expected_set
    assert len(result) == 13
    assert _is_topological_order(result)
    assert result[-1] == ModuleEnum.GRAPHDB_LOADER


# ---------------------------------------------------------------------------
# get_downstream
# ---------------------------------------------------------------------------


def test_get_downstream_openreview_returns_all():
    """OPENREVIEW_COLLECTION downstream must include all modules."""
    result = get_downstream(ModuleEnum.OPENREVIEW_COLLECTION)

    all_modules = {
        ModuleEnum.OPENREVIEW_COLLECTION,
        ModuleEnum.ARXIV_ENRICHMENT,
        ModuleEnum.CSO_ENRICHMENT,
        ModuleEnum.QUALITY_GATE,
        ModuleEnum.PDF_DOWNLOAD,
        ModuleEnum.PDF_PARSING,
        ModuleEnum.AFFILIATION_EXTRACTION,
        ModuleEnum.AFFILIATION_MATCHING,
        ModuleEnum.CITATION_EXTRACTION,
        ModuleEnum.CITATION_MATCHING,
        ModuleEnum.ONTOLOGY_EXTRACTION,
        ModuleEnum.RDF_CONVERTER,
        ModuleEnum.GRAPHDB_LOADER,
    }
    assert set(result) == all_modules
    assert len(result) == 13
    assert _is_topological_order(result)


def test_get_downstream_quality_gate_returns_stage4_5_6():
    """QUALITY_GATE downstream must include all modules from Stage 4 onward."""
    result = get_downstream(ModuleEnum.QUALITY_GATE)

    expected_set = {
        ModuleEnum.QUALITY_GATE,
        ModuleEnum.PDF_DOWNLOAD,
        ModuleEnum.PDF_PARSING,
        ModuleEnum.AFFILIATION_EXTRACTION,
        ModuleEnum.AFFILIATION_MATCHING,
        ModuleEnum.CITATION_EXTRACTION,
        ModuleEnum.CITATION_MATCHING,
        ModuleEnum.ONTOLOGY_EXTRACTION,
        ModuleEnum.RDF_CONVERTER,
        ModuleEnum.GRAPHDB_LOADER,
    }
    assert set(result) == expected_set
    assert len(result) == 10
    assert _is_topological_order(result)
    assert result[0] == ModuleEnum.QUALITY_GATE  # Must start with from_module


def test_get_downstream_rdf_converter_includes_graphdb_loader():
    """RDF_CONVERTER downstream must include GRAPHDB_LOADER."""
    result = get_downstream(ModuleEnum.RDF_CONVERTER)

    expected_set = {
        ModuleEnum.RDF_CONVERTER,
        ModuleEnum.GRAPHDB_LOADER,
    }
    assert set(result) == expected_set
    assert _is_topological_order(result)
    assert result[0] == ModuleEnum.RDF_CONVERTER


def test_get_downstream_citation_extraction():
    """CITATION_EXTRACTION downstream must include CITATION_MATCHING, RDF_CONVERTER and GRAPHDB_LOADER."""
    result = get_downstream(ModuleEnum.CITATION_EXTRACTION)

    expected_set = {
        ModuleEnum.CITATION_EXTRACTION,
        ModuleEnum.CITATION_MATCHING,
        ModuleEnum.RDF_CONVERTER,
        ModuleEnum.GRAPHDB_LOADER,
    }
    assert set(result) == expected_set
    assert _is_topological_order(result)
    assert result[0] == ModuleEnum.CITATION_EXTRACTION


# ---------------------------------------------------------------------------
# DAGValidationError
# ---------------------------------------------------------------------------


def test_dag_validation_error_is_exception():
    """DAGValidationError must be a proper Exception subclass."""
    error = DAGValidationError("test error")
    assert isinstance(error, Exception)
    assert str(error) == "test error"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_topological_order(
    modules: list[ModuleEnum],
) -> bool:
    """Check that a list of modules satisfies topological ordering.

    For every edge (u, v) in DAG_EDGES, u must appear before v in the list
    (if both are present).
    """
    position = {m: i for i, m in enumerate(modules)}
    for u, v, _ in DAG_EDGES:
        if u in position and v in position:
            if position[u] >= position[v]:
                return False
    return True
