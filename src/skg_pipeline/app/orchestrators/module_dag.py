"""Canonical Conditional DAG for SKG Pipeline execution ordering.

Formal model per PESSM-01:
    G = (M, E, Φ)  — Static DAG + dynamic activation layer
    I6: G is a Directed Acyclic Graph at all times.
    I8: Execution set is deterministic via topological sort.

References:
    - PESSM-01 §2  — Formal definitions (module set, dependency edges)
    - PESSM-01 §3  — Canonical dependency edges
    - PESSM-01 §4  — Topological resolution & cycle detection
"""

from collections import defaultdict, deque
from collections.abc import Callable

from skg_pipeline.contracts.models.enums import ModuleEnum, PaperStateEnum


def always_true(_job_config: dict) -> bool:
    """Default activation predicate — always activates the edge.

    Args:
        _job_config: Job configuration dict (unused).

    Returns:
        True unconditionally.
    """
    return True


# DAG_EDGES: list of (upstream, downstream, activation_predicate)
# Each edge means: upstream must complete before downstream can dispatch.
# Activation predicates are reserved for future conditional dispatch;
# all edges currently use always_true.
DAG_EDGES: list[tuple[ModuleEnum, ModuleEnum, Callable[[dict], bool]]] = [
    # Stage 1 → Stage 2
    (ModuleEnum.OPENREVIEW_COLLECTION, ModuleEnum.ARXIV_ENRICHMENT, always_true),
    (ModuleEnum.OPENREVIEW_COLLECTION, ModuleEnum.CSO_ENRICHMENT, always_true),
    # Stage 2 → Stage 3
    (ModuleEnum.ARXIV_ENRICHMENT, ModuleEnum.QUALITY_GATE, always_true),
    (ModuleEnum.CSO_ENRICHMENT, ModuleEnum.QUALITY_GATE, always_true),
    # Stage 3 → Stage 4
    (ModuleEnum.QUALITY_GATE, ModuleEnum.PDF_DOWNLOAD, always_true),
    # Stage 4 internal
    (ModuleEnum.PDF_DOWNLOAD, ModuleEnum.PDF_PARSING, always_true),
    # Stage 4 → Stage 5
    (ModuleEnum.PDF_PARSING, ModuleEnum.AFFILIATION_EXTRACTION, always_true),
    (ModuleEnum.PDF_PARSING, ModuleEnum.CITATION_EXTRACTION, always_true),
    (ModuleEnum.PDF_PARSING, ModuleEnum.ONTOLOGY_EXTRACTION, always_true),
    # Stage 5 internal
    (ModuleEnum.AFFILIATION_EXTRACTION, ModuleEnum.AFFILIATION_MATCHING, always_true),
    (ModuleEnum.CITATION_EXTRACTION, ModuleEnum.CITATION_MATCHING, always_true),
    # Stage 5 → Stage 6
    (ModuleEnum.AFFILIATION_MATCHING, ModuleEnum.RDF_CONVERTER, always_true),
    (ModuleEnum.CITATION_MATCHING, ModuleEnum.RDF_CONVERTER, always_true),
    (ModuleEnum.ONTOLOGY_EXTRACTION, ModuleEnum.RDF_CONVERTER, always_true),
    # Stage 6 — intra-stage
    (ModuleEnum.RDF_CONVERTER, ModuleEnum.GRAPHDB_LOADER, always_true),
]


class DAGValidationError(Exception):
    """Raised when DAG validation fails (cycle detected or unknown module)."""

    pass


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_all_modules() -> set[ModuleEnum]:
    """Collect all unique modules referenced in DAG_EDGES.

    Returns:
        Set of all ModuleEnum values appearing in either upstream or
        downstream position across all edges.
    """
    modules: set[ModuleEnum] = set()
    for u, v, _ in DAG_EDGES:
        modules.add(u)
        modules.add(v)
    return modules


def build_adjacency() -> dict[ModuleEnum, list[ModuleEnum]]:
    """Build adjacency list from DAG_EDGES.

    Returns:
        Dict mapping upstream module → list of direct downstream modules.
    """
    adj: dict[ModuleEnum, list[ModuleEnum]] = defaultdict(list)
    for u, v, _ in DAG_EDGES:
        adj[u].append(v)
    return adj


def build_reverse_adj() -> dict[ModuleEnum, list[ModuleEnum]]:
    """Build reverse adjacency list (downstream → upstream).

    Returns:
        Dict mapping downstream module → list of direct upstream modules.
    """
    radj: dict[ModuleEnum, list[ModuleEnum]] = defaultdict(list)
    for u, v, _ in DAG_EDGES:
        radj[v].append(u)
    return radj


def _topological_sort(
    nodes: set[ModuleEnum],
    adj: dict[ModuleEnum, list[ModuleEnum]],
) -> list[ModuleEnum]:
    """Perform topological sort on a subset of modules using Kahn's algorithm.

    Args:
        nodes: The set of modules to sort (must be non-empty).
        adj: Full adjacency list (may contain references to nodes outside
             the induced subgraph).

    Returns:
        List of ModuleEnum in valid topological order (upstream first).

    Raises:
        DAGValidationError: If the induced subgraph contains a cycle.
    """
    # Compute in-degrees within the induced subgraph only
    in_degree: dict[ModuleEnum, int] = {n: 0 for n in nodes}
    for u in nodes:
        for v in adj.get(u, []):
            if v in nodes:
                in_degree[v] = in_degree.get(v, 0) + 1

    queue: deque[ModuleEnum] = deque(
        n for n, deg in in_degree.items() if deg == 0
    )
    result: list[ModuleEnum] = []

    while queue:
        u = queue.popleft()
        result.append(u)
        for v in adj.get(u, []):
            if v in nodes:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    queue.append(v)

    if len(result) != len(nodes):
        unprocessed = {str(m) for m in nodes} - {str(m) for m in result}
        raise DAGValidationError(
            f"Cycle detected in DAG. Processed {len(result)}/{len(nodes)} nodes. "
            f"Remaining: {unprocessed}"
        )

    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_dag_acyclic() -> None:
    """Validate that DAG_EDGES forms a Directed Acyclic Graph.

    Uses Kahn's algorithm (BFS topological sort) on all modules in the DAG.
    Intended to be called at pipeline startup for fail-fast validation.

    Raises:
        DAGValidationError: If a cycle is detected.

    Invariant I6: G must be a DAG at all times.
    """
    all_modules = _get_all_modules()
    adj = build_adjacency()
    _topological_sort(all_modules, adj)


def get_execution_order(
    target_modules: list[ModuleEnum],
    completed: dict[str, object] | None = None,
) -> list[ModuleEnum]:
    """Return topologically sorted execution order for target modules.

    Includes all transitive upstream dependencies. Unknown modules (not
    referenced in any DAG edge) are included as-is with no upstream deps
    added — they participate in the execution plan as isolated singletons.

    Formal definition (PESSM-01 §4.1):
        get_execution_order(T) = topo_sort(T ∪ deps*(T))

    Args:
        target_modules: Modules to execute.
        completed: Optional dict of already-completed module names
            (reserved for future optimization; currently unused).

    Returns:
        List of ModuleEnum in topological order (upstream first).

    Raises:
        DAGValidationError: If DAG contains a cycle.
    """
    all_dag_modules = _get_all_modules()
    adj = build_adjacency()
    radj = build_reverse_adj()

    # Separate known (in DAG) and unknown (not in DAG) targets
    known_targets = [m for m in target_modules if m in all_dag_modules]
    unknown_targets = [m for m in target_modules if m not in all_dag_modules]

    # If no known targets, just return unknown ones (no DAG resolution needed)
    if not known_targets:
        return list(unknown_targets)

    # BFS backward through reverse adjacency to find ALL transitive upstream deps
    upstream_deps: set[ModuleEnum] = set()
    bfs_queue: deque[ModuleEnum] = deque(known_targets)
    while bfs_queue:
        m = bfs_queue.popleft()
        if m in upstream_deps:
            continue
        upstream_deps.add(m)
        for pred in radj.get(m, []):
            if pred not in upstream_deps:
                bfs_queue.append(pred)

    # Topological sort of the collected upstream dep set
    sorted_modules = _topological_sort(upstream_deps, adj)

    # Append unknown targets at the end (they have no registered deps)
    sorted_modules.extend(unknown_targets)

    return sorted_modules


def get_downstream(from_module: ModuleEnum) -> list[ModuleEnum]:
    """Return all transitive downstream modules of *from_module*.

    Used by reprocess_job for cascade invalidation. If the module is not
    found in any DAG edge, it is treated as an isolated node and returned
    as a single-element list.

    Formal definition (PESSM-01 §4.2):
        get_downstream(m) = topo_sort({m} ∪ {v | (m, v) ∈ E*})

    Args:
        from_module: Starting module for downstream traversal.

    Returns:
        List of ModuleEnum including *from_module* and all transitive
        downstream modules, in topological order.
    """
    all_dag_modules = _get_all_modules()

    # If module is unknown, return just itself as an isolated node
    if from_module not in all_dag_modules:
        return [from_module]

    adj = build_adjacency()

    # BFS forward through adjacency to find all transitive downstream modules
    downstream: set[ModuleEnum] = set()
    bfs_queue: deque[ModuleEnum] = deque([from_module])
    while bfs_queue:
        m = bfs_queue.popleft()
        if m in downstream:
            continue
        downstream.add(m)
        for successor in adj.get(m, []):
            if successor not in downstream:
                bfs_queue.append(successor)

    # Topological sort guarantees valid ordering
    return _topological_sort(downstream, adj)


# Stage metadata (PESSM-01 §5)
# Canonical location. module_registry.py re-exports these for backward compat.

MODULE_STAGE_MAP: dict[ModuleEnum, str] = {
    ModuleEnum.OPENREVIEW_COLLECTION: "Stage1",
    ModuleEnum.ARXIV_ENRICHMENT: "Stage2",
    ModuleEnum.CSO_ENRICHMENT: "Stage2",
    ModuleEnum.QUALITY_GATE: "Stage3",
    ModuleEnum.PDF_DOWNLOAD: "Stage4",
    ModuleEnum.PDF_PARSING: "Stage4",
    ModuleEnum.AFFILIATION_EXTRACTION: "Stage5",
    ModuleEnum.AFFILIATION_MATCHING: "Stage5",
    ModuleEnum.CITATION_EXTRACTION: "Stage5",
    ModuleEnum.CITATION_MATCHING: "Stage5",
    ModuleEnum.ONTOLOGY_EXTRACTION: "Stage5",
    ModuleEnum.RDF_CONVERTER: "Stage6",
    ModuleEnum.GRAPHDB_LOADER: "Stage6",
}

STAGE_TARGET_STATE_MAP: dict[str, PaperStateEnum] = {
    "Stage1": PaperStateEnum.METADATA_COLLECTED,
    "Stage2": PaperStateEnum.ENRICHED,
    "Stage3": PaperStateEnum.QUALITY_CHECKED,
    "Stage4": PaperStateEnum.ARTIFACTS_READY,
    "Stage5": PaperStateEnum.SEMANTICS_EXTRACTED,
    "Stage6": PaperStateEnum.GRAPH_LOADED,
}
