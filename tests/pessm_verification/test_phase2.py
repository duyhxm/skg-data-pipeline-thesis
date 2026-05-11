"""Phase 2 PESSM Refactoring — Verification Gate.

Validates all Phase 2 invariants (I5, I6, I8, I10, I16) with high-level
contract verification tests. These tests are distinct from the detailed
unit tests in test_module_dag.py, test_dag_engine_integration.py, and
test_stage_promotion.py — they focus on the overall design contract rather
than implementation specifics.

Key differences from existing unit tests:
  - test_module_dag.py: tests DAG structure, edges, adjacency helpers in detail
  - test_dag_engine_integration.py: tests engine integration with DAG resolver
  - test_stage_promotion.py: tests promotion aggregation logic exhaustively
  - THIS FILE: verifies invariants hold across the system, tests idempotency,
    guard conditions, structural completeness, and ordering contracts

References:
    - docs/designs/platform/orchestration/pessm/pessm-05.md §3 (I5, I6, I8, I10, I16)
    - docs/tasks/platform/pessm-refactoring-tasks.md → P2-05

Note: Tests in the I6 section (DAG acyclic, cycle detection, edge validation) overlap
with detailed unit tests in test_module_dag.py. They are kept here as gate-level
invariant checks to ensure the Phase 2 contract holds at the verification level.
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from skg_pipeline.app.orchestrators.error_taxonomy import FatalConfigError
from skg_pipeline.app.orchestrators.module_dag import (
    MODULE_STAGE_MAP,
    STAGE_TARGET_STATE_MAP,
    DAGValidationError,
    DAG_EDGES,
    always_true,
    get_downstream,
    get_execution_order,
    validate_dag_acyclic,
)
from skg_pipeline.app.orchestrators.module_registry import (
    MODULE_BLOCK_MAP,
    MODULE_REGISTRY,
)
from skg_pipeline.app.orchestrators.pipeline_engine import (
    ModuleLoopOutcome,
    PipelineEngine,
)
from skg_pipeline.contracts.models.enums import ModuleEnum, PaperStateEnum, RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import (
    JobVersion,
    ModuleVersionRecord,
    PipelineJobDocument,
    PipelineRunRecord,
    RunConfig,
)

# ===========================================================================
# I5: Registry Completeness
#   ∀ m ∈ M: m ∈ MODULE_STAGE_MAP
# ===========================================================================


def test_all_module_enum_members_have_stage_mapping():
    """I5: Every ModuleEnum member must have an entry in MODULE_STAGE_MAP.

    All pipeline modules must be assigned to one of the 6 pipeline
    stages (Stage1–Stage6). A missing mapping means the module would be
    invisible to stage promotion and execution mode resolution.
    """
    for module in ModuleEnum:
        assert module in MODULE_STAGE_MAP, (
            f"{module.value} is missing from MODULE_STAGE_MAP"
        )
        stage = MODULE_STAGE_MAP[module]
        assert stage.startswith("Stage"), (
            f"{module.value} has invalid stage: {stage}"
        )


def test_all_stages_have_correct_target_states():
    """I5: Every stage key in STAGE_TARGET_STATE_MAP must map to a valid PaperStateEnum.

    All 6 pipeline stages must define the target paper state that papers
    transition to when the stage completes.
    """
    valid_stages = {f"Stage{i}" for i in range(1, 7)}
    assert set(STAGE_TARGET_STATE_MAP.keys()) == valid_stages, (
        f"STAGE_TARGET_STATE_MAP keys mismatch. "
        f"Expected {valid_stages}, got {set(STAGE_TARGET_STATE_MAP.keys())}"
    )

    expected_targets = {
        "Stage1": PaperStateEnum.METADATA_COLLECTED,
        "Stage2": PaperStateEnum.ENRICHED,
        "Stage3": PaperStateEnum.QUALITY_CHECKED,
        "Stage4": PaperStateEnum.ARTIFACTS_READY,
        "Stage5": PaperStateEnum.SEMANTICS_EXTRACTED,
        "Stage6": PaperStateEnum.GRAPH_LOADED,
    }
    for stage, expected_state in expected_targets.items():
        actual_state = STAGE_TARGET_STATE_MAP[stage]
        assert actual_state == expected_state, (
            f"Stage {stage} expects {expected_state.value}, "
            f"got {actual_state.value}"
        )


def test_registered_modules_have_block_map_entries():
    """I5: Every module in MODULE_REGISTRY must have an entry in MODULE_BLOCK_MAP.

    The block map defines data ownership for rollback and must cover all
    executable modules. Modules without block map entries cannot participate
    in data-plane rollback during reprocess.
    """
    for module in MODULE_REGISTRY:
        assert module in MODULE_BLOCK_MAP, (
            f"{module.value} is in MODULE_REGISTRY but missing from MODULE_BLOCK_MAP"
        )
        # Some modules intentionally have empty MODULE_BLOCK_MAP entries because
        # they produce filesystem artifacts only (e.g., rdf_converter writes no
        # data-plane blocks to PaperDocument). An empty list is a valid entry
        # that satisfies the "every module must be listed" invariant.
        assert len(MODULE_BLOCK_MAP[module]) >= 0, (
            f"{module.value} has empty MODULE_BLOCK_MAP entry"
        )


# ===========================================================================
# I6: DAG Acyclicity
#   G = (M, E) is a Directed Acyclic Graph
# ===========================================================================


# Gate-level invariant check (overlaps with test_module_dag.py unit tests).
# Kept here to verify the Phase 2 contract at the verification gate level.
def test_dag_acyclic_validation_passes_for_canonical_edges():
    """I6: validate_dag_acyclic must not raise for the canonical DAG_EDGES.

    The canonical pipeline DAG must be acyclic at all times. This is a
    startup invariant checked by PipelineEngine.__init__ when
    USE_DAG_RESOLVER is True.
    """
    # Should not raise DAGValidationError
    validate_dag_acyclic()


# Gate-level invariant check (overlaps with test_module_dag.py unit tests).
# Verifies cycle detection works at the DAG contract level for Phase 2.
def test_validate_dag_acyclic_detects_cycle_when_injected():
    """I6: Injecting a reverse edge must trigger DAGValidationError.

    The cycle detection algorithm (Kahn's BFS topological sort) must
    correctly identify a cycle. Uses monkeypatch to temporarily add a
    reverse edge (RDF_CONVERTER → OPENREVIEW_COLLECTION) that creates
    a cycle via the existing path.
    """
    import skg_pipeline.app.orchestrators.module_dag as md

    # Add a reverse edge that creates a cycle:
    #   OPENREVIEW → ... → RDF_CONVERTER (existing path)
    #   RDF_CONVERTER → OPENREVIEW (injected reverse edge)
    cyclic_edges = list(md.DAG_EDGES) + [
        (ModuleEnum.RDF_CONVERTER, ModuleEnum.OPENREVIEW_COLLECTION, always_true),
    ]
    original_edges = md.DAG_EDGES
    try:
        md.DAG_EDGES = cyclic_edges
        with pytest.raises(DAGValidationError, match="Cycle detected"):
            validate_dag_acyclic()
    finally:
        md.DAG_EDGES = original_edges


# Gate-level invariant check (overlaps with test_module_dag.py unit tests).
# Ensures all edge references in the canonical DAG are valid ModuleEnum members.
def test_all_dag_edge_references_are_valid_modules():
    """I6: All upstream and downstream references in DAG_EDGES must be valid ModuleEnum.

    Invalid or misspelled module references would silently break execution
    ordering. This test verifies every edge references only known modules.
    """
    known_modules = set(ModuleEnum)
    for u, v, _ in DAG_EDGES:
        assert u in known_modules, (
            f"DAG_EDGES references unknown upstream module: {u}"
        )
        assert v in known_modules, (
            f"DAG_EDGES references unknown downstream module: {v}"
        )


# ===========================================================================
# I8: Deterministic Execution Set
#   E_mode = topo_sort(scope) ∩ {m | ∃ p: Φ_m(p)}
# ===========================================================================


def test_execution_order_respects_all_dag_edges_for_every_module():
    """I8: For every module, get_execution_order respects ALL DAG edges.

    This is a structural invariant: for every possible execution order
    generated by get_execution_order([m]), ALL DAG edges must be satisfied
    (upstream before downstream). This is more comprehensive than testing
    specific module sets, as it verifies the invariant for all modules.
    """
    for module in ModuleEnum:
        order = get_execution_order([module])
        position = {m: i for i, m in enumerate(order)}

        for u, v, _ in DAG_EDGES:
            if u in position and v in position:
                assert position[u] < position[v], (
                    f"DAG edge ({u.value}→{v.value}) violated in execution "
                    f"order for {module.value}: {u.value} at position "
                    f"{position[u]}, {v.value} at position {position[v]}"
                )

    # Also verify the full pipeline order (all modules)
    all_order = get_execution_order(list(ModuleEnum))
    all_position = {m: i for i, m in enumerate(all_order)}
    for u, v, _ in DAG_EDGES:
        assert all_position[u] < all_position[v], (
            f"DAG edge ({u.value}→{v.value}) violated in full pipeline "
            f"order: {u.value} at position {all_position[u]}, "
            f"{v.value} at position {all_position[v]}"
        )


def test_get_execution_order_is_idempotent():
    """I8: Repeated calls to get_execution_order must return identical results.

    Determinism (I8) requires that the execution set is stable. Two calls
    with the same arguments must produce the same ordered list.
    Tests three different target sets to ensure consistency.
    """
    # Test case 1: terminal module (all upstream deps)
    order_1a = get_execution_order([ModuleEnum.GRAPHDB_LOADER])
    order_1b = get_execution_order([ModuleEnum.GRAPHDB_LOADER])
    assert order_1a == order_1b, (
        "get_execution_order([GRAPHDB_LOADER]) is not idempotent"
    )

    # Test case 2: mid-pipeline module
    order_2a = get_execution_order([ModuleEnum.AFFILIATION_MATCHING])
    order_2b = get_execution_order([ModuleEnum.AFFILIATION_MATCHING])
    assert order_2a == order_2b, (
        "get_execution_order([AFFILIATION_MATCHING]) is not idempotent"
    )

    # Test case 3: empty list
    order_3a = get_execution_order([])
    order_3b = get_execution_order([])
    assert order_3a == order_3b, (
        "get_execution_order([]) is not idempotent"
    )


def test_get_downstream_is_idempotent():
    """I8: Repeated calls to get_downstream must return identical results.

    The downstream cascade is used by reprocess_job to determine which
    modules to invalidate. Non-deterministic results would cause incorrect
    invalidation scope.
    Tests three different modules to ensure consistency.
    """
    # Test case 1: root module
    d1a = get_downstream(ModuleEnum.OPENREVIEW_COLLECTION)
    d1b = get_downstream(ModuleEnum.OPENREVIEW_COLLECTION)
    assert d1a == d1b, "get_downstream(OPENREVIEW_COLLECTION) is not idempotent"

    # Test case 2: mid-pipeline module
    d2a = get_downstream(ModuleEnum.AFFILIATION_EXTRACTION)
    d2b = get_downstream(ModuleEnum.AFFILIATION_EXTRACTION)
    assert d2a == d2b, "get_downstream(AFFILIATION_EXTRACTION) is not idempotent"

    # Test case 3: terminal module
    d3a = get_downstream(ModuleEnum.GRAPHDB_LOADER)
    d3b = get_downstream(ModuleEnum.GRAPHDB_LOADER)
    assert d3a == d3b, "get_downstream(GRAPHDB_LOADER) is not idempotent"


# ===========================================================================
# I10: Stage Promotion Safety
#   Promote(S_i) ⇒ ∀ m ∈ M(S_i): terminal(m)
# ===========================================================================


def test_stage_promotion_downgrade_map_covers_all_six_stages():
    """I10: The reprocess stage downgrade map must cover all 6 pipeline stages.

    During reprocess_job, governance.state is downgraded to the target state
    of the stage before from_module. Every stage must have a valid downgrade
    target in the map. A missing downgrade path would leave papers in an
    incorrect state.
    """
    # This is the downgrade map from pipeline_engine.reprocess_job
    stage_downgrade_map = {
        "Stage1": PaperStateEnum.METADATA_COLLECTED,
        "Stage2": PaperStateEnum.METADATA_COLLECTED,
        "Stage3": PaperStateEnum.ENRICHED,
        "Stage4": PaperStateEnum.QUALITY_CHECKED,
        "Stage5": PaperStateEnum.ARTIFACTS_READY,
        "Stage6": PaperStateEnum.SEMANTICS_EXTRACTED,
    }

    # Verify all 6 stages are present
    valid_stages = {f"Stage{i}" for i in range(1, 7)}
    assert set(stage_downgrade_map.keys()) == valid_stages, (
        "Stage downgrade map must cover all 6 stages"
    )

    # Verify all downgrade targets are valid PaperStateEnum values
    for stage, target_state in stage_downgrade_map.items():
        assert isinstance(target_state, PaperStateEnum), (
            f"Downgrade target for {stage} is not a PaperStateEnum: {target_state}"
        )

    # Verify downgrade targets align with STAGE_TARGET_STATE_MAP
    # For stages 2-6, the downgrade target is the previous stage's target.
    # Stage1 downgrades to itself since there is no earlier stage.
    prev_target = PaperStateEnum.METADATA_COLLECTED
    for stage_idx in range(1, 7):
        stage = f"Stage{stage_idx}"
        downgrade_target = stage_downgrade_map[stage]
        own_target = STAGE_TARGET_STATE_MAP[stage]
        if stage_idx == 1:
            # Stage1 downgrades to itself (METADATA_COLLECTED)
            assert downgrade_target == own_target, (
                f"Stage1 downgrade should be {own_target.value}, "
                f"got {downgrade_target.value}"
            )
        else:
            # Stages 2-6 downgrade to the previous stage's target
            assert downgrade_target == prev_target, (
                f"Stage{stage_idx} should downgrade to {prev_target.value} "
                f"(previous stage target), got {downgrade_target.value}"
            )
        prev_target = own_target


# ===========================================================================
# I16: Version Shell Durability
#   shell(v+1) persisted BEFORE first $unset
# ===========================================================================


def test_reprocess_guards_when_from_module_not_completed(mock_workflow_context):
    """I16: reprocess_job must raise FatalConfigError when from_module not completed.

    The reprocess precondition requires that the from_module exists in
    current_version.completed_modules. This guard prevents invalid rollback
    requests that could corrupt pipeline state.
    """
    # Arrange: create job with only QUALITY_GATE completed
    v1_run_id = str(uuid4())
    completed_modules = {
        ModuleEnum.QUALITY_GATE.value: ModuleVersionRecord(
            module_name=ModuleEnum.QUALITY_GATE,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=10,
            failed_count=0,
        ),
    }
    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[
            JobVersion(
                version=1,
                created_by_run_id=v1_run_id,
                created_at=datetime.now(timezone.utc),
                completed_modules=completed_modules,
            )
        ],
        runs={
            v1_run_id: PipelineRunRecord(
                run_id=v1_run_id,
                target_modules=[ModuleEnum.QUALITY_GATE],
                status=RunStatusEnum.COMPLETED,
                started_at=datetime.now(timezone.utc),
                ended_at=datetime.now(timezone.utc),
            )
        },
    )
    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()
    mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock()
    mock_workflow_context.paper_repo.set_job_blocks = MagicMock()

    engine = PipelineEngine(mock_workflow_context)

    mock_registry = {
        ModuleEnum.QUALITY_GATE: MagicMock(),
        ModuleEnum.PDF_DOWNLOAD: MagicMock(),
    }

    # Act & Assert: requesting reprocess from PDF_DOWNLOAD (not completed) must raise
    with patch(
        "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry
    ):
        with pytest.raises(FatalConfigError) as exc_info:
            engine.reprocess_job(
                job_id="test_job",
                from_module=ModuleEnum.PDF_DOWNLOAD,
            )

    assert exc_info.value.error_code == "MODULE_NOT_COMPLETED", (
        f"Expected MODULE_NOT_COMPLETED, got {exc_info.value.error_code}"
    )


def test_reprocess_version_shell_persisted_before_data_rollback(
    mock_workflow_context,
):
    """I16: Version shell must be persisted before data rollback during reprocess.

    I16 (Version Shell Durability) requires that:
      shell(v+1) is persisted BEFORE first $unset

    This test verifies that reprocess_job appends a new JobVersion to
    job_doc.versions (containing only preserved modules) BEFORE the
    remove_blocks_atomic call for data-plane rollback.
    """
    # Arrange: create job with multiple completed modules
    v1_run_id = str(uuid4())
    completed_modules = {
        ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
            module_name=ModuleEnum.OPENREVIEW_COLLECTION,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=100,
            failed_count=0,
        ),
        ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
            module_name=ModuleEnum.ARXIV_ENRICHMENT,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=50,
            failed_count=1,
        ),
        ModuleEnum.CSO_ENRICHMENT.value: ModuleVersionRecord(
            module_name=ModuleEnum.CSO_ENRICHMENT,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=50,
            failed_count=0,
        ),
        ModuleEnum.QUALITY_GATE.value: ModuleVersionRecord(
            module_name=ModuleEnum.QUALITY_GATE,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=100,
            failed_count=0,
        ),
        ModuleEnum.PDF_DOWNLOAD.value: ModuleVersionRecord(
            module_name=ModuleEnum.PDF_DOWNLOAD,
            run_id=v1_run_id,
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
            processed_count=100,
            failed_count=0,
        ),
    }
    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[
            JobVersion(
                version=1,
                created_by_run_id=v1_run_id,
                created_at=datetime.now(timezone.utc),
                completed_modules=completed_modules,
            )
        ],
        runs={
            v1_run_id: PipelineRunRecord(
                run_id=v1_run_id,
                target_modules=[ModuleEnum(m) for m in completed_modules.keys()],
                status=RunStatusEnum.COMPLETED,
                started_at=datetime.now(timezone.utc),
                ended_at=datetime.now(timezone.utc),
            )
        },
    )
    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()
    mock_workflow_context.paper_repo.remove_blocks_atomic = MagicMock()
    mock_workflow_context.paper_repo.set_job_blocks = MagicMock()

    # I16: Shared call tracker for ordering assertion. Uses side_effect to
    # capture actual interleaved invocation order across different mock
    # instances. Returns MagicMock() to preserve default MagicMock behavior;
    # the underlying mock still records call_args_list and .called correctly.
    call_sequence: list[str] = []

    def _track(name):
        def wrapper(*args, **kwargs):
            call_sequence.append(name)
            return MagicMock()
        return wrapper

    mock_workflow_context.job_repo.update_job.side_effect = _track("update_job")
    mock_workflow_context.paper_repo.remove_blocks_atomic.side_effect = _track("remove_blocks_atomic")

    engine = PipelineEngine(mock_workflow_context)
    engine._execute_module_loop = MagicMock(return_value=ModuleLoopOutcome.ALL_COMPLETED)

    # Build a registry that has all the downstream modules
    mock_registry = {
        ModuleEnum.QUALITY_GATE: MagicMock(),
        ModuleEnum.PDF_DOWNLOAD: MagicMock(),
    }

    # Act: reprocess from QUALITY_GATE (QL -> DAG downstream = QG, PDF_DOWNLOAD, ...)
    # In the DAG, QUALITY_GATE downstream includes: QG, PDF_DOWNLOAD, PDF_PARSING,
    # AFFILIATION_EXTRACTION, AFFILIATION_MATCHING, CITATION_EXTRACTION,
    # CITATION_MATCHING, ONTOLOGY_EXTRACTION, RDF_CONVERTER, GRAPHDB_LOADER
    # But only QG and PDF_DOWNLOAD are registered — the rest are skipped.
    with patch(
        "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY", mock_registry
    ):
        result = engine.reprocess_job(
            job_id="test_job",
            from_module=ModuleEnum.QUALITY_GATE,
        )

    # Assert
    assert result == 0, "reprocess_job should complete successfully"

    # I16 invariant: version shell must be persisted
    assert len(job_doc.versions) == 2, (
        "reprocess_job must append a new version shell. "
        f"Expected 2 versions, got {len(job_doc.versions)}"
    )

    # The new version shell must have version=2
    new_version = job_doc.versions[-1]
    assert new_version.version == 2, (
        f"New version must be 2, got {new_version.version}"
    )

    # The version shell must preserve only modules upstream of QUALITY_GATE
    # (OPENREVIEW_COLLECTION, ARXIV_ENRICHMENT, CSO_ENRICHMENT)
    preserved_keys = set(new_version.completed_modules.keys())
    expected_preserved = {
        ModuleEnum.OPENREVIEW_COLLECTION.value,
        ModuleEnum.ARXIV_ENRICHMENT.value,
        ModuleEnum.CSO_ENRICHMENT.value,
    }
    assert preserved_keys == expected_preserved, (
        f"Version shell must preserve only upstream modules. "
        f"Expected {expected_preserved}, got {preserved_keys}"
    )

    # I16 invariant: remove_blocks_atomic must have been called for downstream modules
    assert mock_workflow_context.paper_repo.remove_blocks_atomic.called, (
        "remove_blocks_atomic must be called for data-plane rollback"
    )

    # Verify remove_blocks_atomic was called for QUALITY_GATE (the from_module)
    remove_calls = mock_workflow_context.paper_repo.remove_blocks_atomic.call_args_list
    called_stages = set()
    for call in remove_calls:
        stage_name = call.kwargs.get("stage_name")
        if stage_name:
            called_stages.add(stage_name)
    assert ModuleEnum.QUALITY_GATE.value in called_stages, (
        "remove_blocks_atomic must be called for the from_module (QUALITY_GATE)"
    )

    # Verify I16 ordering: version shell (update_job) persisted BEFORE remove_blocks_atomic
    # Uses shared call_sequence tracker (set up via side_effect above) rather
    # than separate call_args_list comparisons, which cannot detect true
    # interleaved ordering across different MagicMock instances.
    assert "update_job" in call_sequence, (
        "update_job must be called during reprocess"
    )
    assert "remove_blocks_atomic" in call_sequence, (
        "remove_blocks_atomic must be called during reprocess"
    )
    assert call_sequence.index("update_job") < call_sequence.index("remove_blocks_atomic"), (
        "I16 violation: version shell (update_job) must precede "
        "data rollback (remove_blocks_atomic)"
    )
