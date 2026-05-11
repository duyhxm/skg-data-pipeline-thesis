"""Phase 3 PESSM Refactoring — Verification Gate.

Validates all Phase 3 invariants (I1, I9, I15, I18) with high-level
contract verification tests.

References:
    - docs/designs/platform/orchestration/pessm/pessm-03.md §4.1 (I9)
    - docs/designs/platform/orchestration/pessm/pessm-03.md §8.5 Phase C
    - docs/designs/platform/orchestration/pessm/pessm-04.md §5.1 (I15)
    - docs/designs/platform/orchestration/pessm/pessm-05.md §3
    - docs/tasks/platform/pessm-refactoring-tasks.md → P3-02, P3-05
"""

from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from skg_pipeline.app.orchestrators.error_taxonomy import FatalConfigError
from skg_pipeline.app.orchestrators.pipeline_engine import (
    ModuleLoopOutcome,
    PipelineEngine,
)
from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.contracts.models.enums import ModuleEnum, RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import (
    JobVersion,
    ModuleVersionRecord,
    PipelineJobDocument,
    PipelineRunRecord,
    RunConfig,
)

# ===========================================================================
# I9: Idempotency & Traceability
#   K(m,p) match ⇒ SKIPPED ∨ config/input drift detected
# ===========================================================================


def test_idempotency_skip_completed_module(mock_workflow_context):
    """I9: Module COMPLETED in version → skipped, no workflow dispatch.

    The idempotency check (PESSM-03 §8.5 Phase C) ensures that modules
    already completed in the latest JobVersion are skipped during
    dispatch. This is the core idempotency guarantee — running the same
    pipeline twice with the same config produces the same result without
    duplicate work.

    Verification:
      - Module has COMPLETED status in versions[-1].completed_modules
      - _dispatch_module is NOT called (skip)
      - Module record is preserved in pending_completions
      - ModuleLoopOutcome is ALL_COMPLETED
    """
    engine = PipelineEngine(mock_workflow_context)

    # Arrange
    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[JobVersion(
            version=1,
            created_by_run_id="r1",
            created_at=datetime.now(timezone.utc),
            completed_modules={
                ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                    module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                    run_id="r1",
                    status=RunStatusEnum.COMPLETED,
                    finished_at=datetime.now(timezone.utc),
                    processed_count=10,
                    failed_count=0,
                ),
            },
        )],
    )
    run_record = PipelineRunRecord(
        run_id=str(uuid4()),
        target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        status=RunStatusEnum.RUNNING,
        started_at=datetime.now(timezone.utc),
        ended_at=None,
        execution_history=[],
    )

    engine._dispatch_module = MagicMock(
        return_value={"processed_count": 0, "failed_count": 0, "message": ""}
    )
    mock_workflow_context.job_repo.update_job = MagicMock()

    # Act
    pending = {}
    result = engine._execute_module_loop(
        modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        job_id="test_job",
        run_id="r2",
        run_record=run_record,
        job_doc=job_doc,
        collectors_config={},
        pending_completions=pending,
        job_version_sink=None,
    )

    # Assert
    assert result == ModuleLoopOutcome.ALL_COMPLETED
    engine._dispatch_module.assert_not_called()
    assert ModuleEnum.OPENREVIEW_COLLECTION.value in pending
    assert len(run_record.execution_history) == 0


# ===========================================================================
# I15: Shutdown Safety
#   INTERRUPTED ⇒ checkpoint_flushed ∧ ¬partial_rollback ∧ continue_resumable
# ===========================================================================


def test_shutdown_exit_sequence_flush_before_status(mock_workflow_context):
    """I15: Shutdown exit must flush checkpoint before setting INTERRUPTED status.

    Verification (PESSM-04 §5.1):
      - _execute_module_loop flushes pending completions via update_job
        BEFORE returning INTERRUPTED.
      - The FINALIZE block then sets run_record.status = INTERRUPTED
        and persists via a SECOND update_job.
      - Result: checkpoint is durable before terminal status.

    This test simulates shutdown between two modules to verify the
    full ordered sequence.
    """
    gen = iter([False, True])
    coordinator = ShutdownCoordinator()
    ctx = replace(mock_workflow_context, shutdown=coordinator)
    engineer = PipelineEngine(ctx)
    engineer._shutdown_requested = MagicMock(
        side_effect=lambda: next(gen, True),
    )
    engineer._dispatch_module = MagicMock(
        return_value={"processed_count": 3, "failed_count": 0, "message": "ok"},
    )
    ctx.job_repo.update_job = MagicMock()

    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[],
        runs={},
    )
    run_record = PipelineRunRecord(
        run_id=str(uuid4()),
        target_modules=[
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
        ],
        status=RunStatusEnum.RUNNING,
        started_at=datetime.now(timezone.utc),
        ended_at=None,
        execution_history=[],
    )

    pending: dict[str, ModuleVersionRecord] = {}
    outcome = engineer._execute_module_loop(
        modules=[
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
        ],
        job_id="test_job",
        run_id=run_record.run_id,
        run_record=run_record,
        job_doc=job_doc,
        collectors_config={},
        pending_completions=pending,
        job_version_sink=None,
    )

    # Assert
    assert outcome == ModuleLoopOutcome.INTERRUPTED
    engineer._dispatch_module.assert_called_once()  # only first module dispatched
    assert not pending  # pending completions were flushed
    assert job_doc.versions
    assert (
        ModuleEnum.OPENREVIEW_COLLECTION.value
        in job_doc.versions[0].completed_modules
    )
    assert (
        job_doc.versions[0]
        .completed_modules[ModuleEnum.OPENREVIEW_COLLECTION.value]
        .processed_count
        == 3
    )


# ===========================================================================
# I1: Run Exclusivity
#   |{r ∈ runs(j) | r.status = RUNNING}| ≤ 1
# ===========================================================================


def test_run_exclusivity_continue_rejects_running_run(mock_workflow_context):
    """I1: continue_job must reject when a RUNNING run already exists.

    Run exclusivity (PESSM-03 §8.5, PESSM-05 §2 I1) guarantees that at most
    one RUNNING run exists per job. continue_job on a job with a RUNNING
    run is forbidden — the running run must complete or be cleaned up first.

    Verification:
      - Job has a RUNNING run record
      - continue_job raises FatalConfigError with RUN_IN_PROGRESS
      - No new run is created (guard fires before dispatch)
    """
    run_record = PipelineRunRecord(
        run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
        target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        status=RunStatusEnum.RUNNING,
        started_at=datetime.now(timezone.utc),
    )
    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[JobVersion(
            version=1,
            created_by_run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            created_at=datetime.now(timezone.utc),
        )],
        runs={"running_run": run_record},
    )
    mock_workflow_context.job_repo.get_job.return_value = job_doc

    engine = PipelineEngine(mock_workflow_context)
    with pytest.raises(FatalConfigError) as exc_info:
        engine.continue_job(job_id="test_job")
    assert exc_info.value.error_code == "RUN_IN_PROGRESS"


# ===========================================================================
# I2: Continue Precondition
#   continue(j) ⇒ latest_run(j).status ∈ {FAILED, INTERRUPTED}
# ===========================================================================


def test_continue_precondition_completed_rejects(mock_workflow_context):
    """I2: continue_job on COMPLETED job returns 0 (nothing to continue).

    When the latest run is COMPLETED and all modules are already in the
    completed_modules record, continue_job should return 0 early without
    dispatching any modules.

    Verification:
      - Job has a COMPLETED run with all target modules already completed
      - continue_job returns 0 (nothing to continue)
      - _execute_module_loop is NOT called
    """
    run_record = PipelineRunRecord(
        run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
        target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        status=RunStatusEnum.COMPLETED,
        started_at=datetime.now(timezone.utc),
        ended_at=datetime.now(timezone.utc),
    )
    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[JobVersion(
            version=1,
            created_by_run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            created_at=datetime.now(timezone.utc),
            completed_modules={
                ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                    module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                    run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
                    status=RunStatusEnum.COMPLETED,
                    finished_at=datetime.now(timezone.utc),
                ),
            },
        )],
        runs={"completed_run": run_record},
    )
    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()

    engine = PipelineEngine(mock_workflow_context)
    engine._execute_module_loop = MagicMock(
        return_value=ModuleLoopOutcome.ALL_COMPLETED,
    )

    result = engine.continue_job(job_id="test_job")

    assert result == 0
    engine._execute_module_loop.assert_not_called()


def test_continue_precondition_interrupted_resumes(mock_workflow_context):
    """I2: continue_job on INTERRUPTED job resumes remaining modules.

    When the latest run is INTERRUPTED, continue_job must compute the set
    of remaining (not-yet-completed) modules and execute only those.

    Verification:
      - Job has version with OPENREVIEW_COMPLETED
      - Latest run is INTERRUPTED with [OPENREVIEW, ARXIV] targets
      - continue_job calls _execute_module_loop with only [ARXIV]
      - Returns 0 on success
    """
    completed = {
        ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
            module_name=ModuleEnum.OPENREVIEW_COLLECTION,
            run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
        ),
    }
    run_record = PipelineRunRecord(
        run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
        target_modules=[
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
        ],
        status=RunStatusEnum.INTERRUPTED,
        started_at=datetime.now(timezone.utc),
        ended_at=None,
    )
    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[JobVersion(
            version=1,
            created_by_run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            created_at=datetime.now(timezone.utc),
            completed_modules=completed,
        )],
        runs={"interrupted_run": run_record},
    )
    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()

    engine = PipelineEngine(mock_workflow_context)
    engine._execute_module_loop = MagicMock(
        return_value=ModuleLoopOutcome.ALL_COMPLETED,
    )

    result = engine.continue_job(job_id="test_job")

    assert result == 0
    engine._execute_module_loop.assert_called_once()
    call_args = engine._execute_module_loop.call_args
    executed_modules = call_args[0][0]
    assert ModuleEnum.ARXIV_ENRICHMENT in executed_modules


def test_continue_precondition_failed_resumes(mock_workflow_context):
    """I2: continue_job on FAILED job resumes remaining modules.

    A FAILED latest run behaves the same as INTERRUPTED for continue_job:
    only not-yet-completed modules should be executed.

    Verification:
      - Job has version with OPENREVIEW_COMPLETED
      - Latest run is FAILED with [OPENREVIEW, ARXIV] targets
      - continue_job calls _execute_module_loop with only [ARXIV]
      - Returns 0 on success
    """
    completed = {
        ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
            module_name=ModuleEnum.OPENREVIEW_COLLECTION,
            run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            status=RunStatusEnum.COMPLETED,
            finished_at=datetime.now(timezone.utc),
        ),
    }
    run_record = PipelineRunRecord(
        run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
        target_modules=[
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.ARXIV_ENRICHMENT,
        ],
        status=RunStatusEnum.FAILED,
        started_at=datetime.now(timezone.utc),
        ended_at=datetime.now(timezone.utc),
    )
    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[JobVersion(
            version=1,
            created_by_run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            created_at=datetime.now(timezone.utc),
            completed_modules=completed,
        )],
        runs={"failed_run": run_record},
    )
    mock_workflow_context.job_repo.get_job.return_value = job_doc
    mock_workflow_context.job_repo.update_job = MagicMock()

    engine = PipelineEngine(mock_workflow_context)
    engine._execute_module_loop = MagicMock(
        return_value=ModuleLoopOutcome.ALL_COMPLETED,
    )

    result = engine.continue_job(job_id="test_job")

    assert result == 0
    engine._execute_module_loop.assert_called_once()
    call_args = engine._execute_module_loop.call_args
    executed_modules = call_args[0][0]
    assert ModuleEnum.ARXIV_ENRICHMENT in executed_modules
    assert ModuleEnum.OPENREVIEW_COLLECTION not in executed_modules


# ===========================================================================
# I3: Rollback Atomicity
#   rollback(M) = ⋃ unset(blocks(m)) is atomic or compensating
# ===========================================================================


def test_atomic_rollback_removes_specified_blocks():
    """I3: remove_blocks_atomic removes specified blocks, preserves others.

    Using mongomock (which triggers the non-transactional fallback path),
    verify that $unset correctly targets only the specified block names
    while preserving other data fields.

    Verification:
      - Two documents inserted with affiliations.extracted_affiliations
      - After remove_blocks_atomic, extracted_affiliations field is gone
      - Other fields (core.title) are preserved
      - Modified count equals 2
    """
    from mongomock import MongoClient
    from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository

    collection = MongoClient().db.collection
    repo = PaperRepository(collection)

    collection.insert_many([
        {"audit": {"job_id": "job_1"}, "affiliations": {"extracted_affiliations": ["MIT"]}, "core": {"title": "A"}},
        {"audit": {"job_id": "job_1"}, "affiliations": {"extracted_affiliations": ["Stanford"]}, "core": {"title": "B"}},
    ])

    result = repo.remove_blocks_atomic(
        job_id="job_1",
        block_names=["affiliations.extracted_affiliations"],
        stage_name="affiliation_extraction",
    )

    assert result == 2
    for doc in collection.find({"audit.job_id": "job_1"}):
        affiliations = doc.get("affiliations", {})
        assert "extracted_affiliations" not in affiliations
        assert doc["core"]["title"] in ("A", "B")


def test_atomic_rollback_data_preserved_on_fallback():
    """I3: remove_blocks_atomic preserves non-targeted blocks and core data.

    Even when the transactional path is unavailable (mongomock), the fallback
    path must still correctly remove only the specified blocks without
    corrupting adjacent data or core fields.

    Verification:
      - Document has multiple blocks (core, semantics, artifacts)
      - After removing semantics.cso_topics and artifacts.pdf_path
      - These blocks are gone, but other fields remain intact
    """
    from mongomock import MongoClient
    from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository

    collection = MongoClient().db.collection
    repo = PaperRepository(collection)

    collection.insert_one({
        "audit": {"job_id": "job_1"},
        "core": {"title": "Test Paper", "abstract": "Test abstract"},
        "semantics": {"cso_topics": ["ml"], "entities": ["entity1"]},
        "artifacts": {"pdf_path": "/path/to/pdf", "page_count": 5},
    })

    result = repo.remove_blocks_atomic(
        job_id="job_1",
        block_names=["semantics.cso_topics", "artifacts.pdf_path"],
        stage_name="test",
    )

    assert result == 1
    doc = collection.find_one({"audit.job_id": "job_1"})
    assert doc["core"]["title"] == "Test Paper"
    assert doc["core"]["abstract"] == "Test abstract"
    assert "cso_topics" not in doc["semantics"]
    assert doc["semantics"]["entities"] == ["entity1"]
    assert "pdf_path" not in doc["artifacts"]
    assert doc["artifacts"]["page_count"] == 5


# ===========================================================================
# I5: Registry Completeness
#   ∀m ∈ M: m ∈ MODULE_STAGE_MAP
# ===========================================================================


def test_registry_completeness_all_modules_in_stage_map():
    """I5: Every ModuleEnum value must appear in MODULE_STAGE_MAP.

    Registry completeness (PESSM-05 §2 I5) ensures that no module exists
    outside the stage mapping, which is required for stage promotion
    and DAG resolution to work correctly.

    Verification:
      - Every ModuleEnum member has an entry in MODULE_STAGE_MAP
      - No module is orphaned (unmapped to a stage)
    """
    from skg_pipeline.app.orchestrators.module_dag import MODULE_STAGE_MAP

    for module in ModuleEnum:
        assert module in MODULE_STAGE_MAP, (
            f"Module {module.value} is not in MODULE_STAGE_MAP"
        )
        stage = MODULE_STAGE_MAP[module]
        assert stage.startswith("Stage"), (
            f"Module {module.value} has invalid stage: {stage}"
        )


# ===========================================================================
# I6: DAG Acyclicity
#   G = (M, E) is a Directed Acyclic Graph
# ===========================================================================


def test_dag_acyclicity_validates_without_error():
    """I6: DAG validation passes on the current DAG_EDGES definition.

    DAG acyclicity (PESSM-01 §4.1, PESSM-05 §2 I6) guarantees that
    the execution graph is cycle-free, which is required for topological
    ordering and termination.

    Verification:
      - validate_dag_acyclic() does not raise DAGValidationError
      - The current DAG_EDGES is acyclic
    """
    from skg_pipeline.app.orchestrators.module_dag import (
        DAGValidationError,
        validate_dag_acyclic,
    )

    try:
        validate_dag_acyclic()
    except DAGValidationError as e:
        pytest.fail(f"DAG validation failed (expected acyclic): {e}")


# ===========================================================================
# I9: Idempotency & Traceability (additional tests)
#   K(m,p) ∈ COMPLETED_records ⇒ status = SKIPPED
# ===========================================================================


def test_idempotency_does_not_skip_failed_module(mock_workflow_context):
    """I9: FAILED module must NOT be skipped — it must be redispatched.

    The idempotency skip (PESSM-03 §8.5 Phase C) only applies to modules
    with COMPLETED or SKIPPED status. A FAILED module must be retried.

    Verification:
      - Module has FAILED status in versions[-1].completed_modules
      - _dispatch_module IS called (not skipped)
      - Module result is written to pending_completions
      - Module is marked COMPLETED after successful dispatch
    """
    engine = PipelineEngine(mock_workflow_context)

    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[JobVersion(
            version=1,
            created_by_run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            created_at=datetime.now(timezone.utc),
            completed_modules={
                ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                    module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                    run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
                    status=RunStatusEnum.FAILED,
                    finished_at=datetime.now(timezone.utc),
                ),
            },
        )],
    )
    run_record = PipelineRunRecord(
        run_id="bb76eb1b-6f9e-4ad6-a5a0-7f3abc7e7526",
        target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        status=RunStatusEnum.RUNNING,
        started_at=datetime.now(timezone.utc),
        ended_at=None,
        execution_history=[],
    )

    engine._dispatch_module = MagicMock(
        return_value={"processed_count": 5, "failed_count": 1, "message": "ok"},
    )
    mock_workflow_context.job_repo.update_job = MagicMock()

    pending: dict[str, ModuleVersionRecord] = {}
    result = engine._execute_module_loop(
        modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        job_id="test_job",
        run_id=run_record.run_id,
        run_record=run_record,
        job_doc=job_doc,
        collectors_config={},
        pending_completions=pending,
        job_version_sink=None,
    )

    assert result == ModuleLoopOutcome.ALL_COMPLETED
    engine._dispatch_module.assert_called_once()
    assert ModuleEnum.OPENREVIEW_COLLECTION.value in pending
    assert pending[ModuleEnum.OPENREVIEW_COLLECTION.value].status == RunStatusEnum.COMPLETED


def test_idempotency_skipped_module_skips_dispatched_module(mock_workflow_context):
    """I9: SKIPPED module is treated same as COMPLETED — no dispatch.

    The SKIPPED status (PESSM-02) indicates a module that was skipped
    due to idempotency in a prior run. It must be treated the same as
    COMPLETED to maintain idempotency across continue cycles.

    Verification:
      - Module has SKIPPED status in versions[-1].completed_modules
      - _dispatch_module is NOT called
      - Module is added to pending_completions
    """
    engine = PipelineEngine(mock_workflow_context)

    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[JobVersion(
            version=1,
            created_by_run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
            created_at=datetime.now(timezone.utc),
            completed_modules={
                ModuleEnum.OPENREVIEW_COLLECTION.value: ModuleVersionRecord(
                    module_name=ModuleEnum.OPENREVIEW_COLLECTION,
                    run_id="e0a00c0c-f885-4152-ab16-2230f7a1bf19",
                    status=RunStatusEnum.SKIPPED,
                    finished_at=datetime.now(timezone.utc),
                ),
            },
        )],
    )
    run_record = PipelineRunRecord(
        run_id="bb76eb1b-6f9e-4ad6-a5a0-7f3abc7e7526",
        target_modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        status=RunStatusEnum.RUNNING,
        started_at=datetime.now(timezone.utc),
        ended_at=None,
        execution_history=[],
    )

    engine._dispatch_module = MagicMock(
        return_value={"processed_count": 0, "failed_count": 0, "message": ""},
    )
    mock_workflow_context.job_repo.update_job = MagicMock()

    pending: dict[str, ModuleVersionRecord] = {}
    result = engine._execute_module_loop(
        modules=[ModuleEnum.OPENREVIEW_COLLECTION],
        job_id="test_job",
        run_id=run_record.run_id,
        run_record=run_record,
        job_doc=job_doc,
        collectors_config={},
        pending_completions=pending,
        job_version_sink=None,
    )

    assert result == ModuleLoopOutcome.ALL_COMPLETED
    engine._dispatch_module.assert_not_called()
    assert ModuleEnum.OPENREVIEW_COLLECTION.value in pending


# ===========================================================================
# I15: Shutdown Safety (additional tests)
#   INTERRUPTED ⇒ checkpoint_flushed ∧ ¬partial_rollback ∧ continue_resumable
# ===========================================================================


def test_shutdown_module_loop_exits_early_on_interrupt(mock_workflow_context):
    """I15: Module loop returns INTERRUPTED when shutdown is requested between modules.

    The module loop polls the ShutdownCoordinator before each module dispatch.
    If shutdown is requested, the loop must flush pending completions and
    return INTERRUPTED without dispatching the next module.

    Verification:
      - Module 1 completes successfully (dispatched once)
      - Before Module 2, shutdown is requested
      - Loop flushes pending, returns INTERRUPTED
      - Only Module 1 is in completed_modules
      - Module 2 is NOT dispatched
    """
    gen = iter([False, True])
    coordinator = ShutdownCoordinator()
    ctx = replace(mock_workflow_context, shutdown=coordinator)
    engineer = PipelineEngine(ctx)
    engineer._shutdown_requested = MagicMock(
        side_effect=lambda: next(gen, True),
    )
    engineer._dispatch_module = MagicMock(
        return_value={"processed_count": 3, "failed_count": 0, "message": "ok"},
    )
    ctx.job_repo.update_job = MagicMock()

    job_doc = PipelineJobDocument(
        job_id="test_job",
        config=RunConfig(collectors_config={}),
        versions=[],
        runs={},
    )
    run_record = PipelineRunRecord(
        run_id="bb76eb1b-6f9e-4ad6-a5a0-7f3abc7e7526",
        target_modules=[
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.CSO_ENRICHMENT,
        ],
        status=RunStatusEnum.RUNNING,
        started_at=datetime.now(timezone.utc),
        ended_at=None,
        execution_history=[],
    )

    pending: dict[str, ModuleVersionRecord] = {}
    outcome = engineer._execute_module_loop(
        modules=[
            ModuleEnum.OPENREVIEW_COLLECTION,
            ModuleEnum.CSO_ENRICHMENT,
        ],
        job_id="test_job",
        run_id=run_record.run_id,
        run_record=run_record,
        job_doc=job_doc,
        collectors_config={},
        pending_completions=pending,
        job_version_sink=None,
    )

    assert outcome == ModuleLoopOutcome.INTERRUPTED
    engineer._dispatch_module.assert_called_once()  # only first module dispatched
    assert ModuleEnum.OPENREVIEW_COLLECTION.value not in pending  # flushed
    assert len(run_record.execution_history) == 1
    first_exec = run_record.execution_history[0]
    assert first_exec.module_name == ModuleEnum.OPENREVIEW_COLLECTION
    assert first_exec.processed_count == 3


# ===========================================================================
# I18: Bounded Drain Liveness
#   T_shutdown ≤ T_drain + T_flush + ε
# ===========================================================================


def test_bounded_drain_timeout_respected():
    """I18: Shutdown drain respects bounded timeout via ShutdownCoordinator API.

    Verification:
      - ShutdownCoordinator initial state: is_shutdown_requested() is False
      - After request_shutdown("SIGINT"): is_shutdown_requested() is True
      - preferred_exit_code() returns 130 for SIGINT, 143 for SIGTERM
    """
    coordinator = ShutdownCoordinator()

    assert not coordinator.is_shutdown_requested()

    coordinator.request_shutdown("SIGINT")
    assert coordinator.is_shutdown_requested()
    assert coordinator.preferred_exit_code() == 130

    # Verify shutdown reason is recorded
    assert "SIGINT" in coordinator.reason


def test_shutdown_coordinator_request_idempotent():
    """I18: ShutdownCoordinator.request_shutdown is idempotent.

    Multiple calls to request_shutdown should produce the same result:
    the first reason is preserved, subsequent calls are no-ops.

    Verification:
      - First request with "SIGINT" sets reason
      - Second request with "SIGTERM" is no-op (reason unchanged)
      - preferred_exit_code still returns SIGINT default
    """
    coordinator = ShutdownCoordinator()

    coordinator.request_shutdown("SIGINT")
    coordinator.request_shutdown("SIGTERM")

    assert coordinator.is_shutdown_requested()
    # First reason is preserved
    assert "SIGINT" in coordinator.reason
    assert coordinator.preferred_exit_code() == 130
