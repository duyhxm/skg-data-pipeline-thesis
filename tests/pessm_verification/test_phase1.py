"""Phase 1 PESSM Refactoring — Verification Gate.

Validates all Phase 1 invariants (I4, I7, I12) before proceeding to Phase 2.
This is a dedicated verification suite that consolidates key assertions from
multiple source modules into a single gate file.

References:
    - docs/designs/platform/orchestration/pessm/pessm-05.md §3 (Invariants I4, I7, I12)
    - docs/tasks/platform/pessm-refactoring-tasks.md → P1-08
"""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from skg_pipeline.app.orchestrators.module_dag import MODULE_STAGE_MAP, STAGE_TARGET_STATE_MAP
from skg_pipeline.app.orchestrators.module_registry import (
    MODULE_BLOCK_MAP,
)
from skg_pipeline.contracts.models.enums import (
    ModuleEnum,
    PaperStateEnum,
    RunStatusEnum,
)
from skg_pipeline.contracts.models.paper_blocks.governance import (
    REPROCESS_TRANSITIONS,
    VALID_TRANSITIONS,
    FailureType,
    GovernanceBlock,
    PaperModuleFailure,
    validate_state_transition,
)


# ── I12: Completion-Failure Exclusion — Backward Compat ────────────────────


def test_legacy_paper_deserializes_without_module_completion():
    """I12: Legacy serialized docs (without module_completion / module_failures)
    must deserialise without error and default to empty dicts."""
    # legacy `is_valid` kept intentionally — simulates old DB documents.
    # GovernanceBlock uses extra="ignore", so removed fields deserialize
    # without error.
    legacy_payload = {"state": "ENRICHED", "is_valid": True, "qc_issues": []}
    block = GovernanceBlock.model_validate(legacy_payload)
    assert block.module_completion == {}
    assert block.module_failures == {}


def test_governance_block_round_trip_preserves_fields():
    """I12: Fully populated GovernanceBlock survives dump → validate round-trip."""
    failure_timestamp = datetime.now(timezone.utc)
    block = GovernanceBlock(
        state=PaperStateEnum.SEMANTICS_EXTRACTED,
        module_completion={
            "openreview_collection": True,
            "arxiv_enrichment": True,
            "cso_enrichment": True,
            "quality_gate": True,
        },
        module_failures={
            "pdf_parsing": PaperModuleFailure(
                error_type=FailureType.TERMINAL,
                error_code="PDF_CORRUPT",
                message="File is not a valid PDF",
                failed_at=failure_timestamp,
                attempt_count=3,
            ),
            "citation_extraction": PaperModuleFailure(
                error_type=FailureType.TRANSIENT,
                error_code="LLM_TIMEOUT",
                message="LLM inference timed out",
                failed_at=failure_timestamp,
                attempt_count=2,
            ),
        },
    )

    serialized = block.model_dump()
    restored = GovernanceBlock.model_validate(serialized)

    assert restored.state == PaperStateEnum.SEMANTICS_EXTRACTED
    assert restored.module_completion == {
        "openreview_collection": True,
        "arxiv_enrichment": True,
        "cso_enrichment": True,
        "quality_gate": True,
    }
    assert restored.module_failures["pdf_parsing"].error_type == FailureType.TERMINAL
    assert restored.module_failures["pdf_parsing"].error_code == "PDF_CORRUPT"
    assert restored.module_failures["pdf_parsing"].attempt_count == 3
    assert restored.module_failures["citation_extraction"].error_type == FailureType.TRANSIENT
    assert restored.module_failures["citation_extraction"].error_code == "LLM_TIMEOUT"


# ── PaperModuleFailure validation ──────────────────────────────────────────


def test_paper_module_failure_validates_correctly():
    """Valid PaperModuleFailure with all fields set passes validation."""
    failure = PaperModuleFailure(
        error_type=FailureType.TRANSIENT,
        error_code="TIMEOUT",
        message="Timed out while invoking module worker",
        failed_at=datetime.now(timezone.utc),
        attempt_count=2,
    )
    assert failure.error_type == FailureType.TRANSIENT
    assert failure.error_code == "TIMEOUT"
    assert failure.attempt_count == 2


def test_paper_module_failure_missing_required_fields():
    """Missing required fields (error_type, error_code, message, failed_at)
    raise ValidationError."""
    with pytest.raises(ValidationError):
        PaperModuleFailure(
            error_type=FailureType.TERMINAL,
            error_code="MISSING_CONTEXT",
        )


def test_paper_module_failure_rejects_zero_attempt_count():
    """attempt_count=0 violates ge=1 constraint → ValidationError."""
    with pytest.raises(ValidationError):
        PaperModuleFailure(
            error_type=FailureType.TERMINAL,
            error_code="VALIDATION_FAILED",
            message="Schema validation failed",
            failed_at=datetime.now(timezone.utc),
            attempt_count=0,
        )


# ── I12: RunStatusEnum completeness (PESSM-02 §3.3) ────────────────────────


def test_run_status_enum_has_skipped():
    """RunStatusEnum includes SKIPPED and PENDING as required by PESSM-02 §3.3."""
    assert RunStatusEnum.SKIPPED.value == "SKIPPED"
    assert RunStatusEnum.PENDING.value == "PENDING"
    members = [m.value for m in RunStatusEnum]
    assert "SKIPPED" in members
    assert "PENDING" in members


# ── I4: FSM Validation — State transition guards ────────────────────────────


def test_rejects_graph_loaded_to_metadata_collected():
    """I4: Multi-stage skip GRAPH_LOADED → METADATA_COLLECTED is rejected
    in both forward and reprocess transition maps."""
    with pytest.raises(ValueError):
        validate_state_transition(
            PaperStateEnum.GRAPH_LOADED, PaperStateEnum.METADATA_COLLECTED,
            transition_map=VALID_TRANSITIONS,
        )
    with pytest.raises(ValueError):
        validate_state_transition(
            PaperStateEnum.GRAPH_LOADED, PaperStateEnum.METADATA_COLLECTED,
            transition_map=REPROCESS_TRANSITIONS,
        )


def test_allows_whitelisted_reprocess_transition():
    """I4: Whitelisted one-step backward transition (SEMANTICS_EXTRACTED →
    ARTIFACTS_READY) is allowed via REPROCESS_TRANSITIONS."""
    validate_state_transition(
        PaperStateEnum.SEMANTICS_EXTRACTED,
        PaperStateEnum.ARTIFACTS_READY,
        transition_map=REPROCESS_TRANSITIONS,
    )


def test_allows_normal_forward_transition():
    """I4: Normal forward transition (METADATA_COLLECTED → ENRICHED)
    is allowed via VALID_TRANSITIONS."""
    validate_state_transition(
        PaperStateEnum.METADATA_COLLECTED, PaperStateEnum.ENRICHED,
        transition_map=VALID_TRANSITIONS,
    )


# ── I7: Rollback-Query Compatibility — MODULE_BLOCK_MAP invariants ──────────


def test_cso_enrichment_block_map_no_governance_state():
    """I7: CSO_ENRICHMENT is a data-plane module — must NOT own
    governance.state (to ensure rollback-query compatibility)."""
    assert "governance.state" not in MODULE_BLOCK_MAP[ModuleEnum.CSO_ENRICHMENT]


def test_affiliation_matching_block_map_no_governance_state():
    """I7: AFFILIATION_MATCHING is a data-plane module — must NOT own
    governance.state (to ensure rollback-query compatibility)."""
    assert "governance.state" not in MODULE_BLOCK_MAP[ModuleEnum.AFFILIATION_MATCHING]


def test_quality_gate_block_map_has_no_governance_state():
    """I7: QUALITY_GATE no longer owns governance.state (orchestrator-owned per PESSM-00 §3.2)."""
    assert "governance.state" not in MODULE_BLOCK_MAP[ModuleEnum.QUALITY_GATE]


# ── I5: Registry Completeness — Stage mappings ─────────────────────────────


def test_quality_gate_stage_mapping():
    """I5: QUALITY_GATE module maps to Stage3."""
    assert MODULE_STAGE_MAP[ModuleEnum.QUALITY_GATE] == "Stage3"


def test_stage_target_state_map():
    """I5: All six stages have correct target states in STAGE_TARGET_STATE_MAP."""
    assert STAGE_TARGET_STATE_MAP["Stage1"] == PaperStateEnum.METADATA_COLLECTED
    assert STAGE_TARGET_STATE_MAP["Stage2"] == PaperStateEnum.ENRICHED
    assert STAGE_TARGET_STATE_MAP["Stage3"] == PaperStateEnum.QUALITY_CHECKED
    assert STAGE_TARGET_STATE_MAP["Stage4"] == PaperStateEnum.ARTIFACTS_READY
    assert STAGE_TARGET_STATE_MAP["Stage5"] == PaperStateEnum.SEMANTICS_EXTRACTED
    assert STAGE_TARGET_STATE_MAP["Stage6"] == PaperStateEnum.GRAPH_LOADED
