from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from skg_pipeline.contracts.models.enums import PaperStateEnum
from skg_pipeline.contracts.models.paper_blocks.governance import (
    FailureType,
    GovernanceBlock,
    PaperModuleFailure,
)


def test_governance_block_defaults_initialize_new_control_plane_maps():
    block = GovernanceBlock()

    assert block.module_completion == {}
    assert block.module_failures == {}


def test_paper_module_failure_validation_success_path():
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


def test_paper_module_failure_rejects_zero_attempt_count():
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        PaperModuleFailure(
            error_type=FailureType.TERMINAL,
            error_code="VALIDATION_FAILED",
            message="Schema validation failed",
            failed_at=datetime.now(timezone.utc),
            attempt_count=0,
        )


def test_paper_module_failure_defaults_attempt_count_to_one():
    failure = PaperModuleFailure(
        error_type=FailureType.TRANSIENT,
        error_code="RETRYABLE_TIMEOUT",
        message="Worker timed out",
        failed_at=datetime.now(timezone.utc),
    )

    assert failure.attempt_count == 1


def test_paper_module_failure_rejects_invalid_error_type_value():
    with pytest.raises(ValidationError, match="Input should be 'TRANSIENT' or 'TERMINAL'"):
        PaperModuleFailure(
            error_type="RECOVERABLE",
            error_code="UNKNOWN",
            message="Unexpected recoverable class",
            failed_at=datetime.now(timezone.utc),
            attempt_count=1,
        )


def test_paper_module_failure_rejects_missing_required_fields():
    with pytest.raises(ValidationError, match="Field required"):
        PaperModuleFailure(
            error_type=FailureType.TERMINAL,
            error_code="MISSING_CONTEXT",
        )


def test_paper_module_failure_rejects_wrong_attempt_count_type():
    with pytest.raises(ValidationError, match="valid integer"):
        PaperModuleFailure(
            error_type=FailureType.TERMINAL,
            error_code="INVALID_ATTEMPT",
            message="Attempt counter type mismatch",
            failed_at=datetime.now(timezone.utc),
            attempt_count="one",
        )


def test_governance_block_legacy_deserialization_defaults_missing_new_fields():
    # legacy `is_valid` kept intentionally — simulates old DB documents.
    # GovernanceBlock uses extra="ignore", so removed fields deserialize
    # without error.
    legacy_payload = {
        "state": PaperStateEnum.QUALITY_CHECKED,
        "is_valid": True,
        "qc_issues": [],
    }

    block = GovernanceBlock.model_validate(legacy_payload)

    assert block.state == PaperStateEnum.QUALITY_CHECKED
    assert block.module_completion == {}
    assert block.module_failures == {}


# ── Field validator tests for legacy state migration ──────────────────


def test_governance_block_validator_maps_quarantined_to_quality_checked():
    """Legacy 'QUARANTINED' string should be mapped to PaperStateEnum.QUALITY_CHECKED."""
    block = GovernanceBlock.model_validate({"state": "QUARANTINED"})
    assert block.state == PaperStateEnum.QUALITY_CHECKED
    assert block.state.value == "QUALITY_CHECKED"


def test_governance_block_validator_maps_rejected_to_enriched():
    """Legacy 'REJECTED' string should be mapped to PaperStateEnum.ENRICHED."""
    block = GovernanceBlock.model_validate({"state": "REJECTED"})
    assert block.state == PaperStateEnum.ENRICHED
    assert block.state.value == "ENRICHED"


def test_governance_block_validator_maps_quarantined_lowercase():
    """Legacy 'quarantined' (lowercase) should also be mapped."""
    block = GovernanceBlock.model_validate({"state": "quarantined"})
    assert block.state == PaperStateEnum.QUALITY_CHECKED


def test_governance_block_validator_passes_through_valid_state_strings():
    """Valid state strings should pass through unchanged."""
    block = GovernanceBlock.model_validate({"state": "METADATA_COLLECTED"})
    assert block.state == PaperStateEnum.METADATA_COLLECTED

    block = GovernanceBlock.model_validate({"state": "QUALITY_CHECKED"})
    assert block.state == PaperStateEnum.QUALITY_CHECKED

    block = GovernanceBlock.model_validate({"state": "GRAPH_LOADED"})
    assert block.state == PaperStateEnum.GRAPH_LOADED


def test_governance_block_validator_passes_through_enum_values():
    """PaperStateEnum values should pass through unchanged."""
    block = GovernanceBlock(state=PaperStateEnum.ENRICHED)
    assert block.state == PaperStateEnum.ENRICHED

    block = GovernanceBlock(state=PaperStateEnum.SEMANTICS_EXTRACTED)
    assert block.state == PaperStateEnum.SEMANTICS_EXTRACTED


def test_governance_block_validator_rejects_invalid_state():
    """Invalid state strings that are not in the mapper nor in PaperStateEnum should raise."""
    with pytest.raises(ValidationError, match="Input should be"):
        GovernanceBlock.model_validate({"state": "INVALID_STATE"})


def test_governance_block_validator_deserialization_round_trip():
    """Verify that deserializing a doc with QUARANTINED survives round trip."""
    payload = {
        "state": "QUARANTINED",
        "is_valid": True,
        "qc_issues": [],
    }
    block = GovernanceBlock.model_validate(payload)

    assert block.state == PaperStateEnum.QUALITY_CHECKED

    # Round trip: dump and re-validate
    serialized = block.model_dump()
    restored = GovernanceBlock.model_validate(serialized)
    assert restored.state == PaperStateEnum.QUALITY_CHECKED


# ── Round trip tests ────────────────────────────────────────────────


def test_governance_block_round_trip_preserves_control_plane_fields():
    """Verify that populated module_completion and module_failures survive
    serialization → deserialization round trip (invariant: schema integrity)."""
    block = GovernanceBlock(
        state=PaperStateEnum.SEMANTICS_EXTRACTED,
        module_completion={
            "openreview_collection": True,
            "arxiv_enrichment": True,
        },
        module_failures={
            "pdf_parsing": PaperModuleFailure(
                error_type=FailureType.TERMINAL,
                error_code="PDF_CORRUPT",
                message="File is not a valid PDF",
                failed_at=datetime.now(timezone.utc),
                attempt_count=3,
            ),
        },
    )

    serialized = block.model_dump()
    restored = GovernanceBlock.model_validate(serialized)

    assert restored.state == PaperStateEnum.SEMANTICS_EXTRACTED
    assert restored.module_completion == {
        "openreview_collection": True,
        "arxiv_enrichment": True,
    }
    assert restored.module_failures["pdf_parsing"].error_type == FailureType.TERMINAL
    assert restored.module_failures["pdf_parsing"].error_code == "PDF_CORRUPT"
    assert restored.module_failures["pdf_parsing"].attempt_count == 3
