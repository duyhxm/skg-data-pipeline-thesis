import logging
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field
from pydantic import field_validator

from skg_pipeline.contracts.models.enums import (
    HitlDecisionEnum,
    PaperStateEnum,
    QCIssueSeverityEnum,
)


class QCIssue(BaseModel):
    rule_id: str
    message: str
    severity: QCIssueSeverityEnum
    detected_at_stage: str
    detected_at: datetime
    remediation: Optional[str] = None


class HITLDecision(BaseModel):
    decision: HitlDecisionEnum
    reviewer: str
    timestamp: datetime
    notes: Optional[str] = None


class FailureType(str, Enum):
    """Classification for module failure retry semantics."""

    TRANSIENT = "TRANSIENT"
    TERMINAL = "TERMINAL"


class PaperModuleFailure(BaseModel):
    """Per-paper failure record for a single module execution."""

    error_type: FailureType = Field(
        description="Failure class used by orchestrator retry policy."
    )
    error_code: str = Field(
        description="Stable machine-readable error identifier."
    )
    message: str = Field(
        description="Human-readable failure context."
    )
    failed_at: datetime = Field(
        description="Timestamp when this failure was recorded."
    )
    attempt_count: int = Field(
        default=1,
        ge=1,
        description="Number of attempts made for this module on this paper.",
    )


class GovernanceBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")

    state: PaperStateEnum = Field(default=PaperStateEnum.METADATA_COLLECTED)

    @field_validator("state", mode="before")
    @classmethod
    def _migrate_legacy_state_values(cls, v):
        """Map legacy PaperStateEnum values that were removed from the enum.

        QUARANTINED → QUALITY_CHECKED (deprecated quarantine, now just QC)
        REJECTED → ENRICHED (deprecated reject, papers are re-processed)

        This is a safety net during migration. Remove after production migration
        confirms 0 papers with legacy state values.
        """
        if isinstance(v, str) and v.upper() == "QUARANTINED":
            logging.warning("Legacy state 'QUARANTINED' found — mapping to QUALITY_CHECKED")
            return PaperStateEnum.QUALITY_CHECKED
        if isinstance(v, str) and v.upper() == "REJECTED":
            logging.warning("Legacy state 'REJECTED' found — mapping to ENRICHED")
            return PaperStateEnum.ENRICHED
        return v
    qc_issues: List[QCIssue] = Field(default_factory=list)
    qc_checked_at: Optional[datetime] = None
    hitl_decision: Optional[HITLDecision] = None
    module_completion: Dict[str, bool] = Field(
        default_factory=dict,
        description=(
            "Control-plane completion flags keyed by module name "
            "(ModuleEnum.value). "
            "Never unset by rollback. Not included in any module's MODULE_BLOCK_MAP."
        ),
    )
    module_failures: Dict[str, PaperModuleFailure] = Field(
        default_factory=dict,
        description=(
            "Control-plane failure registry keyed by module name "
            "for the latest module-level paper failure. "
            "TRANSIENT errors are retried on continue; TERMINAL errors "
            "cause the paper to be isolated (query filter $ne: TERMINAL). "
            "Cleared when reprocess resets the module."
        ),
    )


# VALID_TRANSITIONS mapping — placed after GovernanceBlock class
VALID_TRANSITIONS: dict[PaperStateEnum, list[PaperStateEnum]] = {
    # Normal forward pipeline
    PaperStateEnum.METADATA_COLLECTED: [PaperStateEnum.ENRICHED],
    PaperStateEnum.ENRICHED: [PaperStateEnum.QUALITY_CHECKED],
    PaperStateEnum.QUALITY_CHECKED: [PaperStateEnum.ARTIFACTS_READY],
    PaperStateEnum.ARTIFACTS_READY: [PaperStateEnum.SEMANTICS_EXTRACTED],
    PaperStateEnum.SEMANTICS_EXTRACTED: [PaperStateEnum.GRAPH_LOADED],
    PaperStateEnum.GRAPH_LOADED: [],  # Terminal state
}

# Whitelisted backward transitions for reprocess (one-step rollback along pipeline path).
# METADATA_COLLECTED is the first state — can't go back further.
REPROCESS_TRANSITIONS: dict[PaperStateEnum, list[PaperStateEnum]] = {
    PaperStateEnum.ENRICHED: [PaperStateEnum.METADATA_COLLECTED],
    PaperStateEnum.QUALITY_CHECKED: [PaperStateEnum.ENRICHED],
    PaperStateEnum.ARTIFACTS_READY: [PaperStateEnum.QUALITY_CHECKED],
    PaperStateEnum.SEMANTICS_EXTRACTED: [PaperStateEnum.ARTIFACTS_READY],
    PaperStateEnum.GRAPH_LOADED: [PaperStateEnum.SEMANTICS_EXTRACTED],
}


def validate_state_transition(
    from_state: PaperStateEnum,
    to_state: PaperStateEnum,
    transition_map: dict[PaperStateEnum, list[PaperStateEnum]],
) -> None:
    """Validate that a governance.state transition is permitted.

    Uses the provided transition map (VALID_TRANSITIONS for forward
    transitions or REPROCESS_TRANSITIONS for backward reprocess transitions).

    Args:
        from_state:     Current state of the paper.
        to_state:       Desired next state.
        transition_map: The whitelist of allowed transitions to use.
                        Pass VALID_TRANSITIONS for forward (stage promotion)
                        transitions or REPROCESS_TRANSITIONS for backward
                        reprocess transitions.

    Raises:
        ValueError: If the transition is not permitted by the given transition_map.
    """
    allowed = transition_map.get(from_state, [])
    if to_state not in allowed:
        raise ValueError(
            f"Invalid transition: {from_state} → {to_state}. "
            f"Not permitted by the provided transition map. "
            f"Allowed: {[s.value for s in allowed]}"
        )
