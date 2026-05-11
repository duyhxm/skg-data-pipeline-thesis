"""Unit tests for validate_state_transition function.

Tests cover valid transitions, invalid transitions, reprocess whitelist,
and terminal state validation.
"""

import pytest

from skg_pipeline.contracts.models.enums import PaperStateEnum
from skg_pipeline.contracts.models.paper_blocks.governance import (
    REPROCESS_TRANSITIONS,
    VALID_TRANSITIONS,
    validate_state_transition,
)


class TestStateTransitionValidation:
    """Test suite for state machine transition validation."""

    def test_valid_forward_transitions_do_not_raise(self):
        """Verify that valid forward transitions in VALID_TRANSITIONS do NOT raise.

        Tests: METADATA_COLLECTED → ENRICHED
        """
        # Should not raise an exception
        validate_state_transition(
            from_state=PaperStateEnum.METADATA_COLLECTED,
            to_state=PaperStateEnum.ENRICHED,
            transition_map=VALID_TRANSITIONS,
        )

    def test_invalid_forward_transition_raises_value_error(self):
        """Verify that invalid forward transitions raise ValueError.

        Tests: METADATA_COLLECTED → GRAPH_LOADED (skips intermediate steps)
        """
        with pytest.raises(ValueError, match=r".*Invalid transition.*"):
            validate_state_transition(
                from_state=PaperStateEnum.METADATA_COLLECTED,
                to_state=PaperStateEnum.GRAPH_LOADED,
                transition_map=VALID_TRANSITIONS,
            )

    def test_reprocess_allows_whitelisted_backward_transition(self):
        """Verify that whitelisted reprocess transitions are allowed.

        Tests: SEMANTICS_EXTRACTED → ARTIFACTS_READY via REPROCESS_TRANSITIONS
        """
        # Should not raise — whitelisted backward transition
        validate_state_transition(
            from_state=PaperStateEnum.SEMANTICS_EXTRACTED,
            to_state=PaperStateEnum.ARTIFACTS_READY,
            transition_map=REPROCESS_TRANSITIONS,
        )

    def test_reprocess_rejects_non_whitelisted_transition(self):
        """Verify that non-whitelisted reprocess transitions raise ValueError.

        Tests: METADATA_COLLECTED → GRAPH_LOADED via REPROCESS_TRANSITIONS
        METADATA_COLLECTED is not a key in REPROCESS_TRANSITIONS (it is the
        first pipeline state), so any transition from it via reprocess fails.
        """
        with pytest.raises(ValueError, match=r".*Invalid transition.*"):
            validate_state_transition(
                from_state=PaperStateEnum.METADATA_COLLECTED,
                to_state=PaperStateEnum.GRAPH_LOADED,
                transition_map=REPROCESS_TRANSITIONS,
            )

    def test_graph_loaded_has_no_forward_transitions(self):
        """Verify that GRAPH_LOADED (terminal state) has no valid forward transitions.

        Tests: GRAPH_LOADED → ENRICHED via VALID_TRANSITIONS
        GRAPH_LOADED is the terminal state — no further forward transitions allowed.
        """
        with pytest.raises(ValueError, match=r".*Invalid transition.*"):
            validate_state_transition(
                from_state=PaperStateEnum.GRAPH_LOADED,
                to_state=PaperStateEnum.ENRICHED,
                transition_map=VALID_TRANSITIONS,
            )
