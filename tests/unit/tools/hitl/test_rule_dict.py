from __future__ import annotations

from skg_pipeline.tools.hitl.rule_dict import RULE_DESCRIPTIONS


def test_rule_descriptions_cover_current_quality_gate_rules() -> None:
    """Fail fast when quality_gate rule IDs change without HITL sync."""
    expected_rule_ids = {
        "INT_REQ_TITLE",
        "INT_REQ_ABSTRACT",
        "INT_REQ_AUTHORS",
        "SCH_DOM_SUBMISSION_STATUS",
        "SCH_RNG_DATE",
        "SCH_CARD_AUTHOR_COUNT",
        "CON_SAN_MOJIBAKE",
        "CON_SAN_SPECIAL_CHAR",
        "CON_SAN_CONFUSABLE",
        "CON_STD_LANG_EN",
        "CNS_IDR_INTERNAL_DUP",
        "CNS_IDR_EXTERNAL_DUP",
        "SYS_RULE_CRASH",
    }
    assert set(RULE_DESCRIPTIONS.keys()) == expected_rule_ids

