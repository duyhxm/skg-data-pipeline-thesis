"""Rule dictionary skeleton for HITL review guidance."""

from __future__ import annotations

RULE_DESCRIPTIONS: dict[str, str] = {
    "INT_REQ_TITLE": "Missing required title in paper metadata.",
    "INT_REQ_ABSTRACT": "Missing required abstract in paper metadata.",
    "INT_REQ_AUTHORS": "Missing or invalid authors list.",
    "SCH_DOM_SUBMISSION_STATUS": "Submission status is outside accepted domain.",
    "SCH_RNG_DATE": "Publication/submission year is outside supported range.",
    "SCH_CARD_AUTHOR_COUNT": "Author count exceeds configured abnormal threshold.",
    "CON_SAN_MOJIBAKE": "Potential mojibake or text re-encoding corruption detected.",
    "CON_SAN_SPECIAL_CHAR": "Unexpected control/format/replacement characters detected in content.",
    "CON_SAN_CONFUSABLE": "Confusable or mixed-script tokens detected in text fields.",
    "CON_STD_LANG_EN": "Title/abstract appears non-English based on heuristics.",
    "CNS_IDR_INTERNAL_DUP": "Duplicate paper detected within current ingest batch.",
    "CNS_IDR_EXTERNAL_DUP": "Duplicate paper detected against existing repository data.",
    "SYS_RULE_CRASH": "Quality rule execution crashed; review underlying rule error.",
}

