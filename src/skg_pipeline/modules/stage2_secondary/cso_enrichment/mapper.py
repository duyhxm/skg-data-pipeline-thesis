"""Map raw cso-classifier output into CSOTopic models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from skg_pipeline.contracts.models.paper_blocks.semantics import CSOTopic

_TOPIC_SOURCE = "cso_classifier"
_CATEGORY_PRIORITY: tuple[Literal["enhanced", "semantic", "syntactic"], ...] = (
    "enhanced",
    "semantic",
    "syntactic",
)


def _normalize_topic(topic: Any) -> str:
    if topic is None:
        return ""
    return str(topic).strip()


def _safe_confidence(value: Any, default: float) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return default
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return score


def _extract_topics(raw_output: Mapping[str, Any], key: str) -> list[str]:
    topics_raw = raw_output.get(key)
    if not isinstance(topics_raw, Sequence) or isinstance(topics_raw, (str, bytes)):
        return []
    return [_normalize_topic(topic) for topic in topics_raw if _normalize_topic(topic)]


def _extract_weights(raw_output: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    weights = raw_output.get(key)
    return weights if isinstance(weights, Mapping) else {}


def map_cso_output(raw_output: dict[str, Any]) -> list[CSOTopic]:
    """Convert `cso-classifier` output into deduplicated CSOTopic list.

    Deduplication is case-insensitive and follows category priority:
    ``enhanced`` > ``semantic`` > ``syntactic``.
    """
    payload: Mapping[str, Any] = raw_output if isinstance(raw_output, Mapping) else {}
    semantic_weights = _extract_weights(payload, "semantic_weights")
    syntactic_weights = _extract_weights(payload, "syntactic_weights")

    topics_by_key: dict[str, CSOTopic] = {}

    for category in _CATEGORY_PRIORITY:
        topics = _extract_topics(payload, category)
        for topic in topics:
            topic_key = topic.lower()
            if topic_key in topics_by_key:
                continue

            if category == "enhanced":
                confidence = 1.0
            elif category == "semantic":
                confidence = _safe_confidence(semantic_weights.get(topic), default=0.0)
            else:
                confidence = _safe_confidence(syntactic_weights.get(topic), default=0.0)

            topics_by_key[topic_key] = CSOTopic(
                topic=topic,
                confidence=confidence,
                source=_TOPIC_SOURCE,
                topic_category=category,
            )

    return list(topics_by_key.values())
