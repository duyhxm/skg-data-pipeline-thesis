"""Wrapper around the local cso-classifier model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

_MODEL: Any | None = None


def init_worker_model() -> None:
    """Initialize a process-local CSOClassifier instance with weight outputs enabled."""
    global _MODEL
    if _MODEL is not None:
        return

    from cso_classifier import CSOClassifier  # type: ignore

    _MODEL = CSOClassifier(get_weights=True)


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _keywords_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        tokens = [_to_text(item) for item in value]
        return ", ".join(token for token in tokens if token)
    return _to_text(value)


def classify_paper(paper_dict: dict[str, Any]) -> dict[str, Any]:
    """Classify a paper into CSO topics from title/abstract/keywords fields.

    Args:
        paper_dict: Mapping containing optional keys: ``title``, ``abstract``, ``keywords``.

    Returns:
        Raw classifier output as a dictionary.

    Raises:
        RuntimeError: If worker model has not been initialized.
    """
    if _MODEL is None:
        raise RuntimeError("CSOClassifier model is not initialized. Call init_worker_model() first.")

    payload: Mapping[str, Any] = paper_dict if isinstance(paper_dict, Mapping) else {}
    classifier_input = {
        "title": _to_text(payload.get("title")),
        "abstract": _to_text(payload.get("abstract")),
        "keywords": _keywords_to_text(payload.get("keywords")),
    }

    result = _MODEL.run(classifier_input)
    return result if isinstance(result, dict) else {}
