"""Deduplication logic for stage-3 quality gate."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

from skg_pipeline.contracts.models.enums import QCIssueSeverityEnum
from skg_pipeline.contracts.models.paper_blocks.governance import QCIssue

QUALITY_GATE_STAGE = "quality_gate"
INTERNAL_DUP_RULE_ID = "CNS_IDR_INTERNAL_DUP"
EXTERNAL_DUP_RULE_ID = "CNS_IDR_EXTERNAL_DUP"

_WHITESPACE_RE = re.compile(r"\s+")
_DEFAULT_SEVERITY = QCIssueSeverityEnum.WARNING
_PRIORITY_MAP = {
    "oral": 3,
    "spotlight": 2,
    "poster": 1,
    "accept": 1,
}


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    normalized = unicodedata.normalize("NFKC", str(value))
    normalized = normalized.strip().lower()
    return _WHITESPACE_RE.sub(" ", normalized)


def _extract_author_name(author: Any) -> str:
    if isinstance(author, str):
        return author
    if isinstance(author, Mapping):
        for key in ("name", "full_name", "display_name"):
            candidate = author.get(key)
            if candidate:
                return str(candidate)
    return str(author) if author is not None else ""


def compute_dedup_key(title: str, authors: list[Any]) -> str:
    """Generate deterministic dedup key from normalized title + sorted authors."""
    normalized_title = _normalize_text(title)
    normalized_authors = sorted(
        _normalize_text(_extract_author_name(author))
        for author in (authors or [])
        if _normalize_text(_extract_author_name(author))
    )
    fingerprint = f"{normalized_title}|{'|'.join(normalized_authors)}"
    return hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()


def _is_rule_enabled(rule_config: Mapping[str, Any] | None) -> bool:
    if not rule_config:
        return False
    return bool(rule_config.get("enabled", False))


def _resolve_severity(rule_config: Mapping[str, Any] | None) -> QCIssueSeverityEnum:
    if not rule_config:
        return _DEFAULT_SEVERITY
    raw_value = str(rule_config.get("severity", _DEFAULT_SEVERITY.value)).upper().strip()
    try:
        return QCIssueSeverityEnum(raw_value)
    except ValueError:
        return _DEFAULT_SEVERITY


def _build_issue(rule_id: str, message: str, severity: QCIssueSeverityEnum) -> QCIssue:
    return QCIssue(
        rule_id=rule_id,
        message=message,
        severity=severity,
        detected_at_stage=QUALITY_GATE_STAGE,
        detected_at=datetime.now(timezone.utc),
    )


def _extract_submission_status(paper: Mapping[str, Any]) -> str:
    core = paper.get("core", {})
    if isinstance(core, Mapping):
        return _normalize_text(core.get("submission_status"))
    return ""


def _priority_score(paper: Mapping[str, Any]) -> int:
    status = _extract_submission_status(paper)
    return _PRIORITY_MAP.get(status, 0)


def _paper_identity(paper: Mapping[str, Any], fallback_index: int) -> str:
    paper_id = paper.get("paper_id")
    if paper_id:
        return str(paper_id)
    return f"idx:{fallback_index}"


def _append_issue(paper: dict[str, Any], issue: QCIssue) -> None:
    governance = paper.get("governance")
    if not isinstance(governance, dict):
        governance = {}
        paper["governance"] = governance
    qc_issues = governance.get("qc_issues")
    if not isinstance(qc_issues, list):
        qc_issues = []
        governance["qc_issues"] = qc_issues
    qc_issues.append(issue)


class Deduplicator:
    """Computes dedup keys and tags internal/external duplicates in a batch."""

    def __init__(
        self,
        *,
        paper_repo: Any,
        rule_configs: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.paper_repo = paper_repo
        self.rule_configs = rule_configs or {}

    def process_batch(self, batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not batch:
            return batch

        keyed_groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for index, paper in enumerate(batch):
            core = paper.get("core", {})
            title = core.get("title", "") if isinstance(core, Mapping) else ""
            authors = core.get("authors", []) if isinstance(core, Mapping) else []
            dedup_key = compute_dedup_key(str(title or ""), list(authors or []))
            paper["dedup_key"] = dedup_key
            keyed_groups.setdefault(dedup_key, []).append((index, paper))

        self._tag_internal_duplicates(keyed_groups)
        self._tag_external_duplicates(keyed_groups)
        return batch

    def _tag_internal_duplicates(
        self,
        keyed_groups: Mapping[str, list[tuple[int, dict[str, Any]]]],
    ) -> None:
        config = self.rule_configs.get(INTERNAL_DUP_RULE_ID)
        if not _is_rule_enabled(config):
            return

        severity = _resolve_severity(config)
        for dedup_key, indexed_papers in keyed_groups.items():
            if len(indexed_papers) <= 1:
                continue

            ranked = sorted(
                indexed_papers,
                key=lambda item: (
                    -_priority_score(item[1]),
                    _paper_identity(item[1], item[0]),
                ),
            )
            keeper_identity = _paper_identity(ranked[0][1], ranked[0][0])

            for index, paper in ranked[1:]:
                issue = _build_issue(
                    INTERNAL_DUP_RULE_ID,
                    (
                        "Duplicate within current batch for dedup_key="
                        f"{dedup_key}; retained paper={keeper_identity} by priority."
                    ),
                    severity,
                )
                _append_issue(paper, issue)

    def _tag_external_duplicates(
        self,
        keyed_groups: Mapping[str, list[tuple[int, dict[str, Any]]]],
    ) -> None:
        config = self.rule_configs.get(EXTERNAL_DUP_RULE_ID)
        if not _is_rule_enabled(config):
            return

        severity = _resolve_severity(config)
        dedup_keys = list(keyed_groups.keys())
        if not dedup_keys:
            return

        cursor: Iterable[dict[str, Any]] = self.paper_repo.find_many_cursor(
            {"dedup_key": {"$in": dedup_keys}},
            projection=["paper_id", "dedup_key"],
        )

        existing_by_key: dict[str, set[str]] = {}
        for row in cursor:
            existing_key = row.get("dedup_key")
            existing_paper_id = row.get("paper_id")
            if not existing_key or not existing_paper_id:
                continue
            existing_by_key.setdefault(str(existing_key), set()).add(str(existing_paper_id))

        for dedup_key, indexed_papers in keyed_groups.items():
            existing_ids = existing_by_key.get(dedup_key, set())
            if not existing_ids:
                continue
            for index, paper in indexed_papers:
                identity = _paper_identity(paper, index)
                if identity in existing_ids:
                    continue
                issue = _build_issue(
                    EXTERNAL_DUP_RULE_ID,
                    (
                        "Duplicate with existing repository records for dedup_key="
                        f"{dedup_key}."
                    ),
                    severity,
                )
                _append_issue(paper, issue)
