"""Validation worker for stage-3 quality gate."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel

from skg_pipeline.contracts.models.enums import QCIssueSeverityEnum
from skg_pipeline.modules.stage3_quality_gate.quality_assurance.deduplicator import (
    Deduplicator,
)
from skg_pipeline.modules.stage3_quality_gate.quality_assurance.rules import (
    validate_content,
    validate_integrity,
    validate_schema,
)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _resolve_rules_config(config: Mapping[str, Any]) -> Mapping[str, Mapping[str, Any]]:
    rules = config.get("rules")
    if not isinstance(rules, Mapping):
        return {}
    return {
        str(rule_id): rule_cfg
        for rule_id, rule_cfg in rules.items()
        if isinstance(rule_cfg, Mapping)
    }


def _resolve_run_id(config: Mapping[str, Any]) -> str | None:
    candidates: list[Any] = [
        config.get("run_id"),
        config.get("last_updated_by_run_id"),
    ]
    run_context = config.get("run_context")
    if isinstance(run_context, Mapping):
        candidates.extend(
            [
                run_context.get("run_id"),
                run_context.get("last_updated_by_run_id"),
            ]
        )
    for candidate in candidates:
        if candidate is None:
            continue
        text = str(candidate).strip()
        if text:
            return text
    return None


def _issue_severity(issue: Any) -> QCIssueSeverityEnum | None:
    severity = getattr(issue, "severity", None)
    if severity is None and isinstance(issue, Mapping):
        severity = issue.get("severity")
    if isinstance(severity, QCIssueSeverityEnum):
        return severity
    if severity is None:
        return None
    try:
        return QCIssueSeverityEnum(str(severity).upper().strip())
    except ValueError:
        return None


def _serialize_qc_issues(issues: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for issue in issues:
        if isinstance(issue, BaseModel):
            serialized.append(issue.model_dump(exclude_none=True))
            continue
        if isinstance(issue, Mapping):
            serialized.append(dict(issue))
    return serialized


def process_batch(
    batch_data: list,
    config: dict,
    paper_repo: Any,
) -> list[dict]:
    """Run deduplication + rule checks and build patch-ready payloads."""
    if not batch_data:
        return []

    resolved_config = _as_mapping(config)
    rule_configs = _resolve_rules_config(resolved_config)
    run_id = _resolve_run_id(resolved_config)

    deduplicator = Deduplicator(paper_repo=paper_repo, rule_configs=rule_configs)
    enriched_batch = deduplicator.process_batch(batch_data)

    patch_payloads: list[dict[str, Any]] = []
    now_utc = datetime.now(timezone.utc)

    for paper in enriched_batch:
        paper_map = _as_mapping(paper)
        paper_id = str(paper_map.get("paper_id") or "")
        core = _as_mapping(paper_map.get("core"))
        governance = _as_mapping(paper_map.get("governance"))

        combined_issues: list[Any] = []
        existing_qc_issues = governance.get("qc_issues")
        if isinstance(existing_qc_issues, list):
            combined_issues.extend(existing_qc_issues)

        combined_issues.extend(validate_integrity(core, rule_configs))
        combined_issues.extend(validate_schema(core, rule_configs))
        combined_issues.extend(validate_content(core, rule_configs))

        has_error = any(
            _issue_severity(issue) == QCIssueSeverityEnum.ERROR
            for issue in combined_issues
        )

        governance_payload = {
            "qc_issues": _serialize_qc_issues(combined_issues),
            "qc_checked_at": now_utc,
        }
        audit_payload: dict[str, Any] = {
            "last_updated_at": now_utc,
        }
        if run_id:
            audit_payload["last_updated_by_run_id"] = run_id

        patch_payloads.append(
            {
                "paper_id": paper_id,
                "qc_passed": not has_error,
                "blocks": {
                    "dedup_key": paper_map.get("dedup_key"),
                    "governance": governance_payload,
                    "audit": audit_payload,
                },
            }
        )

    return patch_payloads
