from __future__ import annotations

from datetime import datetime, timezone

from skg_pipeline.modules.stage3_quality_gate.quality_assurance.worker import process_batch


def _rule(enabled: bool, severity: str, **extra) -> dict[str, object]:
    return {"enabled": enabled, "severity": severity, **extra}


def _rules_config(*, warning_only: bool) -> dict[str, dict[str, object]]:
    error_or_warning = "WARNING" if warning_only else "ERROR"
    return {
        "INT_REQ_TITLE": _rule(True, "ERROR"),
        "INT_REQ_ABSTRACT": _rule(True, "WARNING"),
        "INT_REQ_AUTHORS": _rule(True, "ERROR"),
        "SCH_DOM_SUBMISSION_STATUS": _rule(False, "ERROR"),
        "SCH_RNG_DATE": _rule(False, "WARNING"),
        "SCH_CARD_AUTHOR_COUNT": _rule(False, "WARNING"),
        "CON_SAN_MOJIBAKE": _rule(False, "WARNING", error_threshold=0.6),
        "CON_SAN_SPECIAL_CHAR": _rule(False, "WARNING", error_threshold=0.7),
        "CON_SAN_CONFUSABLE": _rule(False, "WARNING", error_threshold=0.7),
        "CON_STD_LANG_EN": _rule(False, "ERROR"),
        "CNS_IDR_INTERNAL_DUP": _rule(True, error_or_warning),
        "CNS_IDR_EXTERNAL_DUP": _rule(False, "ERROR"),
    }


class _FakePaperRepo:
    def __init__(self, docs: list[dict[str, str]]):
        self._docs = docs

    def find_many_cursor(self, query: dict, projection: list[str] | None = None):
        del projection
        keys = set(query.get("dedup_key", {}).get("$in", []))
        return [doc for doc in self._docs if doc.get("dedup_key") in keys]


def test_process_batch_sets_dedup_key_and_quarantines_when_error_issue_present():
    repo = _FakePaperRepo([])
    payloads = process_batch(
        batch_data=[
            {
                "paper_id": "paper-a",
                "core": {
                    "title": "Duplicate Candidate",
                    "abstract": "This paper presents a method.",
                    "authors": ["Alice", "Bob"],
                    "submission_status": "oral",
                },
                "governance": {},
            },
            {
                "paper_id": "paper-b",
                "core": {
                    "title": "duplicate candidate",
                    "abstract": "This paper presents a method.",
                    "authors": ["Bob", "Alice"],
                    "submission_status": "poster",
                },
                "governance": {},
            },
        ],
        config={"rules": _rules_config(warning_only=False), "run_id": "run-123"},
        paper_repo=repo,
    )

    assert len(payloads) == 2
    first_blocks = payloads[0]["blocks"]
    second_blocks = payloads[1]["blocks"]
    assert isinstance(first_blocks["dedup_key"], str)
    assert first_blocks["dedup_key"] == second_blocks["dedup_key"]
    assert payloads[0]["qc_passed"] is True
    assert payloads[1]["qc_passed"] is False
    assert second_blocks["audit"]["last_updated_by_run_id"] == "run-123"
    assert all(
        isinstance(item, dict)
        for item in second_blocks["governance"]["qc_issues"]
    )


def test_process_batch_warning_only_issues_pass_quality_gate():
    repo = _FakePaperRepo([])
    payloads = process_batch(
        batch_data=[
            {
                "paper_id": "paper-warning",
                "core": {
                    "title": "Shared title",
                    "abstract": "A valid english abstract with the model.",
                    "authors": ["Alice", "Bob"],
                    "submission_status": "oral",
                },
                "governance": {},
            },
            {
                "paper_id": "paper-warning-2",
                "core": {
                    "title": "shared title",
                    "abstract": "A valid english abstract with the model.",
                    "authors": ["Bob", "Alice"],
                    "submission_status": "poster",
                },
                "governance": {},
            },
        ],
        config={"rules": _rules_config(warning_only=True)},
        paper_repo=repo,
    )

    assert len(payloads) == 2
    for payload in payloads:
        assert payload["qc_passed"] is True


def test_process_batch_sets_governance_and_audit_timestamps_and_run_context():
    repo = _FakePaperRepo([])
    payloads = process_batch(
        batch_data=[
            {
                "paper_id": "paper-time",
                "core": {
                    "title": "A title",
                    "abstract": "This abstract is english and has the model.",
                    "authors": ["Alice"],
                },
            }
        ],
        config={
            "rules": _rules_config(warning_only=True),
            "run_context": {"run_id": "run-from-context"},
        },
        paper_repo=repo,
    )

    blocks = payloads[0]["blocks"]
    governance_checked_at = blocks["governance"]["qc_checked_at"]
    audit_updated_at = blocks["audit"]["last_updated_at"]
    assert isinstance(governance_checked_at, datetime)
    assert isinstance(audit_updated_at, datetime)
    assert governance_checked_at.tzinfo == timezone.utc
    assert audit_updated_at.tzinfo == timezone.utc
    assert blocks["audit"]["last_updated_by_run_id"] == "run-from-context"


def test_process_batch_serializes_existing_mapping_qc_issues():
    repo = _FakePaperRepo([])
    payloads = process_batch(
        batch_data=[
            {
                "paper_id": "paper-existing-issues",
                "core": {
                    "title": "A title",
                    "abstract": "A valid english abstract with the model.",
                    "authors": ["Alice"],
                },
                "governance": {
                    "qc_issues": [
                        {
                            "rule_id": "PRE_EXISTING",
                            "message": "existing issue",
                            "severity": "WARNING",
                            "detected_at_stage": "quality_gate",
                            "detected_at": datetime.now(timezone.utc),
                        }
                    ]
                },
            }
        ],
        config={"rules": _rules_config(warning_only=True)},
        paper_repo=repo,
    )

    qc_issues = payloads[0]["blocks"]["governance"]["qc_issues"]
    assert isinstance(qc_issues, list)
    assert qc_issues
    assert all(isinstance(item, dict) for item in qc_issues)
