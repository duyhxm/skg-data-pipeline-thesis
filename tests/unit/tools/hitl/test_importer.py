from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from skg_pipeline.tools.hitl.importer import HITLImporter
from skg_pipeline.tools.hitl.workspace import IMPORT_SUMMARY_FILE, resolve_run_paths


class _FakePaperRepo:
    def __init__(self, projections: dict[str, dict[str, Any]]) -> None:
        self._projections = projections
        self.patches: list[dict[str, Any]] = []
        self.unset_calls: list[dict[str, Any]] = []

    def get_projection(self, paper_id: str, fields: list[str]) -> dict[str, Any] | None:
        del fields
        return self._projections.get(paper_id)

    def bulk_patch_blocks(self, patches: list[dict[str, Any]]) -> None:
        self.patches.extend(patches)

    @property
    def collection(self) -> "_FakeCollection":
        return _FakeCollection(self)


class _FakeCollection:
    """Fake collection to capture update_many calls from importer."""

    def __init__(self, repo: _FakePaperRepo) -> None:
        self._repo = repo

    def update_many(
        self,
        query_filter: dict[str, Any],
        update: dict[str, Any],
    ) -> None:
        self._repo.unset_calls.append({
            "query_filter": query_filter,
            "update": update,
        })


class _StatefulFakePaperRepo(_FakePaperRepo):
    def bulk_patch_blocks(self, patches: list[dict[str, Any]]) -> None:
        super().bulk_patch_blocks(patches)
        for patch in patches:
            paper_id = str(patch["paper_id"])
            blocks = patch["blocks"]
            current = self._projections.setdefault(paper_id, {})
            for block_name, block_payload in blocks.items():
                existing = current.get(block_name)
                if isinstance(existing, dict) and isinstance(block_payload, dict):
                    merged = dict(existing)
                    merged.update(block_payload)
                    current[block_name] = merged
                else:
                    current[block_name] = block_payload


def _mk_issue(rule_id: str, severity: str = "ERROR") -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "message": rule_id,
        "severity": severity,
        "detected_at_stage": "quality_gate",
        "detected_at": "2026-01-01T00:00:00+00:00",
    }


def _base_projection(state: str = "QUARANTINED") -> dict[str, Any]:
    governance: dict[str, Any] = {"state": state}
    if state == "QUARANTINED":
        governance["module_failures"] = {
            "quality_gate": {
                "error_code": "QC_FAILED",
                "error_type": "TERMINAL",
                "message": "Quality gate check failed",
                "failed_at": "2026-01-01T00:00:00+00:00",
            },
        }
    return {
        "governance": governance,
        "core": {
            "title": "Old title",
            "abstract": "Old abstract",
            "submission_status": "SUBMITTED",
            "year": 2025,
            "authors": [{"name": "Alice"}],
            "keywords": ["ml"],
        },
        "semantics": {"cso_topics": ["topic-old"]},
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _row(
    *,
    paper_id: str,
    dedup_key: str = "d1",
    issues: list[dict[str, Any]] | None = None,
    action: str = "KEEP",
    resolved_rule_ids: str = "",
    note: str = "",
    **extra: Any,
) -> dict[str, Any]:
    base = {
        "paper_id": paper_id,
        "dedup_key": dedup_key,
        "qc_issues_json": json.dumps(issues or []),
        "hitl_action": action,
        "resolved_rule_ids": resolved_rule_ids,
        "hitl_note": note,
    }
    base.update(extra)
    return base


def _run_paths_for_test(tmp_path: Path, run_id: str | None = None):
    return resolve_run_paths(
        workspace_root=tmp_path,
        dataset_key="dev_local",
        run_id=run_id,
    )


def test_import_skips_json_decode_error_row_without_crashing(tmp_path: Path) -> None:
    csv_path = tmp_path / "reviewed.csv"
    _write_csv(
        csv_path,
        [
            {
                "paper_id": "p_bad",
                    "dedup_key": "d_bad",
                "qc_issues_json": '{"broken": ]',
                "hitl_action": "KEEP",
                "resolved_rule_ids": "",
            },
            _row(
                paper_id="p_ok",
                    dedup_key="d_ok",
                issues=[_mk_issue("INT_REQ_TITLE")],
                resolved_rule_ids="INT_REQ_TITLE",
                note="ok",
            ),
        ],
    )
    repo = _FakePaperRepo({"p_bad": _base_projection(), "p_ok": _base_projection()})
    summary = HITLImporter(repo).import_from_csv(  # type: ignore[arg-type]
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path),
    )

    assert summary["patched_count"] == 1
    assert summary["skipped_validation_count"] == 1
    assert len(repo.patches) == 1
    assert repo.patches[0]["paper_id"] == "p_ok"


def test_import_drop_keep_fixed_payload_policy_expectations(tmp_path: Path) -> None:
    csv_path = tmp_path / "reviewed.csv"
    issues = [_mk_issue("INT_REQ_TITLE"), _mk_issue("CON_STD_LANG_EN")]
    _write_csv(
        csv_path,
        [
            _row(paper_id="p_drop", action="DROP", issues=issues, note="reject"),
            _row(
                paper_id="p_keep",
                action="KEEP",
                issues=[_mk_issue("INT_REQ_TITLE")],
                resolved_rule_ids="INT_REQ_TITLE",
                note="waive",
            ),
            _row(
                paper_id="p_fixed",
                action="FIXED",
                issues=[_mk_issue("INT_REQ_TITLE")],
                resolved_rule_ids="INT_REQ_TITLE",
                note="updated",
                **{"core.title": "New title"},
            ),
        ],
    )
    repo = _FakePaperRepo(
        {"p_drop": _base_projection(), "p_keep": _base_projection(), "p_fixed": _base_projection()}
    )
    summary = HITLImporter(repo).import_from_csv(  # type: ignore[arg-type]
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path),
    )

    assert summary["patched_count"] == 3
    patches_by_id = {item["paper_id"]: item["blocks"] for item in repo.patches}

    # DROP: keeps module_failures, writes hitl_decision, NO state/is_valid
    drop_governance = patches_by_id["p_drop"]["governance"]
    assert drop_governance["hitl_decision"]["decision"] == "DROP"
    assert "state" not in drop_governance
    assert "is_valid" not in drop_governance
    assert drop_governance["qc_issues"] == issues

    # KEEP: keeps module_failures, writes hitl_decision, NO state/is_valid, no data delta
    keep_governance = patches_by_id["p_keep"]["governance"]
    assert keep_governance["hitl_decision"]["decision"] == "KEEP"
    assert "state" not in keep_governance
    assert "is_valid" not in keep_governance
    assert "core" not in patches_by_id["p_keep"]
    assert "semantics" not in patches_by_id["p_keep"]
    assert "audit" not in patches_by_id["p_keep"]

    # FIXED: clears module_failures via $unset, writes hitl_decision, NO state/is_valid
    fixed_governance = patches_by_id["p_fixed"]["governance"]
    assert fixed_governance["hitl_decision"]["decision"] == "FIXED"
    assert "state" not in fixed_governance
    assert "is_valid" not in fixed_governance
    assert patches_by_id["p_fixed"]["core"]["title"] == "New title"
    # Verify $unset was called for the FIXED+0 ERROR case
    assert len(repo.unset_calls) == 1
    assert repo.unset_calls[0]["query_filter"] == {"paper_id": "p_fixed"}
    assert repo.unset_calls[0]["update"] == {"$unset": {"governance.module_failures.quality_gate": ""}}


def test_import_selective_multi_issue_resolution_and_remaining_error(tmp_path: Path) -> None:
    csv_path = tmp_path / "reviewed.csv"
    issues = [_mk_issue("INT_REQ_TITLE"), _mk_issue("CON_STD_LANG_EN"), _mk_issue("INT_REQ_ABSTRACT")]
    _write_csv(
        csv_path,
        [_row(paper_id="p1", action="FIXED", issues=issues, resolved_rule_ids="INT_REQ_TITLE")],
    )
    repo = _FakePaperRepo({"p1": _base_projection()})
    summary = HITLImporter(repo).import_from_csv(  # type: ignore[arg-type]
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path),
    )

    assert summary["patched_count"] == 1
    governance = repo.patches[0]["blocks"]["governance"]
    assert [issue["rule_id"] for issue in governance["qc_issues"]] == ["CON_STD_LANG_EN", "INT_REQ_ABSTRACT"]
    assert "state" not in governance
    assert "is_valid" not in governance
    # remaining_error_count > 0, so no $unset call
    assert len(repo.unset_calls) == 0


def test_import_skips_invalid_resolved_rule_ids_with_warning(tmp_path: Path) -> None:
    csv_path = tmp_path / "reviewed.csv"
    _write_csv(
        csv_path,
        [_row(paper_id="p1", issues=[_mk_issue("INT_REQ_TITLE")], resolved_rule_ids="INT_REQ_ABSTRACT")],
    )
    repo = _FakePaperRepo({"p1": _base_projection()})
    summary = HITLImporter(repo).import_from_csv(  # type: ignore[arg-type]
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path),
    )

    assert summary["patched_count"] == 0
    assert summary["skipped_validation_count"] == 1
    assert repo.patches == []
    assert any("unknown rules" in warning for warning in summary["warnings"])


def test_import_fixed_without_delta_and_without_valid_rules_is_skipped(tmp_path: Path) -> None:
    csv_path = tmp_path / "reviewed.csv"
    _write_csv(csv_path, [_row(paper_id="p1", action="FIXED", issues=[_mk_issue("INT_REQ_TITLE")])])
    repo = _FakePaperRepo({"p1": _base_projection()})
    summary = HITLImporter(repo).import_from_csv(  # type: ignore[arg-type]
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path),
    )

    assert summary["patched_count"] == 0
    assert summary["skipped_validation_count"] == 1
    assert any("requires data delta or resolved rules" in warning for warning in summary["warnings"])


def test_import_invalid_internal_dup_group_two_keepers_skips_group(tmp_path: Path) -> None:
    csv_path = tmp_path / "reviewed.csv"
    issue = _mk_issue("CNS_IDR_INTERNAL_DUP")
    _write_csv(
        csv_path,
        [
            _row(
                paper_id="p1",
                dedup_key="dup-1",
                issues=[issue],
                action="KEEP",
                resolved_rule_ids="CNS_IDR_INTERNAL_DUP",
            ),
            _row(
                paper_id="p2",
                dedup_key="dup-1",
                issues=[issue],
                action="FIXED",
                resolved_rule_ids="CNS_IDR_INTERNAL_DUP",
            ),
        ],
    )
    repo = _FakePaperRepo({"p1": _base_projection(), "p2": _base_projection()})
    summary = HITLImporter(repo).import_from_csv(  # type: ignore[arg-type]
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path),
    )

    assert summary["patched_count"] == 0
    assert summary["skipped_validation_count"] == 2
    assert repo.patches == []


def test_import_invalid_internal_dup_group_zero_keeper_skips_group(tmp_path: Path) -> None:
    csv_path = tmp_path / "reviewed.csv"
    issue = _mk_issue("CNS_IDR_INTERNAL_DUP")
    _write_csv(
        csv_path,
        [
            _row(paper_id="p1", dedup_key="dup-1", issues=[issue], action="DROP"),
            _row(paper_id="p2", dedup_key="dup-1", issues=[issue], action="SKIP"),
        ],
    )
    repo = _FakePaperRepo({"p1": _base_projection(), "p2": _base_projection()})
    summary = HITLImporter(repo).import_from_csv(  # type: ignore[arg-type]
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path),
    )

    assert summary["patched_count"] == 0
    assert summary["skipped_validation_count"] == 2
    assert repo.patches == []


def test_import_external_dup_keep_without_note_skips_with_warning(tmp_path: Path) -> None:
    csv_path = tmp_path / "reviewed.csv"
    _write_csv(
        csv_path,
        [_row(paper_id="p1", issues=[_mk_issue("CNS_IDR_EXTERNAL_DUP")], resolved_rule_ids="CNS_IDR_EXTERNAL_DUP")],
    )
    repo = _FakePaperRepo({"p1": _base_projection()})
    summary = HITLImporter(repo).import_from_csv(  # type: ignore[arg-type]
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path),
    )

    assert summary["patched_count"] == 0
    assert summary["skipped_validation_count"] == 1
    assert any("external-dup KEEP requires hitl_note" in warning for warning in summary["warnings"])


def test_import_concurrency_conflict_after_snapshot_skips_row(tmp_path: Path) -> None:
    csv_path = tmp_path / "reviewed.csv"
    _write_csv(
        csv_path,
        [_row(paper_id="p1", issues=[_mk_issue("INT_REQ_TITLE")], action="FIXED", resolved_rule_ids="INT_REQ_TITLE")],
    )
    repo = _FakePaperRepo({"p1": _base_projection(state="QC_PASSED")})
    summary = HITLImporter(repo).import_from_csv(  # type: ignore[arg-type]
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path),
    )

    assert summary["patched_count"] == 0
    assert summary["skipped_concurrency_count"] == 1
    assert repo.patches == []


def test_import_is_idempotent_on_second_run(tmp_path: Path) -> None:
    csv_path = tmp_path / "reviewed.csv"
    _write_csv(
        csv_path,
        [_row(paper_id="p1", issues=[_mk_issue("INT_REQ_TITLE")], resolved_rule_ids="INT_REQ_TITLE", note="done")],
    )
    repo = _StatefulFakePaperRepo({"p1": _base_projection()})
    importer = HITLImporter(repo)  # type: ignore[arg-type]

    first = importer.import_from_csv(
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path),
    )
    second = importer.import_from_csv(
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path),
    )

    assert first["patched_count"] == 1
    assert second["patched_count"] == 0
    assert second["skipped_concurrency_count"] == 1
    assert len(repo.patches) == 1


def test_import_partial_batch_resilience_conflict_does_not_block_valid_row(tmp_path: Path) -> None:
    csv_path = tmp_path / "reviewed.csv"
    _write_csv(
        csv_path,
        [
            _row(
                paper_id="p_conflict",
                issues=[_mk_issue("INT_REQ_TITLE")],
                action="FIXED",
                resolved_rule_ids="INT_REQ_TITLE",
            ),
            _row(
                paper_id="p_ok",
                issues=[_mk_issue("INT_REQ_TITLE")],
                action="FIXED",
                resolved_rule_ids="INT_REQ_TITLE",
                **{"core.title": "New title"},
            ),
        ],
    )
    repo = _FakePaperRepo({"p_conflict": _base_projection(state="QC_PASSED"), "p_ok": _base_projection()})
    summary = HITLImporter(repo).import_from_csv(  # type: ignore[arg-type]
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path),
    )

    assert summary["patched_count"] == 1
    assert summary["skipped_concurrency_count"] == 1
    assert len(repo.patches) == 1
    assert repo.patches[0]["paper_id"] == "p_ok"


def test_import_summary_counters_and_canonical_path_contract(tmp_path: Path) -> None:
    run_id = "hitl_20260427_090000_deadbeef"
    csv_path = tmp_path / "datasets" / "dev_local" / "exports" / run_id / "reviewed.csv"
    _write_csv(
        csv_path,
        [
            _row(
                paper_id="p_ok",
                issues=[_mk_issue("INT_REQ_TITLE")],
                action="FIXED",
                resolved_rule_ids="INT_REQ_TITLE",
                **{"core.title": "New title"},
            ),
            _row(
                paper_id="p_conflict",
                issues=[_mk_issue("INT_REQ_TITLE")],
                action="FIXED",
                resolved_rule_ids="INT_REQ_TITLE",
            ),
            _row(
                paper_id="p_invalid",
                issues=[_mk_issue("INT_REQ_TITLE")],
                action="FIXED",
            ),
        ],
    )
    repo = _FakePaperRepo(
        {
            "p_ok": _base_projection(),
            "p_conflict": _base_projection(state="QC_PASSED"),
            "p_invalid": _base_projection(),
        }
    )
    summary = HITLImporter(repo).import_from_csv(  # type: ignore[arg-type]
        csv_path,
        reviewer="reviewer-a",
        run_paths=_run_paths_for_test(tmp_path, run_id=run_id),
    )

    assert summary["patched_count"] == 1
    assert summary["skipped_count"] == 2
    assert summary["skipped_concurrency_count"] == 1
    assert summary["skipped_validation_count"] == 1

    summary_path = tmp_path / "datasets" / "dev_local" / "imports" / run_id / IMPORT_SUMMARY_FILE
    assert summary_path.exists()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["patched_count"] == 1
    assert payload["import_format"] == "csv"
    assert payload["skipped_count"] == 2
    assert payload["skipped_concurrency_count"] == 1
    assert payload["skipped_validation_count"] == 1


def test_import_jsonl_supports_mixed_valid_and_invalid_lines(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "reviewed.jsonl"
    _write_jsonl(
        jsonl_path,
        [
            {
                "paper_id": "p_ok",
                "dedup_key": "d1",
                "hitl_action": "FIXED",
                "resolved_rule_ids": "INT_REQ_TITLE",
                "hitl_note": "",
                "core.title": "New title",
                "qc_issues": [_mk_issue("INT_REQ_TITLE")],
                "core.authors": [{"name": "Alice"}, {"name": "Bob"}],
                "core.keywords": ["ml", "nlp"],
                "semantics.cso_topics": ["topic-new"],
            }
        ],
    )
    with jsonl_path.open("a", encoding="utf-8") as handle:
        handle.write("{broken-jsonl\n")

    repo = _FakePaperRepo({"p_ok": _base_projection()})
    summary = HITLImporter(repo).import_from_file(  # type: ignore[arg-type]
        jsonl_path,
        reviewer="reviewer-a",
        file_format="jsonl",
        run_paths=_run_paths_for_test(tmp_path),
    )

    assert summary["patched_count"] == 1
    assert summary["skipped_validation_count"] == 1
    patched = repo.patches[0]["blocks"]
    assert patched["core"]["authors"] == [{"name": "Alice"}, {"name": "Bob"}]
    assert patched["core"]["keywords"] == ["ml", "nlp"]
    assert patched["semantics"]["cso_topics"] == ["topic-new"]
