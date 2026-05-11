from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from skg_pipeline.tools.hitl.exporter import HITLExporter
from skg_pipeline.tools.hitl.rule_dict import RULE_DESCRIPTIONS
from skg_pipeline.tools.hitl.workspace import (
    EXPORT_MANIFEST_FILE,
    ensure_export_run_directory,
    resolve_export_csv_path,
    resolve_run_paths,
)


class _FakePaperRepo:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs
        self.calls: list[dict[str, Any]] = []

    def find_projections(
        self,
        query_filter: dict[str, Any],
        fields: list[str],
        batch_size: int = 100,
    ) -> list[dict[str, Any]]:
        self.calls.append(
            {"query_filter": query_filter, "fields": fields, "batch_size": batch_size},
        )
        # New filter uses module_failures.quality_gate.error_code == "QC_FAILED"
        # + error_type == "TERMINAL" + hitl_decision == None
        # Accept all docs that have the required structure
        def _matches(doc: dict[str, Any]) -> bool:
            gov = doc.get("governance", {}) or {}
            mf = gov.get("module_failures", {}) or {}
            qg = mf.get("quality_gate", {}) or {}
            if qg.get("error_code") != "QC_FAILED":
                return False
            if qg.get("error_type") != "TERMINAL":
                return False
            if gov.get("hitl_decision") is not None:
                return False
            return True

        return [doc for doc in self._docs if _matches(doc)]

    def find_many_cursor(
        self,
        query_filter: dict[str, Any],
        projection: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        del projection
        dedup_in = ((query_filter.get("dedup_key") or {}).get("$in")) if isinstance(query_filter.get("dedup_key"), dict) else None
        if not isinstance(dedup_in, list):
            return list(self._docs)
        allowed = set(dedup_in)
        return [doc for doc in self._docs if str(doc.get("dedup_key", "")) in allowed]


def _sample_doc(
    *,
    paper_id: str,
    dedup_key: str,
    qc_rules: list[str],
    governance_state: str = "QUARANTINED",
) -> dict[str, Any]:
    return {
        "paper_id": paper_id,
        "job_id": "job-01",
        "dedup_key": dedup_key,
        "core": {
            "title": f"title-{paper_id}",
            "abstract": f"abstract-{paper_id}",
            "submission_status": "SUBMITTED",
            "year": 2025,
            "authors": [{"name": "Alice"}],
            "keywords": ["ml", "nlp"],
        },
        "semantics": {"cso_topics": ["topic-a"]},
        "governance": {
            "state": governance_state,
            "module_failures": {
                "quality_gate": {
                    "error_code": "QC_FAILED",
                    "error_type": "TERMINAL",
                    "message": "Quality gate check failed",
                    "failed_at": "2026-01-01T00:00:00+00:00",
                },
            },
            "qc_issues": [
                {"rule_id": rid, "severity": "ERROR", "message": rid} for rid in qc_rules
            ],
        },
    }


def _read_export_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_flatten_document_serializes_arrays_and_multi_issues() -> None:
    repo = _FakePaperRepo([])
    exporter = HITLExporter(repo)  # type: ignore[arg-type]
    doc = _sample_doc(
        paper_id="p1",
        dedup_key="dup-a",
        qc_rules=["INT_REQ_TITLE", "CON_STD_LANG_EN"],
    )

    row = exporter._flatten_document(doc)

    assert row["core.authors_json"] == json.dumps([{"name": "Alice"}], ensure_ascii=False)
    assert row["core.keywords_json"] == json.dumps(["ml", "nlp"], ensure_ascii=False)
    assert row["semantics.cso_topics_json"] == json.dumps(["topic-a"], ensure_ascii=False)
    assert row["qc_issues_json"] == json.dumps(doc["governance"]["qc_issues"], ensure_ascii=False)
    assert json.loads(row["qc_issues_json"]) == doc["governance"]["qc_issues"]
    assert row["qc_issue_count"] == 2
    assert row["qc_rule_ids"] == "INT_REQ_TITLE|CON_STD_LANG_EN"
    assert row["qc_rule_descriptions"] == (
        f"{RULE_DESCRIPTIONS['INT_REQ_TITLE']}|{RULE_DESCRIPTIONS['CON_STD_LANG_EN']}"
    )
    assert row["dedup_peer_paper_ids"] == ""
    assert row["dedup_peer_states"] == ""
    assert row["dedup_group_size"] == 1
    assert row["core.publication_year"] == 2025
    assert row["hitl_action"] == ""
    assert row["resolved_rule_ids"] == ""
    assert row["hitl_note"] == ""


def test_flatten_document_serializes_datetime_in_qc_issues() -> None:
    repo = _FakePaperRepo([])
    exporter = HITLExporter(repo)  # type: ignore[arg-type]
    detected_at = datetime(2026, 4, 27, 10, 0, 0, tzinfo=UTC)
    doc = _sample_doc(
        paper_id="p1",
        dedup_key="dup-a",
        qc_rules=["INT_REQ_TITLE"],
    )
    doc["governance"]["qc_issues"][0]["detected_at"] = detected_at

    row = exporter._flatten_document(doc)
    parsed = json.loads(row["qc_issues_json"])

    assert parsed[0]["detected_at"] == detected_at.isoformat()


def test_export_queries_qc_failed_only(tmp_path: Path) -> None:
    repo = _FakePaperRepo([_sample_doc(paper_id="p1", dedup_key="d1", qc_rules=["R1"])])
    exporter = HITLExporter(repo)  # type: ignore[arg-type]
    csv_path = tmp_path / "quarantined.csv"

    count = exporter.export_to_csv(csv_path)

    assert count == 1
    assert repo.calls[0]["query_filter"] == {
        "governance.module_failures.quality_gate.error_code": "QC_FAILED",
        "governance.module_failures.quality_gate.error_type": "TERMINAL",
        "governance.hitl_decision": None,
    }


def test_export_sorts_by_dedup_key_then_qc_rule_ids(tmp_path: Path) -> None:
    docs = [
        _sample_doc(paper_id="p3", dedup_key="d2", qc_rules=["Z_RULE"]),
        _sample_doc(paper_id="p1", dedup_key="d1", qc_rules=["B_RULE"]),
        _sample_doc(paper_id="p2", dedup_key="d1", qc_rules=["A_RULE"]),
    ]
    repo = _FakePaperRepo(docs)
    exporter = HITLExporter(repo)  # type: ignore[arg-type]
    csv_path = tmp_path / "sorted.csv"

    exporter.export_to_csv(csv_path)

    rows = _read_export_rows(csv_path)
    assert [r["paper_id"] for r in rows] == ["p2", "p1", "p3"]
    assert [(r["dedup_key"], r["qc_rule_ids"]) for r in rows] == [
        ("d1", "A_RULE"),
        ("d1", "B_RULE"),
        ("d2", "Z_RULE"),
    ]


def test_export_enriches_dedup_peer_context_for_review(tmp_path: Path) -> None:
    docs = [
        _sample_doc(paper_id="keeper", dedup_key="dup-key", qc_rules=[]),
        _sample_doc(paper_id="loser", dedup_key="dup-key", qc_rules=["CNS_IDR_INTERNAL_DUP"]),
    ]
    docs[0]["governance"]["state"] = "QC_PASSED"
    docs[0]["governance"]["module_failures"] = {}  # QC_PASSED → no module_failures
    docs[1]["governance"]["state"] = "QUARANTINED"
    # docs[1] still has module_failures from _sample_doc default
    repo = _FakePaperRepo([docs[1], docs[0]])
    exporter = HITLExporter(repo)  # type: ignore[arg-type]
    csv_path = tmp_path / "quarantined.csv"

    exporter.export_to_csv(csv_path)

    rows = _read_export_rows(csv_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["paper_id"] == "loser"
    assert row["dedup_group_size"] == "2"
    assert row["dedup_peer_paper_ids"] == "keeper"
    assert row["dedup_peer_states"] == "QC_PASSED"


def test_export_writes_utf8_sig_and_override_csv_path(tmp_path: Path) -> None:
    paths = resolve_run_paths(workspace_root=tmp_path, dataset_key="dev_local")
    ensure_export_run_directory(paths)
    override_csv = tmp_path / "manual" / "quarantined.csv"
    resolved_csv = resolve_export_csv_path(paths, out_override=override_csv)
    repo = _FakePaperRepo([_sample_doc(paper_id="p1", dedup_key="d1", qc_rules=["R1"])])
    exporter = HITLExporter(repo)  # type: ignore[arg-type]

    exporter.export_to_csv(resolved_csv, run_paths=paths, source_connection_fingerprint="fp-1")

    first_bytes = override_csv.read_bytes()[:3]
    assert first_bytes == b"\xef\xbb\xbf"
    assert paths.export_manifest_path.exists()
    assert paths.default_export_csv_path.exists() is False
    assert (override_csv.parent / EXPORT_MANIFEST_FILE).exists() is False


def test_export_writes_manifest_in_canonical_run_folder(tmp_path: Path) -> None:
    paths = resolve_run_paths(workspace_root=tmp_path, dataset_key="dev_local")
    ensure_export_run_directory(paths)
    repo = _FakePaperRepo(
        [
            _sample_doc(paper_id="p1", dedup_key="d1", qc_rules=["R1"]),
            _sample_doc(paper_id="p2", dedup_key="d1", qc_rules=["R2"]),
        ],
    )
    exporter = HITLExporter(repo)  # type: ignore[arg-type]

    exporter.export_to_csv(
        paths.default_export_csv_path,
        run_paths=paths,
        source_connection_fingerprint="mongo_dev",
        notes="test run",
    )

    manifest = json.loads(paths.export_manifest_path.read_text(encoding="utf-8"))
    assert manifest["dataset_key"] == "dev_local"
    assert manifest["run_id"] == paths.run_id
    assert manifest["query_filter"] == {
        "governance.module_failures.quality_gate.error_code": "QC_FAILED",
        "governance.module_failures.quality_gate.error_type": "TERMINAL",
        "governance.hitl_decision": None,
    }
    assert manifest["record_count"] == 2
    assert manifest["export_format"] == "csv"
    assert manifest["source_connection_fingerprint"] == "mongo_dev"
    assert manifest["columns_schema_version"] == "v2"
    expected_checksum = hashlib.sha256(paths.default_export_csv_path.read_bytes()).hexdigest()
    assert manifest["source_artifact_sha256"] == expected_checksum
    assert manifest["notes"] == "test run"


def test_workspace_contract_no_overwrite_still_respected(tmp_path: Path) -> None:
    paths = resolve_run_paths(workspace_root=tmp_path, dataset_key="dev_local")
    ensure_export_run_directory(paths)
    repo = _FakePaperRepo([_sample_doc(paper_id="p1", dedup_key="d1", qc_rules=["R1"])])
    exporter = HITLExporter(repo)  # type: ignore[arg-type]

    exporter.export_to_csv(paths.default_export_csv_path, run_paths=paths)
    with pytest.raises(FileExistsError):
        exporter.export_to_csv(paths.default_export_csv_path, run_paths=paths)


def test_export_to_jsonl_writes_line_delimited_records(tmp_path: Path) -> None:
    repo = _FakePaperRepo([_sample_doc(paper_id="p1", dedup_key="d1", qc_rules=["INT_REQ_TITLE"])])
    exporter = HITLExporter(repo)  # type: ignore[arg-type]
    output_path = tmp_path / "quarantined.jsonl"

    count = exporter.export_to_file(output_path, file_format="jsonl")

    assert count == 1
    lines = [line for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["paper_id"] == "p1"
    assert payload["qc_rule_ids"] == "INT_REQ_TITLE"
    assert "qc_issues_json" not in payload
    assert isinstance(payload["qc_issues"], list)
    assert payload["qc_issues"][0]["rule_id"] == "INT_REQ_TITLE"
    assert "core.authors_json" not in payload
    assert "core.keywords_json" not in payload
    assert "semantics.cso_topics_json" not in payload
    assert payload["core.authors"] == [{"name": "Alice"}]
    assert payload["core.keywords"] == ["ml", "nlp"]
    assert payload["semantics.cso_topics"] == ["topic-a"]
    assert "dedup_peer_paper_ids" in payload
    assert "dedup_peer_states" in payload
    assert "dedup_group_size" in payload
