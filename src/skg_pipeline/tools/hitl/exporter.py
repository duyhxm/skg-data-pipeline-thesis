"""Exporter skeleton for HITL quarantine CSV generation."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.tools.hitl.rule_dict import RULE_DESCRIPTIONS
from skg_pipeline.tools.hitl.workspace import (
    HitlRunPaths,
    normalize_file_format,
    write_export_manifest,
)


class HITLExporter:
    """Export QC_FAILED papers to reviewer-friendly CSV artifacts."""

    QUERY_FILTER: dict[str, str | None] = {
        "governance.module_failures.quality_gate.error_code": "QC_FAILED",
        "governance.module_failures.quality_gate.error_type": "TERMINAL",
        "governance.hitl_decision": None,
    }
    COLUMNS_SCHEMA_VERSION = "v2"

    def __init__(self, paper_repo: PaperRepository) -> None:
        self.paper_repo = paper_repo

    def export_to_csv(
        self,
        output_path: Path,
        job_id: str | None = None,
        *,
        run_paths: HitlRunPaths | None = None,
        source_connection_fingerprint: str = "unknown",
        notes: str | None = None,
    ) -> int:
        return self.export_to_file(
            output_path,
            file_format="csv",
            job_id=job_id,
            run_paths=run_paths,
            source_connection_fingerprint=source_connection_fingerprint,
            notes=notes,
        )

    def export_to_file(
        self,
        output_path: Path,
        *,
        file_format: str,
        job_id: str | None = None,
        run_paths: HitlRunPaths | None = None,
        source_connection_fingerprint: str = "unknown",
        notes: str | None = None,
    ) -> int:
        """Export records to csv/jsonl and return row count."""
        normalized_format = normalize_file_format(file_format)
        rows = [
            self._flatten_document(doc)
            for doc in self.paper_repo.find_projections(self.QUERY_FILTER, fields=[], batch_size=100)
        ]
        rows = self._enrich_dedup_context(rows)
        del job_id  # Reserved for future manifest enrichment.
        rows = self._sorted_rows(rows)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if normalized_format == "csv":
            frame = pd.DataFrame(rows)
            if frame.empty:
                frame = pd.DataFrame(columns=self._column_order())
            else:
                frame = frame.reindex(columns=self._column_order())
            frame.to_csv(output_path, index=False, encoding="utf-8-sig")
        else:
            self._write_jsonl(output_path, rows)

        if run_paths is not None:
            write_export_manifest(
                run_paths,
                query_filter=self.QUERY_FILTER,
                record_count=int(len(rows)),
                columns_schema_version=self.COLUMNS_SCHEMA_VERSION,
                export_format=normalized_format,
                source_export_path=output_path,
                source_connection_fingerprint=source_connection_fingerprint,
                source_artifact_sha256=self._sha256_file(output_path),
                notes=notes,
            )
        return int(len(rows))

    def _flatten_document(self, doc: dict[str, Any]) -> dict[str, Any]:
        """Flatten one paper document into CSV-compatible fields."""
        core = self._as_dict(doc.get("core"))
        semantics = self._as_dict(doc.get("semantics"))
        governance = self._as_dict(doc.get("governance"))
        qc_issues = self._as_list(governance.get("qc_issues"))
        qc_rule_ids = "|".join(
            str(issue.get("rule_id", "")).strip()
            for issue in qc_issues
            if str(issue.get("rule_id", "")).strip()
        )
        qc_rule_descriptions = "|".join(
            RULE_DESCRIPTIONS.get(rule_id, f"Unknown rule: {rule_id}")
            for rule_id in qc_rule_ids.split("|")
            if rule_id
        )
        return {
            "paper_id": doc.get("paper_id", ""),
            "job_id": doc.get("job_id", ""),
            "dedup_key": doc.get("dedup_key", ""),
            "governance_state": governance.get("state", ""),
            "qc_issue_count": len(qc_issues),
            "qc_rule_ids": qc_rule_ids,
            "qc_rule_descriptions": qc_rule_descriptions,
            "dedup_peer_paper_ids": "",
            "dedup_peer_states": "",
            "dedup_group_size": 1,
            "qc_issues_json": json.dumps(
                qc_issues,
                ensure_ascii=False,
                default=self._json_default,
            ),
            "core.title": core.get("title"),
            "core.abstract": core.get("abstract"),
            "core.submission_status": core.get("submission_status"),
            "core.publication_year": core.get("year"),
            "core.authors_json": json.dumps(
                self._as_list(core.get("authors")),
                ensure_ascii=False,
            ),
            "core.keywords_json": json.dumps(
                self._as_list(core.get("keywords")),
                ensure_ascii=False,
            ),
            "semantics.cso_topics_json": json.dumps(
                self._as_list(semantics.get("cso_topics")),
                ensure_ascii=False,
            ),
            "hitl_action": "",
            "resolved_rule_ids": "",
            "hitl_note": "",
        }

    def _enrich_dedup_context(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        dedup_keys = {str(row.get("dedup_key", "")).strip() for row in rows if str(row.get("dedup_key", "")).strip()}
        if not dedup_keys:
            return rows

        cursor = self.paper_repo.find_many_cursor(
            {"dedup_key": {"$in": sorted(dedup_keys)}},
            projection=["paper_id", "dedup_key", "governance.state"],
        )
        grouped: dict[str, list[tuple[str, str]]] = {}
        for doc in cursor:
            key = str(doc.get("dedup_key", "")).strip()
            paper_id = str(doc.get("paper_id", "")).strip()
            if not key or not paper_id:
                continue
            state = str(((doc.get("governance") or {}).get("state")) or "")
            grouped.setdefault(key, []).append((paper_id, state))

        for row in rows:
            key = str(row.get("dedup_key", "")).strip()
            current_id = str(row.get("paper_id", "")).strip()
            members = grouped.get(key, [])
            peers = [(paper_id, state) for paper_id, state in members if paper_id != current_id]
            row["dedup_group_size"] = max(1, len(members)) if members else 1
            row["dedup_peer_paper_ids"] = "|".join(paper_id for paper_id, _ in peers)
            row["dedup_peer_states"] = "|".join(state for _, state in peers if state)
        return rows

    @staticmethod
    def _as_dict(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        return {}

    @staticmethod
    def _as_list(value: Any) -> list[Any]:
        if isinstance(value, list):
            return value
        return []

    @staticmethod
    def _column_order() -> list[str]:
        return [
            "paper_id",
            "job_id",
            "dedup_key",
            "governance_state",
            "qc_issue_count",
            "qc_rule_ids",
            "qc_rule_descriptions",
            "dedup_peer_paper_ids",
            "dedup_peer_states",
            "dedup_group_size",
            "qc_issues_json",
            "core.title",
            "core.abstract",
            "core.submission_status",
            "core.publication_year",
            "core.authors_json",
            "core.keywords_json",
            "semantics.cso_topics_json",
            "hitl_action",
            "resolved_rule_ids",
            "hitl_note",
        ]

    def _sorted_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        frame = pd.DataFrame(rows)
        frame = frame.sort_values(
            by=["dedup_key", "qc_rule_ids"],
            kind="stable",
            na_position="last",
        )
        frame = frame.reindex(columns=self._column_order())
        return frame.to_dict(orient="records")

    def _write_jsonl(self, output_path: Path, rows: list[dict[str, Any]]) -> None:
        with output_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                jsonl_row = self._to_jsonl_row(row)
                handle.write(
                    json.dumps(
                        jsonl_row,
                        ensure_ascii=False,
                        default=self._json_default,
                    )
                    + "\n"
                )

    @staticmethod
    def _to_jsonl_row(row: dict[str, Any]) -> dict[str, Any]:
        """Convert CSV-oriented flat row into JSONL-native review payload."""
        converted = dict(row)
        qc_issues_text = str(converted.pop("qc_issues_json", "[]") or "[]")
        try:
            converted["qc_issues"] = json.loads(qc_issues_text)
        except json.JSONDecodeError:
            converted["qc_issues"] = []
        authors_text = str(converted.pop("core.authors_json", "[]") or "[]")
        keywords_text = str(converted.pop("core.keywords_json", "[]") or "[]")
        topics_text = str(converted.pop("semantics.cso_topics_json", "[]") or "[]")
        try:
            converted["core.authors"] = json.loads(authors_text)
        except json.JSONDecodeError:
            converted["core.authors"] = []
        try:
            converted["core.keywords"] = json.loads(keywords_text)
        except json.JSONDecodeError:
            converted["core.keywords"] = []
        try:
            converted["semantics.cso_topics"] = json.loads(topics_text)
        except json.JSONDecodeError:
            converted["semantics.cso_topics"] = []
        return converted

    @staticmethod
    def _json_default(value: Any) -> Any:
        if isinstance(value, (datetime, date)):
            return value.isoformat()
        raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")

    @staticmethod
    def _sha256_file(path: Path) -> str:
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

