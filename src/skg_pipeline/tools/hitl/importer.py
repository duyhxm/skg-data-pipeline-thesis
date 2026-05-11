"""Importer for reviewed HITL CSV patches."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from skg_pipeline.contracts.models.paper_blocks.governance import HITLDecision
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.tools.hitl.workspace import (
    HitlRunPaths,
    normalize_file_format,
    resolve_import_run_id,
    resolve_run_paths,
    write_import_summary,
)


class HITLImporter:
    """Import reviewed HITL CSV rows and prepare block patches."""

    INTERNAL_DUP_RULE = "CNS_IDR_INTERNAL_DUP"
    EXTERNAL_DUP_RULE = "CNS_IDR_EXTERNAL_DUP"
    VALID_ACTIONS = {"FIXED", "KEEP", "DROP", "SKIP"}

    def __init__(self, paper_repo: PaperRepository) -> None:
        self.paper_repo = paper_repo

    def import_from_csv(
        self,
        input_path: Path,
        reviewer: str,
        *,
        run_paths: HitlRunPaths | None = None,
    ) -> dict[str, Any]:
        return self.import_from_file(
            input_path,
            reviewer,
            file_format="csv",
            run_paths=run_paths,
        )

    def import_from_file(
        self,
        input_path: Path,
        reviewer: str,
        *,
        file_format: str,
        run_paths: HitlRunPaths | None = None,
    ) -> dict[str, Any]:
        """Import rows from csv/jsonl and return summary counters/warnings."""
        normalized_format = normalize_file_format(file_format)
        rows = self._load_rows(input_path, normalized_format)
        grouped = self._group_rows_by_dedup_key(rows)

        patches: list[dict[str, Any]] = []
        warnings: list[str] = []
        skipped_concurrency_count = 0
        skipped_validation_count = 0
        skipped_count = 0

        for group_key, group_rows in grouped.items():
            if not self._validate_internal_dedup_group(group_rows):
                skipped = len(group_rows)
                skipped_count += skipped
                skipped_validation_count += skipped
                warnings.append(f"Skipped dedup group `{group_key}` due to internal-dup keeper violation.")
                continue

            for row in group_rows:
                result = self._evaluate_row(row, reviewer)
                if result is None:
                    skipped_count += 1
                    continue
                if result.get("skip_reason") == "concurrency":
                    skipped_count += 1
                    skipped_concurrency_count += 1
                    warnings.extend(result.get("warnings", []))
                    continue
                if result.get("skip_reason") == "validation":
                    skipped_count += 1
                    skipped_validation_count += 1
                    warnings.extend(result.get("warnings", []))
                    continue
                patches.append({"paper_id": result["paper_id"], "blocks": result["blocks"]})
                warnings.extend(result.get("warnings", []))

        if patches:
            self.paper_repo.bulk_patch_blocks(patches)

        summary = {
            "patched_count": len(patches),
            "skipped_count": skipped_count,
            "skipped_concurrency_count": skipped_concurrency_count,
            "skipped_validation_count": skipped_validation_count,
            "warnings": warnings,
        }
        self._write_summary(
            input_path=input_path,
            reviewer=reviewer,
            summary=summary,
            import_format=normalized_format,
            run_paths=run_paths,
        )
        return summary

    def _load_rows(self, input_path: Path, file_format: str) -> list[dict[str, Any]]:
        if file_format == "csv":
            frame = pd.read_csv(input_path, encoding="utf-8-sig")
            return frame.to_dict(orient="records")

        rows: list[dict[str, Any]] = []
        with input_path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    rows.append(
                        {
                            "paper_id": f"__INVALID_JSONL_LINE_{line_no}__",
                            "dedup_key": f"__INVALID_JSONL_LINE_{line_no}__",
                            "qc_issues_json": '{"broken": ]',
                            "hitl_action": "KEEP",
                            "resolved_rule_ids": "",
                            "hitl_note": "",
                        }
                    )
                    continue
                if not isinstance(parsed, dict):
                    rows.append(
                        {
                            "paper_id": f"__INVALID_JSONL_ROW_{line_no}__",
                            "dedup_key": f"__INVALID_JSONL_ROW_{line_no}__",
                            "qc_issues_json": '{"broken": ]',
                            "hitl_action": "KEEP",
                            "resolved_rule_ids": "",
                            "hitl_note": "",
                        }
                    )
                    continue
                self._normalize_jsonl_row(parsed)
                rows.append(parsed)
        return rows

    def _normalize_jsonl_row(self, row: dict[str, Any]) -> None:
        """Normalize JSONL-native fields back into importer expected shape."""
        if "qc_issues_json" not in row and "qc_issues" in row:
            row["qc_issues_json"] = json.dumps(row.get("qc_issues"), ensure_ascii=False)
        if "core.authors_json" not in row and "core.authors" in row:
            row["core.authors_json"] = json.dumps(row.get("core.authors"), ensure_ascii=False)
        if "core.keywords_json" not in row and "core.keywords" in row:
            row["core.keywords_json"] = json.dumps(row.get("core.keywords"), ensure_ascii=False)
        if "semantics.cso_topics_json" not in row and "semantics.cso_topics" in row:
            row["semantics.cso_topics_json"] = json.dumps(
                row.get("semantics.cso_topics"),
                ensure_ascii=False,
            )

    def _evaluate_row(self, row: dict[str, Any], reviewer: str) -> dict[str, Any] | None:
        """Evaluate one reviewed row and return patch payload if any."""
        paper_id = str(row.get("paper_id", "")).strip()
        if not paper_id:
            return {"skip_reason": "validation", "warnings": ["Skipped row with empty paper_id."]}

        action = self._normalize_action(row.get("hitl_action"))
        if action in {"", "SKIP"}:
            return None
        if action not in self.VALID_ACTIONS:
            return {
                "skip_reason": "validation",
                "warnings": [f"Skipped `{paper_id}` due to invalid action `{action}`."],
            }

        qc_issues = self._parse_issues_json(row.get("qc_issues_json"))
        if qc_issues is None:
            return {
                "skip_reason": "validation",
                "warnings": [f"Skipped `{paper_id}` due to invalid qc_issues_json."],
            }
        rule_ids_in_row = {str(issue.get("rule_id", "")).strip() for issue in qc_issues if issue.get("rule_id")}

        resolved_rule_ids = self._parse_resolved_rule_ids(row.get("resolved_rule_ids"))
        if not resolved_rule_ids.issubset(rule_ids_in_row):
            return {
                "skip_reason": "validation",
                "warnings": [f"Skipped `{paper_id}` because resolved_rule_ids contain unknown rules."],
            }

        projection = self.paper_repo.get_projection(
            paper_id,
            fields=["governance.module_failures", "governance.hitl_decision", "core", "semantics"],
        )
        if not projection:
            return {
                "skip_reason": "validation",
                "warnings": [f"Skipped `{paper_id}` because paper does not exist."],
            }
        governance_data = self._as_dict(projection.get("governance"))
        mf = self._as_dict(governance_data.get("module_failures", {}))
        qg = self._as_dict(mf.get("quality_gate", {}))
        already_processed = (
            qg.get("error_type") != "TERMINAL"
            or governance_data.get("hitl_decision") is not None
        )
        if already_processed:
            return {
                "skip_reason": "concurrency",
                "warnings": [f"Skipped `{paper_id}` due to concurrency (module_failures already resolved or hitl_decision exists)."],
            }

        note = self._clean_optional_text(row.get("hitl_note"))
        if (
            action == "KEEP"
            and self.EXTERNAL_DUP_RULE in rule_ids_in_row
            and not note
        ):
            return {
                "skip_reason": "validation",
                "warnings": [f"Skipped `{paper_id}` because external-dup KEEP requires hitl_note."],
            }

        current_core = self._as_dict(projection.get("core"))
        current_semantics = self._as_dict(projection.get("semantics"))
        core_patch, semantics_patch = self._build_data_delta_patches(row, current_core, current_semantics)

        if action == "FIXED" and not resolved_rule_ids and not core_patch and not semantics_patch:
            return {
                "skip_reason": "validation",
                "warnings": [f"Skipped `{paper_id}` because FIXED requires data delta or resolved rules."],
            }

        governance_patch: dict[str, Any] = {
            "hitl_decision": HITLDecision(
                decision=action,
                reviewer=reviewer,
                timestamp=datetime.now(tz=UTC),
                notes=note,
            ).model_dump(),
            "qc_checked_at": datetime.now(tz=UTC),
        }

        if action == "DROP":
            # Keep module_failures.quality_gate = TERMINAL (paper stays isolated)
            governance_patch["qc_issues"] = qc_issues
        else:
            remaining_issues = [
                issue for issue in qc_issues if str(issue.get("rule_id", "")).strip() not in resolved_rule_ids
            ]
            remaining_error_count = sum(
                1 for issue in remaining_issues if str(issue.get("severity", "")).upper() == "ERROR"
            )
            governance_patch["qc_issues"] = remaining_issues
            # FIXED + 0 remaining ERROR: clear module_failures.quality_gate via $unset
            if action == "FIXED" and remaining_error_count == 0:
                self.paper_repo.collection.update_many(
                    {"paper_id": paper_id},
                    {"$unset": {"governance.module_failures.quality_gate": ""}},
                )

        blocks: dict[str, Any] = {"governance": governance_patch}
        if core_patch:
            blocks["core"] = core_patch
        if semantics_patch:
            blocks["semantics"] = semantics_patch
        return {"paper_id": paper_id, "blocks": blocks, "warnings": []}

    def _group_rows_by_dedup_key(self, rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            key = self._normalize_dedup_key(row.get("dedup_key"))
            grouped.setdefault(key, []).append(row)
        return grouped

    def _validate_internal_dedup_group(self, rows: list[dict[str, Any]]) -> bool:
        group_has_internal_dup = False
        keepers = 0
        for row in rows:
            issues = self._parse_issues_json(row.get("qc_issues_json"))
            if issues is None:
                return False
            issue_rules = {str(issue.get("rule_id", "")).strip() for issue in issues}
            if self.INTERNAL_DUP_RULE not in issue_rules:
                continue
            group_has_internal_dup = True
            action = self._normalize_action(row.get("hitl_action"))
            resolved = self._parse_resolved_rule_ids(row.get("resolved_rule_ids"))
            if action in {"KEEP", "FIXED"} and self.INTERNAL_DUP_RULE in resolved:
                keepers += 1
        if not group_has_internal_dup:
            return True
        return keepers == 1

    @staticmethod
    def _normalize_action(value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip().upper()

    @staticmethod
    def _parse_resolved_rule_ids(value: Any) -> set[str]:
        if value is None:
            return set()
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return set()
        return {part.strip() for part in text.split("|") if part.strip()}

    @staticmethod
    def _parse_issues_json(value: Any) -> list[dict[str, Any]] | None:
        if value is None:
            return []
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, list):
            return None
        if not all(isinstance(item, dict) for item in parsed):
            return None
        return parsed

    def _build_data_delta_patches(
        self,
        row: dict[str, Any],
        current_core: dict[str, Any],
        current_semantics: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        core_patch: dict[str, Any] = {}
        semantics_patch: dict[str, Any] = {}

        mappings: list[tuple[str, str, str]] = [
            ("core.title", "title", "text"),
            ("core.abstract", "abstract", "text"),
            ("core.submission_status", "submission_status", "text"),
            ("core.publication_year", "year", "year"),
        ]
        for csv_key, core_key, value_kind in mappings:
            if csv_key not in row:
                continue
            raw_value = row.get(csv_key)
            if isinstance(raw_value, float) and pd.isna(raw_value):
                # Pandas fills missing per-row cells with NaN; treat as "no edit" instead
                # of coercing to None and accidentally clearing existing values.
                continue
            candidate = self._normalize_cell_value(raw_value, value_kind)
            current = self._normalize_cell_value(current_core.get(core_key), value_kind)
            if candidate != current:
                core_patch[core_key] = candidate

        json_fields: list[tuple[str, dict[str, Any], str]] = [
            ("core.authors_json", core_patch, "authors"),
            ("core.keywords_json", core_patch, "keywords"),
            ("semantics.cso_topics_json", semantics_patch, "cso_topics"),
        ]
        for csv_key, target, target_key in json_fields:
            if csv_key not in row:
                continue
            raw_value = row.get(csv_key)
            if isinstance(raw_value, float) and pd.isna(raw_value):
                continue
            parsed = self._parse_json_array_cell(raw_value)
            if parsed is None:
                continue
            current_src = current_core if target is core_patch else current_semantics
            current = current_src.get(target_key)
            current_list = current if isinstance(current, list) else []
            if parsed != current_list:
                target[target_key] = parsed
        return core_patch, semantics_patch

    @staticmethod
    def _parse_json_array_cell(value: Any) -> list[Any] | None:
        if value is None:
            return []
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, list) else None

    @staticmethod
    def _normalize_cell_value(value: Any, kind: str) -> Any:
        if value is None:
            return None
        if isinstance(value, float) and pd.isna(value):
            return None
        if kind == "year":
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return None
        return text

    @staticmethod
    def _clean_optional_text(value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return None
        return text

    @staticmethod
    def _as_dict(value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _normalize_dedup_key(value: Any) -> str:
        if value is None:
            return "__NO_DEDUP_KEY__"
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return "__NO_DEDUP_KEY__"
        return text

    @staticmethod
    def _deep_get(source: dict[str, Any], path: str) -> Any:
        current: Any = source
        for part in path.split("."):
            if not isinstance(current, dict):
                return None
            current = current.get(part)
        return current

    def _write_summary(
        self,
        *,
        input_path: Path,
        reviewer: str,
        summary: dict[str, Any],
        import_format: str,
        run_paths: HitlRunPaths | None,
    ) -> None:
        effective_run_paths = run_paths
        if effective_run_paths is None:
            run_id: str | None = None
            try:
                run_id = resolve_import_run_id(input_csv_path=input_path)
            except ValueError:
                run_id = None

            effective_run_paths = resolve_run_paths(
                workspace_root=self._infer_workspace_root(input_path),
                dataset_key=self._infer_dataset_key(input_path),
                run_id=run_id,
            )

        write_import_summary(
            effective_run_paths,
            reviewer=reviewer,
            input_file=input_path,
            import_format=import_format,
            patched_count=int(summary["patched_count"]),
            skipped_count=int(summary["skipped_count"]),
            skipped_concurrency_count=int(summary["skipped_concurrency_count"]),
            skipped_validation_count=int(summary["skipped_validation_count"]),
            warnings=[str(item) for item in summary.get("warnings", [])],
        )

    @staticmethod
    def _infer_dataset_key(input_path: Path) -> str:
        parts = list(input_path.resolve().parts)
        if "datasets" in parts:
            idx = parts.index("datasets")
            if idx + 1 < len(parts):
                return parts[idx + 1]
        return "default"

    @staticmethod
    def _infer_workspace_root(input_path: Path) -> Path | None:
        resolved = input_path.resolve()
        parts = list(resolved.parts)
        if "datasets" in parts:
            idx = parts.index("datasets")
            if idx > 0:
                return Path(*parts[:idx])
        return None

