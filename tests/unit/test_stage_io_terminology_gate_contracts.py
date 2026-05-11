from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

_SCHEMA_ROOT = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "skg_pipeline"
    / "contracts"
    / "schemas"
    / "stage_io"
)


@dataclass(frozen=True)
class AliasRule:
    schema_file: str
    container_path: tuple[str, ...]
    legacy_key: str
    student_friendly_key: str
    must_require_one_alias: bool


_ALIAS_RULES: list[AliasRule] = [
    AliasRule("active/ingest/ingest.output.v2.schema.json", (), "run_context", "run_info", True),
    AliasRule(
        "active/ingest/ingest.output.v2.schema.json",
        (),
        "module_execution_manifest",
        "module_run_summary",
        True,
    ),
    AliasRule(
        "active/ingest/ingest.output.v2.schema.json",
        (),
        "artifact_manifest",
        "file_summary",
        False,
    ),
    AliasRule("active/enrich/enrich.output.v2.schema.json", (), "run_context", "run_info", True),
    AliasRule(
        "active/enrich/enrich.output.v2.schema.json",
        (),
        "module_execution_manifest",
        "module_run_summary",
        True,
    ),
    AliasRule(
        "active/enrich/enrich.output.v2.schema.json",
        (),
        "semantic_bundle",
        "knowledge_pack",
        False,
    ),
    AliasRule(
        "active/enrich/enrich.output.v2.schema.json",
        ("$defs", "semantic_bundle"),
        "ml_entities",
        "entity_records",
        True,
    ),
    AliasRule(
        "active/enrich/enrich.output.v2.schema.json",
        ("$defs", "semantic_bundle"),
        "ml_relations",
        "relation_records",
        True,
    ),
    AliasRule(
        "active/enrich/enrich.output.v2.schema.json",
        ("$defs", "semantic_bundle"),
        "graph_projection",
        "graph_view",
        True,
    ),
    AliasRule("active/finalize/finalize.input.v2.schema.json", (), "run_context", "run_info", True),
    AliasRule(
        "active/finalize/finalize.input.v2.schema.json",
        (),
        "promotion_metadata",
        "release_approval",
        True,
    ),
    AliasRule(
        "active/finalize/finalize.input.v2.schema.json",
        (),
        "semantic_bundle",
        "knowledge_pack",
        False,
    ),
    AliasRule("active/finalize/finalize.output.v2.schema.json", (), "run_context", "run_info", True),
    AliasRule(
        "active/finalize/finalize.output.v2.schema.json",
        (),
        "registry_manifest_summary",
        "release_manifest_summary",
        True,
    ),
    AliasRule(
        "active/finalize/finalize.output.v2.schema.json",
        (),
        "semantic_bundle",
        "knowledge_pack",
        False,
    ),
    AliasRule("active/rdf_export/rdf_export.input.v2.schema.json", (), "run_context", "run_info", True),
    AliasRule(
        "active/rdf_export/rdf_export.input.v2.schema.json",
        (),
        "graph_projection",
        "graph_view",
        True,
    ),
    AliasRule(
        "active/quality_control/quality_control.input.v2.schema.json",
        (),
        "run_context",
        "run_info",
        True,
    ),
    AliasRule(
        "active/quality_control/quality_control.input.v2.schema.json",
        (),
        "conflict_candidates",
        "quality_candidates",
        False,
    ),
    AliasRule(
        "active/quality_control/quality_control.input.v2.schema.json",
        (),
        "thresholds",
        "decision_thresholds",
        False,
    ),
    AliasRule(
        "active/quality_control/quality_control.output.v2.schema.json",
        (),
        "run_context",
        "run_info",
        True,
    ),
    AliasRule(
        "active/quality_control/quality_control.output.v2.schema.json",
        (),
        "resolution_summary",
        "quality_summary",
        True,
    ),
]


def _rule_id(rule: AliasRule) -> str:
    container = ".".join(rule.container_path) if rule.container_path else "root"
    return (
        f"{rule.schema_file}:{container}:"
        f"{rule.legacy_key}->{rule.student_friendly_key}"
    )


def _load_schema(schema_file: str) -> dict[str, Any]:
    schema_path = _SCHEMA_ROOT / schema_file
    assert schema_path.exists(), f"Missing schema file: {schema_path}"
    return json.loads(schema_path.read_text(encoding="utf-8"))


def _resolve_container(
    schema: dict[str, Any],
    container_path: tuple[str, ...],
) -> dict[str, Any]:
    container: Any = schema
    for segment in container_path:
        container = container[segment]
    assert isinstance(container, dict)
    return container


def _has_alias_conflict_guard(
    container: dict[str, Any],
    legacy_key: str,
    student_friendly_key: str,
) -> bool:
    expected = {legacy_key, student_friendly_key}

    for clause in container.get("allOf", []):
        if not isinstance(clause, dict):
            continue
        forbidden = clause.get("not")
        if not isinstance(forbidden, dict):
            continue
        required = forbidden.get("required")
        if (
            isinstance(required, list)
            and len(required) == 2
            and set(required) == expected
        ):
            return True

    return False


def _has_alias_requirement_guard(
    container: dict[str, Any],
    legacy_key: str,
    student_friendly_key: str,
) -> bool:
    expected = {legacy_key, student_friendly_key}

    for clause in container.get("allOf", []):
        if not isinstance(clause, dict):
            continue
        any_of = clause.get("anyOf")
        if not isinstance(any_of, list):
            continue

        required_singletons: set[str] = set()
        for option in any_of:
            if not isinstance(option, dict):
                continue
            required = option.get("required")
            if (
                isinstance(required, list)
                and len(required) == 1
                and isinstance(required[0], str)
            ):
                required_singletons.add(required[0])

        if expected.issubset(required_singletons):
            return True

    return False


@pytest.mark.parametrize("rule", _ALIAS_RULES, ids=_rule_id)
def test_stage_io_v2_alias_keys_exist(rule: AliasRule) -> None:
    schema = _load_schema(rule.schema_file)
    container = _resolve_container(schema, rule.container_path)
    properties = container.get("properties", {})

    assert rule.legacy_key in properties
    assert rule.student_friendly_key in properties


@pytest.mark.parametrize("rule", _ALIAS_RULES, ids=_rule_id)
def test_stage_io_v2_legacy_aliases_are_marked_deprecated(rule: AliasRule) -> None:
    schema = _load_schema(rule.schema_file)
    container = _resolve_container(schema, rule.container_path)
    properties = container["properties"]

    assert properties[rule.legacy_key].get("deprecated") is True


@pytest.mark.parametrize("rule", _ALIAS_RULES, ids=_rule_id)
def test_stage_io_v2_alias_pairs_include_conflict_rejection_guard(
    rule: AliasRule,
) -> None:
    schema = _load_schema(rule.schema_file)
    container = _resolve_container(schema, rule.container_path)

    assert _has_alias_conflict_guard(
        container=container,
        legacy_key=rule.legacy_key,
        student_friendly_key=rule.student_friendly_key,
    )


@pytest.mark.parametrize("rule", _ALIAS_RULES, ids=_rule_id)
def test_stage_io_v2_alias_requirement_rules_match_expected_mode(
    rule: AliasRule,
) -> None:
    schema = _load_schema(rule.schema_file)
    container = _resolve_container(schema, rule.container_path)

    has_requirement_guard = _has_alias_requirement_guard(
        container=container,
        legacy_key=rule.legacy_key,
        student_friendly_key=rule.student_friendly_key,
    )

    assert has_requirement_guard is rule.must_require_one_alias
