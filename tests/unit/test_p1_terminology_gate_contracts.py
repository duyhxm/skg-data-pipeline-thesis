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
)

PathSegment = str | int


@dataclass(frozen=True)
class AliasRule:
    schema_path: str
    property_container_path: tuple[PathSegment, ...]
    guard_container_path: tuple[PathSegment, ...]
    legacy_key: str
    student_friendly_key: str
    must_require_one_alias: bool


_P1_ALIAS_RULES: list[AliasRule] = [
    AliasRule(
        "base/record-envelope.v1.schema.json",
        (),
        (),
        "record_type",
        "entity_type",
        True,
    ),
    AliasRule(
        "base/record-envelope.v1.schema.json",
        (),
        (),
        "provenance",
        "source_trace",
        True,
    ),
    AliasRule(
        "base/record-envelope.v1.schema.json",
        (),
        (),
        "quality_status",
        "review_status",
        True,
    ),
    AliasRule(
        "base/record-envelope.v1.schema.json",
        (),
        (),
        "dedup_decision",
        "duplicate_resolution",
        False,
    ),
    AliasRule(
        "base/record-envelope.v1.schema.json",
        (),
        (),
        "duplicate_group_id",
        "duplicate_set_id",
        False,
    ),
    AliasRule(
        "domain/ml_relation.v1.schema.json",
        ("allOf", 1),
        (),
        "assertion_context",
        "relation_context",
        True,
    ),
    AliasRule(
        "domain/task.v1.schema.json",
        ("allOf", 1),
        (),
        "source_mentions",
        "text_mentions",
        True,
    ),
    AliasRule(
        "domain/task.v1.schema.json",
        ("allOf", 1),
        (),
        "taxonomy_refs",
        "topic_references",
        True,
    ),
    AliasRule(
        "domain/dataset.v1.schema.json",
        ("allOf", 1),
        (),
        "source_mentions",
        "text_mentions",
        True,
    ),
    AliasRule(
        "domain/method.v1.schema.json",
        ("allOf", 1),
        (),
        "source_mentions",
        "text_mentions",
        True,
    ),
    AliasRule(
        "domain/architecture.v1.schema.json",
        ("allOf", 1),
        (),
        "source_mentions",
        "text_mentions",
        True,
    ),
    AliasRule(
        "domain/model.v1.schema.json",
        ("allOf", 1),
        (),
        "source_mentions",
        "text_mentions",
        True,
    ),
]

_PROFILE_SCHEMA_PATHS: list[str] = [
    "profiles/openreview/paper-profile.v1.schema.json",
    "profiles/arxiv/paper-profile.v1.schema.json",
]

_APPROVED_P1_ALIAS_KEYS = frozenset(
    {
        key
        for rule in _P1_ALIAS_RULES
        for key in (rule.legacy_key, rule.student_friendly_key)
    }
)


def _rule_id(rule: AliasRule) -> str:
    property_scope = ".".join(str(segment) for segment in rule.property_container_path)
    guard_scope = ".".join(str(segment) for segment in rule.guard_container_path)
    property_scope = property_scope or "root"
    guard_scope = guard_scope or "root"
    return (
        f"{rule.schema_path}:properties@{property_scope}:guards@{guard_scope}:"
        f"{rule.legacy_key}->{rule.student_friendly_key}"
    )


def _load_schema(schema_path: str) -> dict[str, Any]:
    full_path = _SCHEMA_ROOT / schema_path
    assert full_path.exists(), f"Missing schema file: {full_path}"
    return json.loads(full_path.read_text(encoding="utf-8"))


def _resolve_container(
    schema: dict[str, Any],
    container_path: tuple[PathSegment, ...],
) -> dict[str, Any]:
    container: Any = schema

    for segment in container_path:
        if isinstance(segment, int):
            assert isinstance(container, list)
            container = container[segment]
        else:
            assert isinstance(container, dict)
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


def _collect_declared_property_keys(node: Any) -> set[str]:
    keys: set[str] = set()

    if isinstance(node, dict):
        properties = node.get("properties")
        if isinstance(properties, dict):
            keys.update(str(key) for key in properties)
        for value in node.values():
            keys.update(_collect_declared_property_keys(value))
    elif isinstance(node, list):
        for value in node:
            keys.update(_collect_declared_property_keys(value))

    return keys


@pytest.mark.parametrize("rule", _P1_ALIAS_RULES, ids=_rule_id)
def test_p1_alias_keys_exist(rule: AliasRule) -> None:
    schema = _load_schema(rule.schema_path)
    property_container = _resolve_container(schema, rule.property_container_path)
    properties = property_container.get("properties", {})

    assert rule.legacy_key in properties
    assert rule.student_friendly_key in properties


@pytest.mark.parametrize("rule", _P1_ALIAS_RULES, ids=_rule_id)
def test_p1_legacy_aliases_are_marked_deprecated(rule: AliasRule) -> None:
    schema = _load_schema(rule.schema_path)
    property_container = _resolve_container(schema, rule.property_container_path)
    properties = property_container["properties"]

    assert properties[rule.legacy_key].get("deprecated") is True


@pytest.mark.parametrize("rule", _P1_ALIAS_RULES, ids=_rule_id)
def test_p1_alias_pairs_include_conflict_rejection_guard(rule: AliasRule) -> None:
    schema = _load_schema(rule.schema_path)
    guard_container = _resolve_container(schema, rule.guard_container_path)

    assert _has_alias_conflict_guard(
        container=guard_container,
        legacy_key=rule.legacy_key,
        student_friendly_key=rule.student_friendly_key,
    )


@pytest.mark.parametrize("rule", _P1_ALIAS_RULES, ids=_rule_id)
def test_p1_alias_requirement_mode_matches_policy(rule: AliasRule) -> None:
    schema = _load_schema(rule.schema_path)
    guard_container = _resolve_container(schema, rule.guard_container_path)

    has_requirement_guard = _has_alias_requirement_guard(
        container=guard_container,
        legacy_key=rule.legacy_key,
        student_friendly_key=rule.student_friendly_key,
    )

    assert has_requirement_guard is rule.must_require_one_alias


def test_profiles_scope_has_no_p1_alias_pairs_declared() -> None:
    profile_rules = [
        rule for rule in _P1_ALIAS_RULES if rule.schema_path.startswith("profiles/")
    ]
    assert profile_rules == []


@pytest.mark.parametrize("schema_path", _PROFILE_SCHEMA_PATHS)
def test_profiles_scope_does_not_declare_approved_p1_alias_keys(
    schema_path: str,
) -> None:
    schema = _load_schema(schema_path)
    declared_property_keys = _collect_declared_property_keys(schema)
    declared_p1_alias_keys = sorted(
        key for key in declared_property_keys if key in _APPROVED_P1_ALIAS_KEYS
    )

    assert declared_p1_alias_keys == []
