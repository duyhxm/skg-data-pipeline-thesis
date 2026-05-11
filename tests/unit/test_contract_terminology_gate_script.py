from __future__ import annotations

from typing import Any

from scripts.quality import check_contract_terminology_gate as terminology_gate


def _build_alias_rule(
    *,
    legacy_key: str,
    student_friendly_key: str,
    must_require_one_alias: bool,
) -> terminology_gate.AliasRule:
    return terminology_gate.AliasRule(
        policy_group="TEST",
        schema_path="stage_io/fake.schema.json",
        property_container_path=(),
        guard_container_path=(),
        legacy_key=legacy_key,
        student_friendly_key=student_friendly_key,
        must_require_one_alias=must_require_one_alias,
    )


def test_main_clean_path_returns_success_and_clean_status_text(
    monkeypatch,
    capsys,
) -> None:
    rule = _build_alias_rule(
        legacy_key="legacy_key",
        student_friendly_key="friendly_key",
        must_require_one_alias=True,
    )
    monkeypatch.setattr(terminology_gate, "_ALIAS_RULES", (rule,))

    def _check_rule_noop(*, rule, schema_cache, violations) -> None:
        del rule, schema_cache, violations

    monkeypatch.setattr(terminology_gate, "_check_rule", _check_rule_noop)

    exit_code = terminology_gate.main()
    output = capsys.readouterr().out.strip()

    assert exit_code == 0
    assert output == "STATUS: CLEAN (1 configured alias rules validated for P0 and P1)"


def test_main_violation_path_returns_non_zero_and_sorted_violations(
    monkeypatch,
    capsys,
) -> None:
    rule_b = _build_alias_rule(
        legacy_key="legacy_b",
        student_friendly_key="friendly_b",
        must_require_one_alias=True,
    )
    rule_a = _build_alias_rule(
        legacy_key="legacy_a",
        student_friendly_key="friendly_a",
        must_require_one_alias=True,
    )
    monkeypatch.setattr(terminology_gate, "_ALIAS_RULES", (rule_b, rule_a))

    def _check_rule_with_unsorted_messages(*, rule, schema_cache, violations) -> None:
        del schema_cache
        if rule.legacy_key == "legacy_b":
            violations.append("zeta violation from rule-b")
            return
        violations.append("alpha violation from rule-a")

    monkeypatch.setattr(
        terminology_gate,
        "_check_rule",
        _check_rule_with_unsorted_messages,
    )

    exit_code = terminology_gate.main()
    output_lines = capsys.readouterr().out.strip().splitlines()

    assert exit_code == 1
    assert output_lines == [
        "STATUS: FAILED (2 violation(s) across 2 configured alias rules)",
        "- alpha violation from rule-a",
        "- zeta violation from rule-b",
    ]


def test_main_fails_when_rule_detects_missing_deprecated_metadata(
    monkeypatch,
    capsys,
) -> None:
    rule = _build_alias_rule(
        legacy_key="legacy_key",
        student_friendly_key="friendly_key",
        must_require_one_alias=False,
    )
    monkeypatch.setattr(terminology_gate, "_ALIAS_RULES", (rule,))

    schema_without_deprecated_metadata: dict[str, Any] = {
        "type": "object",
        "properties": {
            "legacy_key": {"type": "string"},
            "friendly_key": {"type": "string"},
        },
        "allOf": [
            {
                "not": {
                    "required": ["legacy_key", "friendly_key"],
                }
            }
        ],
    }

    def _load_schema_from_memory(
        *,
        schema_path: str,
        cache: dict[str, dict[str, Any]],
        violations: list[str],
        rule_id: str,
    ) -> dict[str, Any]:
        del schema_path, cache, violations, rule_id
        return schema_without_deprecated_metadata

    monkeypatch.setattr(terminology_gate, "_load_schema", _load_schema_from_memory)

    exit_code = terminology_gate.main()
    output_lines = capsys.readouterr().out.strip().splitlines()

    assert exit_code == 1
    assert (
        output_lines[0]
        == "STATUS: FAILED (1 violation(s) across 1 configured alias rules)"
    )
    assert output_lines[1].endswith(
        ":: legacy key 'legacy_key' must set deprecated=true"
    )
