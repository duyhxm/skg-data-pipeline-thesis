from skg_pipeline.contracts.models.enums import QCIssueSeverityEnum
from skg_pipeline.modules.stage3_quality_gate.quality_assurance import rules


def _cfg(enabled: bool, severity: str, **extra):
    return {"enabled": enabled, "severity": severity, **extra}


def test_validate_integrity_passes_with_complete_core():
    issues = rules.validate_integrity(
        core={
            "title": "A learning paper",
            "abstract": "This paper proposes a model for classification.",
            "authors": ["Alice"],
        },
        rule_configs={
            "INT_REQ_TITLE": _cfg(True, "ERROR"),
            "INT_REQ_ABSTRACT": _cfg(True, "WARNING"),
            "INT_REQ_AUTHORS": _cfg(True, "ERROR"),
        },
    )

    assert issues == []


def test_validate_integrity_maps_severity_from_config():
    issues = rules.validate_integrity(
        core={"title": "", "abstract": "ok", "authors": ["Alice"]},
        rule_configs={
            "INT_REQ_TITLE": _cfg(True, "WARNING"),
            "INT_REQ_ABSTRACT": _cfg(True, "WARNING"),
            "INT_REQ_AUTHORS": _cfg(True, "ERROR"),
        },
    )

    assert len(issues) == 1
    assert issues[0].rule_id == "INT_REQ_TITLE"
    assert issues[0].severity == QCIssueSeverityEnum.WARNING
    assert issues[0].detected_at_stage == "quality_gate"


def test_validate_schema_emits_expected_failures():
    issues = rules.validate_schema(
        core={
            "submission_status": "Rejected",
            "year": 1800,
            "authors": [f"a{idx}" for idx in range(3)],
        },
        rule_configs={
            "SCH_DOM_SUBMISSION_STATUS": _cfg(True, "ERROR"),
            "SCH_RNG_DATE": _cfg(True, "WARNING"),
            "SCH_CARD_AUTHOR_COUNT": _cfg(True, "WARNING", threshold=2),
        },
        current_year=2026,
    )

    assert {issue.rule_id for issue in issues} == {
        "SCH_DOM_SUBMISSION_STATUS",
        "SCH_RNG_DATE",
        "SCH_CARD_AUTHOR_COUNT",
    }
    issue_by_id = {issue.rule_id: issue for issue in issues}
    assert issue_by_id["SCH_DOM_SUBMISSION_STATUS"].severity == QCIssueSeverityEnum.ERROR
    assert issue_by_id["SCH_RNG_DATE"].severity == QCIssueSeverityEnum.WARNING
    assert issue_by_id["SCH_CARD_AUTHOR_COUNT"].severity == QCIssueSeverityEnum.WARNING


def test_validate_schema_invalid_year_emits_schema_issue_not_system_crash():
    issues = rules.validate_schema(
        core={
            "submission_status": "Accept",
            "year": "unknown",
            "authors": ["a1"],
        },
        rule_configs={
            "SCH_DOM_SUBMISSION_STATUS": _cfg(True, "ERROR"),
            "SCH_RNG_DATE": _cfg(True, "WARNING"),
            "SCH_CARD_AUTHOR_COUNT": _cfg(True, "WARNING", threshold=10),
        },
        current_year=2026,
    )

    assert len(issues) == 1
    assert issues[0].rule_id == "SCH_RNG_DATE"
    assert issues[0].severity == QCIssueSeverityEnum.WARNING


def test_validate_content_mojibake_rule_triggers_and_clean_text_passes():
    issues = rules.validate_content(
        core={
            "title": "FranÃ§ais title",
            "abstract": "This is an english abstract.",
            "authors": ["Alice"],
            "keywords": ["vision"],
        },
        rule_configs={
            "CON_SAN_MOJIBAKE": _cfg(True, "WARNING", error_threshold=0.95),
            "CON_SAN_SPECIAL_CHAR": _cfg(True, "WARNING", error_threshold=0.7),
            "CON_SAN_CONFUSABLE": _cfg(True, "WARNING", error_threshold=0.7),
            "CON_STD_LANG_EN": _cfg(
                True,
                "ERROR",
                model="lite",
                min_en_score_warning=0.7,
                min_en_score_error=0.5,
            ),
        },
    )

    issue_by_id = {issue.rule_id: issue for issue in issues}
    assert "CON_SAN_MOJIBAKE" in issue_by_id
    assert issue_by_id["CON_SAN_MOJIBAKE"].severity == QCIssueSeverityEnum.WARNING


def test_disabled_rule_is_skipped():
    issues = rules.validate_content(
        core={"title": "Ã©xample", "abstract": "abstract", "authors": ["A"]},
        rule_configs={
            "CON_SAN_MOJIBAKE": _cfg(False, "ERROR"),
            "CON_SAN_SPECIAL_CHAR": _cfg(False, "WARNING"),
            "CON_SAN_CONFUSABLE": _cfg(False, "WARNING"),
            "CON_STD_LANG_EN": _cfg(False, "ERROR"),
        },
    )

    assert issues == []


def test_rule_crash_emits_sys_rule_crash(monkeypatch):
    def _raise(*_args, **_kwargs):
        raise RuntimeError("forced failure")

    monkeypatch.setattr(rules, "_mojibake_score", _raise)

    issues = rules.validate_content(
        core={"title": "a title", "abstract": "an english abstract"},
        rule_configs={
            "CON_SAN_MOJIBAKE": _cfg(True, "WARNING"),
            "CON_STD_LANG_EN": _cfg(False, "WARNING"),
        },
    )

    assert len(issues) == 1
    assert issues[0].rule_id == "SYS_RULE_CRASH"
    assert issues[0].severity == QCIssueSeverityEnum.WARNING
    assert "CON_SAN_MOJIBAKE" in issues[0].message


def test_validate_content_special_char_rule_detects_control_and_replacement_char():
    issues = rules.validate_content(
        core={
            "title": "A normal title",
            "abstract": "Contains bad char \uFFFD and control \x01",
            "authors": ["Alice"],
        },
        rule_configs={
            "CON_SAN_SPECIAL_CHAR": _cfg(True, "WARNING", error_threshold=0.02),
            "CON_STD_LANG_EN": _cfg(False, "ERROR"),
        },
    )

    assert len(issues) == 1
    assert issues[0].rule_id == "CON_SAN_SPECIAL_CHAR"
    assert issues[0].severity == QCIssueSeverityEnum.ERROR


def test_validate_content_confusable_excludes_authors_scope():
    issues = rules.validate_content(
        core={
            "title": "Normal title",
            "abstract": "Clean english abstract",
            "authors": ["Аlice"],  # Cyrillic A in author only
            "keywords": ["safe"],
        },
        rule_configs={
            "CON_SAN_CONFUSABLE": _cfg(True, "WARNING", error_threshold=0.2),
            "CON_STD_LANG_EN": _cfg(False, "ERROR"),
        },
    )

    assert issues == []


def test_validate_content_confusable_triggers_on_title():
    issues = rules.validate_content(
        core={
            "title": "NeurIPS раper",  # mixed scripts in title
            "abstract": "Clean english abstract",
            "authors": ["Alice"],
        },
        rule_configs={
            "CON_SAN_CONFUSABLE": _cfg(True, "WARNING", error_threshold=0.2),
            "CON_STD_LANG_EN": _cfg(False, "ERROR"),
        },
    )

    assert len(issues) == 1
    assert issues[0].rule_id == "CON_SAN_CONFUSABLE"


def test_validate_content_language_uses_fast_langdetect_confidence_bands(monkeypatch):
    monkeypatch.setattr(
        rules,
        "detect_language",
        lambda _text, model, k: [{"lang": "fr", "score": 0.4}],
    )
    issues = rules.validate_content(
        core={"title": "Bonjour", "abstract": "texte francais"},
        rule_configs={
            "CON_STD_LANG_EN": _cfg(
                True,
                "ERROR",
                model="lite",
                min_en_score_warning=0.7,
                min_en_score_error=0.5,
            ),
        },
    )
    assert len(issues) == 1
    assert issues[0].rule_id == "CON_STD_LANG_EN"
    assert issues[0].severity == QCIssueSeverityEnum.ERROR

    monkeypatch.setattr(
        rules,
        "detect_language",
        lambda _text, model, k: [{"lang": "en", "score": 0.6}],
    )
    warning_issues = rules.validate_content(
        core={"title": "English title", "abstract": "weak confidence abstract"},
        rule_configs={
            "CON_STD_LANG_EN": _cfg(
                True,
                "ERROR",
                model="lite",
                min_en_score_warning=0.7,
                min_en_score_error=0.5,
            ),
        },
    )
    assert len(warning_issues) == 1
    assert warning_issues[0].severity == QCIssueSeverityEnum.WARNING
