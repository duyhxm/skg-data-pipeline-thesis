"""Pure validation rules for stage-3 quality gate."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

import confusables
import ftfy
import regex
from fast_langdetect import detect as detect_language

from skg_pipeline.contracts.models.enums import QCIssueSeverityEnum
from skg_pipeline.contracts.models.paper_blocks.governance import QCIssue

QUALITY_GATE_STAGE = "quality_gate"
SYS_RULE_CRASH = "SYS_RULE_CRASH"


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _rule_enabled(rule_config: Mapping[str, Any] | None) -> bool:
    if not rule_config:
        return False
    return bool(rule_config.get("enabled", False))


def _resolve_severity(
    rule_id: str,
    rule_config: Mapping[str, Any],
    *,
    fallback: QCIssueSeverityEnum = QCIssueSeverityEnum.WARNING,
) -> QCIssueSeverityEnum:
    del rule_id
    raw_severity = str(rule_config.get("severity", fallback.value)).upper().strip()
    try:
        return QCIssueSeverityEnum(raw_severity)
    except ValueError:
        # Defensive fallback so malformed config does not break quality gate.
        return fallback


def _build_issue(
    *,
    rule_id: str,
    message: str,
    severity: QCIssueSeverityEnum,
) -> QCIssue:
    return QCIssue(
        rule_id=rule_id,
        message=message,
        severity=severity,
        detected_at_stage=QUALITY_GATE_STAGE,
        detected_at=datetime.now(timezone.utc),
    )


def _execute_rule(
    *,
    rule_id: str,
    rule_config: Mapping[str, Any] | None,
    evaluator: Callable[
        [], tuple[str, QCIssueSeverityEnum | None] | str | None
    ],
) -> QCIssue | None:
    if not _rule_enabled(rule_config):
        return None

    cfg = rule_config or {}
    severity = _resolve_severity(rule_id, cfg)
    try:
        evaluation = evaluator()
        if evaluation is None:
            return None
        resolved_message: str
        severity_override: QCIssueSeverityEnum | None = None
        if isinstance(evaluation, tuple):
            resolved_message, severity_override = evaluation
        else:
            resolved_message = evaluation
        return _build_issue(
            rule_id=rule_id,
            message=resolved_message,
            severity=severity_override or severity,
        )
    except Exception as exc:  # pragma: no cover - defensive runtime branch
        crash_severity = _resolve_severity(
            SYS_RULE_CRASH,
            cfg,
            fallback=QCIssueSeverityEnum.WARNING,
        )
        return _build_issue(
            rule_id=SYS_RULE_CRASH,
            message=f"Rule {rule_id} crashed: {exc}",
            severity=crash_severity,
        )


def validate_integrity(
    core: Mapping[str, Any],
    rule_configs: Mapping[str, Mapping[str, Any]],
) -> list[QCIssue]:
    """Validate mandatory integrity fields: title, abstract, and authors."""
    issues: list[QCIssue] = []

    title_issue = _execute_rule(
        rule_id="INT_REQ_TITLE",
        rule_config=rule_configs.get("INT_REQ_TITLE"),
        evaluator=lambda: (
            "Missing required core.title."
            if not _to_text(core.get("title"))
            else None
        ),
    )
    if title_issue:
        issues.append(title_issue)

    abstract_issue = _execute_rule(
        rule_id="INT_REQ_ABSTRACT",
        rule_config=rule_configs.get("INT_REQ_ABSTRACT"),
        evaluator=lambda: (
            "Missing required core.abstract."
            if not _to_text(core.get("abstract"))
            else None
        ),
    )
    if abstract_issue:
        issues.append(abstract_issue)

    def _authors_integrity_message() -> str | None:
        authors = core.get("authors")
        if not isinstance(authors, Sequence) or isinstance(authors, (str, bytes)):
            return "Missing required core.authors."
        if len(authors) < 1:
            return "Missing required core.authors."
        return None

    authors_issue = _execute_rule(
        rule_id="INT_REQ_AUTHORS",
        rule_config=rule_configs.get("INT_REQ_AUTHORS"),
        evaluator=_authors_integrity_message,
    )
    if authors_issue:
        issues.append(authors_issue)

    return issues


def validate_schema(
    core: Mapping[str, Any],
    rule_configs: Mapping[str, Mapping[str, Any]],
    *,
    current_year: int | None = None,
) -> list[QCIssue]:
    """Validate schema constraints for status, year range, and author cardinality."""
    issues: list[QCIssue] = []
    effective_year = current_year or datetime.now(timezone.utc).year

    submission_issue = _execute_rule(
        rule_id="SCH_DOM_SUBMISSION_STATUS",
        rule_config=rule_configs.get("SCH_DOM_SUBMISSION_STATUS"),
        evaluator=lambda: (
            None
            if _to_text(core.get("submission_status")) in {"Accept", "accept"}
            else (
                "core.submission_status must be 'Accept' or 'accept', "
                f"got '{_to_text(core.get('submission_status')) or 'None'}'."
            )
        ),
    )
    if submission_issue:
        issues.append(submission_issue)

    def _year_range_message() -> str | None:
        year_value = core.get("year")
        if year_value is None:
            return None
        try:
            year = int(year_value)
        except (TypeError, ValueError):
            return f"core.year='{year_value}' is not a valid integer year."
        lower, upper = 1900, effective_year + 1
        if lower <= year <= upper:
            return None
        return f"core.year={year} is outside supported range [{lower}, {upper}]."

    year_issue = _execute_rule(
        rule_id="SCH_RNG_DATE",
        rule_config=rule_configs.get("SCH_RNG_DATE"),
        evaluator=_year_range_message,
    )
    if year_issue:
        issues.append(year_issue)

    def _author_count_message() -> str | None:
        authors = core.get("authors")
        if not isinstance(authors, Sequence) or isinstance(authors, (str, bytes)):
            return None
        cfg = rule_configs.get("SCH_CARD_AUTHOR_COUNT", {})
        threshold = int(cfg.get("threshold", 100))
        if len(authors) <= threshold:
            return None
        return (
            f"core.authors count={len(authors)} exceeds abnormal threshold={threshold}."
        )

    author_count_issue = _execute_rule(
        rule_id="SCH_CARD_AUTHOR_COUNT",
        rule_config=rule_configs.get("SCH_CARD_AUTHOR_COUNT"),
        evaluator=_author_count_message,
    )
    if author_count_issue:
        issues.append(author_count_issue)

    return issues


_MOJIBAKE_PATTERN = re.compile(r"(?:Ã.|Â.|â..|ðŸ)")
_SUSPECT_LATIN1_REENCODE_PATTERN = re.compile(r"[ÃÂâð][\x80-\xBF]")
_WORD_PATTERN = regex.compile(r"\p{L}[\p{L}\p{M}\p{N}_'-]*")
_SCRIPT_PATTERN = regex.compile(r"\p{Script=Latin}+|\p{Script=Cyrillic}+|\p{Script=Greek}+")


def _iter_scope_texts(
    core: Mapping[str, Any],
    *,
    include_authors: bool,
) -> list[tuple[str, str]]:
    scoped_values: list[tuple[str, str]] = []
    for field in ("title", "abstract"):
        text = _to_text(core.get(field))
        if text:
            scoped_values.append((field, text))

    keywords = core.get("keywords")
    if isinstance(keywords, Sequence) and not isinstance(keywords, (str, bytes)):
        for keyword in keywords:
            keyword_text = _to_text(keyword)
            if keyword_text:
                scoped_values.append(("keywords", keyword_text))
    else:
        keyword_text = _to_text(keywords)
        if keyword_text:
            scoped_values.append(("keywords", keyword_text))

    if include_authors:
        authors = core.get("authors")
        if isinstance(authors, Sequence) and not isinstance(authors, (str, bytes)):
            for author in authors:
                author_text = _to_text(author)
                if author_text:
                    scoped_values.append(("authors", author_text))
        else:
            author_text = _to_text(authors)
            if author_text:
                scoped_values.append(("authors", author_text))
    return scoped_values


def _severity_by_threshold(
    *,
    rule_id: str,
    rule_config: Mapping[str, Any],
    score: float,
) -> QCIssueSeverityEnum:
    configured = _resolve_severity(rule_id, rule_config, fallback=QCIssueSeverityEnum.WARNING)
    threshold = float(rule_config.get("error_threshold", 1.0))
    if score >= threshold:
        return QCIssueSeverityEnum.ERROR
    return configured


def _mojibake_score(text: str) -> float:
    if not text:
        return 0.0
    fixed_text = ftfy.fix_encoding(text)
    if fixed_text == text:
        return 0.0
    pattern_hits = 0
    if _MOJIBAKE_PATTERN.search(text):
        pattern_hits += 1
    if _SUSPECT_LATIN1_REENCODE_PATTERN.search(text):
        pattern_hits += 1
    length_penalty = min(len(text) / 120.0, 1.0)
    return min(1.0, 0.5 + (0.2 * pattern_hits) + (0.3 * length_penalty))


def _special_char_score(text: str, allowed_cf_chars: set[str]) -> float:
    if not text:
        return 0.0
    suspicious_count = 0
    for char in text:
        if char == "\uFFFD":
            suspicious_count += 2
            continue
        category = unicodedata.category(char)
        if category == "Cc":
            suspicious_count += 1
            continue
        if category == "Cf" and char not in allowed_cf_chars:
            suspicious_count += 1
    if suspicious_count == 0:
        return 0.0
    return min(1.0, suspicious_count / max(1, len(text)))


def _has_mixed_script_token(token: str) -> bool:
    script_hits: set[str] = set()
    for chunk in _SCRIPT_PATTERN.findall(token):
        if regex.fullmatch(r"\p{Script=Latin}+", chunk):
            script_hits.add("latin")
        elif regex.fullmatch(r"\p{Script=Cyrillic}+", chunk):
            script_hits.add("cyrillic")
        elif regex.fullmatch(r"\p{Script=Greek}+", chunk):
            script_hits.add("greek")
    return len(script_hits) > 1


def _confusable_score(text: str) -> float:
    if not text:
        return 0.0
    token_count = 0
    suspicious_tokens = 0
    for token in _WORD_PATTERN.findall(text):
        token_count += 1
        normalized = confusables.normalize(token, prioritize_alpha=True)
        if normalized and normalized[0].casefold() != token.casefold():
            suspicious_tokens += 1
            continue
        if _has_mixed_script_token(token):
            suspicious_tokens += 1
    if token_count == 0:
        return 0.0
    return suspicious_tokens / token_count


def validate_content(
    core: Mapping[str, Any],
    rule_configs: Mapping[str, Mapping[str, Any]],
) -> list[QCIssue]:
    """Validate content hygiene and language consistency."""
    issues: list[QCIssue] = []
    scoped_texts = _iter_scope_texts(core, include_authors=True)

    def _mojibake_message() -> tuple[str, QCIssueSeverityEnum] | None:
        cfg = rule_configs.get("CON_SAN_MOJIBAKE", {})
        for field, text in scoped_texts:
            score = _mojibake_score(text)
            if score <= 0.0:
                continue
            return (
                f"Potential mojibake detected in core.{field}.",
                _severity_by_threshold(
                    rule_id="CON_SAN_MOJIBAKE",
                    rule_config=cfg,
                    score=score,
                ),
            )
        return None

    mojibake_issue = _execute_rule(
        rule_id="CON_SAN_MOJIBAKE",
        rule_config=rule_configs.get("CON_SAN_MOJIBAKE"),
        evaluator=_mojibake_message,
    )
    if mojibake_issue:
        issues.append(mojibake_issue)

    def _special_char_message() -> tuple[str, QCIssueSeverityEnum] | None:
        cfg = rule_configs.get("CON_SAN_SPECIAL_CHAR", {})
        raw_allowed = cfg.get("allowed_cf_chars", [])
        allowed_cf_chars: set[str] = set()
        if isinstance(raw_allowed, Sequence) and not isinstance(raw_allowed, (str, bytes)):
            allowed_cf_chars = {str(item) for item in raw_allowed}
        for field, text in scoped_texts:
            score = _special_char_score(text, allowed_cf_chars)
            if score <= 0.0:
                continue
            return (
                f"Unexpected control/format characters detected in core.{field}.",
                _severity_by_threshold(
                    rule_id="CON_SAN_SPECIAL_CHAR",
                    rule_config=cfg,
                    score=score,
                ),
            )
        return None

    special_char_issue = _execute_rule(
        rule_id="CON_SAN_SPECIAL_CHAR",
        rule_config=rule_configs.get("CON_SAN_SPECIAL_CHAR"),
        evaluator=_special_char_message,
    )
    if special_char_issue:
        issues.append(special_char_issue)

    confusable_scoped_texts = _iter_scope_texts(core, include_authors=False)

    def _confusable_message() -> tuple[str, QCIssueSeverityEnum] | None:
        cfg = rule_configs.get("CON_SAN_CONFUSABLE", {})
        for field, text in confusable_scoped_texts:
            score = _confusable_score(text)
            if score <= 0.0:
                continue
            return (
                f"Confusable or mixed-script tokens detected in core.{field}.",
                _severity_by_threshold(
                    rule_id="CON_SAN_CONFUSABLE",
                    rule_config=cfg,
                    score=score,
                ),
            )
        return None

    confusable_issue = _execute_rule(
        rule_id="CON_SAN_CONFUSABLE",
        rule_config=rule_configs.get("CON_SAN_CONFUSABLE"),
        evaluator=_confusable_message,
    )
    if confusable_issue:
        issues.append(confusable_issue)

    def _language_message() -> tuple[str, QCIssueSeverityEnum] | None:
        title = _to_text(core.get("title"))
        abstract = _to_text(core.get("abstract"))
        combined_text = f"{title}\n{abstract}".strip()
        if not combined_text:
            return None
        cfg = rule_configs.get("CON_STD_LANG_EN", {})
        model = str(cfg.get("model", "full")).strip().lower() or "full"
        result = detect_language(combined_text, model=model, k=1)
        if not result:
            return (
                "core.title/core.abstract language could not be detected.",
                QCIssueSeverityEnum.WARNING,
            )
        best = result[0]
        language = str(best.get("lang", "")).strip().lower()
        score = float(best.get("score", 0.0))
        warning_threshold = float(cfg.get("min_en_score_warning", 0.7))
        error_threshold = float(cfg.get("min_en_score_error", 0.5))
        if language == "en" and score >= warning_threshold:
            return None
        if language != "en" or score < error_threshold:
            return (
                "core.title/core.abstract appear non-English "
                f"(detected={language or 'unknown'}, score={score:.3f}).",
                QCIssueSeverityEnum.ERROR,
            )
        return (
            "core.title/core.abstract are weakly English "
            f"(detected={language or 'unknown'}, score={score:.3f}).",
            QCIssueSeverityEnum.WARNING,
        )

    language_issue = _execute_rule(
        rule_id="CON_STD_LANG_EN",
        rule_config=rule_configs.get("CON_STD_LANG_EN"),
        evaluator=_language_message,
    )
    if language_issue:
        issues.append(language_issue)

    return issues
