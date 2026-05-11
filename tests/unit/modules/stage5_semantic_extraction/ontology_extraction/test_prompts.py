"""Tests for the ontology extraction prompt loader (``prompts.py``)."""

from __future__ import annotations


import pytest

from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.prompts import (
    AUDIT_SYSTEM,
    AUDIT_USER_TEMPLATE,
    EXTRACT_SYSTEM,
    EXTRACT_USER_TEMPLATE,
    _load_prompt,
    _split_system_user,
    build_audit_messages,
    build_extract_messages,
)

# ── Fixtures ──────────────────────────────────────────────────────────────────


def _fake_prompt(before: str, after: str) -> str:
    """Join content around the split marker for testing ``_split_system_user``."""
    return f"{before}\n\n### INPUT DATA\n\n{after}"


# ── _split_system_user ────────────────────────────────────────────────────────


class TestSplitSystemUser:
    def test_splits_at_marker(self) -> None:
        """Happy path: content before and after the marker is split correctly."""
        system, user = _split_system_user(_fake_prompt("system part", "user part"))
        assert system == "system part"
        assert user == "### INPUT DATA\n\nuser part"

    def test_strips_whitespace(self) -> None:
        """Leading/trailing whitespace is stripped from both parts."""
        system, user = _split_system_user(
            "  \nsystem content  \n\n### INPUT DATA\n\n  user content  "
        )
        assert system == "system content"
        assert user == "### INPUT DATA\n\n  user content"

    def test_raises_on_missing_marker(self) -> None:
        """ValueError raised when ``### INPUT DATA`` is not found."""
        with pytest.raises(ValueError, match="missing.*INPUT DATA"):
            _split_system_user("no marker here")

    def test_empty_before_marker(self) -> None:
        """Empty system part is allowed (edge case)."""
        system, user = _split_system_user("### INPUT DATA\n\ncontent")
        assert system == ""
        assert user == "### INPUT DATA\n\ncontent"


# ── _load_prompt ──────────────────────────────────────────────────────────────


class TestLoadPrompt:
    def test_loads_existing_file(self) -> None:
        """Known files in the prompts directory load without error."""
        text = _load_prompt("extraction.prompt.md")
        assert "### INPUT DATA" in text
        assert "{{source_text}}" in text

    def test_loads_audit_prompt(self) -> None:
        """Audit prompt loads and contains expected placeholders."""
        text = _load_prompt("audit.prompt.md")
        assert "### INPUT DATA" in text
        assert "{{extracted_json}}" in text


# ── Module-level loaded constants ──────────────────────────────────────────────


class TestModuleLevelConstants:
    """Verify EXTRACT/AUDIT strings are correctly split at import time."""

    def test_extract_system_is_not_empty(self) -> None:
        assert EXTRACT_SYSTEM

    def test_extract_user_template_is_not_empty(self) -> None:
        assert EXTRACT_USER_TEMPLATE

    def test_audit_system_is_not_empty(self) -> None:
        assert AUDIT_SYSTEM

    def test_audit_user_template_is_not_empty(self) -> None:
        assert AUDIT_USER_TEMPLATE

    def test_system_missing_marker(self) -> None:
        """System prompt does NOT contain the split marker."""
        assert "### INPUT DATA" not in EXTRACT_SYSTEM
        assert "### INPUT DATA" not in AUDIT_SYSTEM

    def test_user_template_contains_marker(self) -> None:
        """User template DOES contain the split marker (start of template)."""
        assert "### INPUT DATA" in EXTRACT_USER_TEMPLATE
        assert "### INPUT DATA" in AUDIT_USER_TEMPLATE


# ── build_extract_messages ────────────────────────────────────────────────────


class TestBuildExtractMessages:
    def test_returns_two_messages(self) -> None:
        msgs = build_extract_messages(title="Test", source_text="Content")
        assert len(msgs) == 2

    def test_first_is_system_second_is_user(self) -> None:
        msgs = build_extract_messages(title="Test", source_text="Content")
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"

    def test_source_text_rendered(self) -> None:
        msgs = build_extract_messages(title="T", source_text="Hello World")
        assert "Hello World" in msgs[1]["content"]

    def test_title_rendered(self) -> None:
        msgs = build_extract_messages(title="My Paper", source_text="Content")
        assert "My Paper" in msgs[1]["content"]

    def test_system_content_is_exactly_extract_system(self) -> None:
        msgs = build_extract_messages(title="T", source_text="S")
        assert msgs[0]["content"] == EXTRACT_SYSTEM


# ── build_audit_messages ──────────────────────────────────────────────────────


class TestBuildAuditMessages:
    def test_returns_two_messages(self) -> None:
        msgs = build_audit_messages(
            title="Test", source_text="Content", extracted_json="{}"
        )
        assert len(msgs) == 2

    def test_first_is_system_second_is_user(self) -> None:
        msgs = build_audit_messages(
            title="Test", source_text="Content", extracted_json="{}"
        )
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"

    def test_source_text_rendered(self) -> None:
        msgs = build_audit_messages(
            title="T", source_text="Hello Audit", extracted_json="{}"
        )
        assert "Hello Audit" in msgs[1]["content"]

    def test_title_rendered(self) -> None:
        msgs = build_audit_messages(
            title="Audited Paper", source_text="Content", extracted_json="{}"
        )
        assert "Audited Paper" in msgs[1]["content"]

    def test_extracted_json_rendered(self) -> None:
        json_str = '{"entities":[], "relationships":[]}'
        msgs = build_audit_messages(
            title="T", source_text="S", extracted_json=json_str
        )
        assert json_str in msgs[1]["content"]

    def test_retry_note_appended(self) -> None:
        msgs = build_audit_messages(
            title="T", source_text="S", extracted_json="{}", retry_note=True
        )
        assert "[RETRY NOTE]" in msgs[1]["content"]

    def test_retry_note_not_appended_by_default(self) -> None:
        msgs = build_audit_messages(
            title="T", source_text="S", extracted_json="{}"
        )
        assert "[RETRY NOTE]" not in msgs[1]["content"]

    def test_validation_errors_omitted_by_default(self) -> None:
        """No ``{{validation_errors}}`` leak when parameter is not provided."""
        msgs = build_audit_messages(
            title="T", source_text="S", extracted_json="{}"
        )
        assert "{{validation_errors}}" not in msgs[1]["content"]

    def test_validation_errors_rendered(self) -> None:
        """Validation errors text is injected into the user content."""
        errors = "- TYPE_ERROR at entity.type: invalid type"
        msgs = build_audit_messages(
            title="T",
            source_text="S",
            extracted_json="{}",
            validation_errors=errors,
        )
        assert errors in msgs[1]["content"]
        assert "{{validation_errors}}" not in msgs[1]["content"]

    def test_validation_errors_empty_string(self) -> None:
        """Explicit empty string is handled without error."""
        msgs = build_audit_messages(
            title="T",
            source_text="S",
            extracted_json="{}",
            validation_errors="",
        )
        assert "{{validation_errors}}" not in msgs[1]["content"]

    def test_system_content_is_exactly_audit_system(self) -> None:
        msgs = build_audit_messages(
            title="T", source_text="S", extracted_json="{}"
        )
        assert msgs[0]["content"] == AUDIT_SYSTEM


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_empty_title(self) -> None:
        """Empty title should still produce valid messages."""
        msgs = build_extract_messages(title="", source_text="Content")
        assert len(msgs) == 2

    def test_empty_source_text(self) -> None:
        """Empty source text should still produce valid messages."""
        msgs = build_extract_messages(title="T", source_text="")
        assert len(msgs) == 2

    def test_special_chars_in_source_text(self) -> None:
        """Special characters should pass through unmodified."""
        text = "αβγ & <html> \\n {curly}"
        msgs = build_extract_messages(title="T", source_text=text)
        assert text in msgs[1]["content"]

    def test_large_extracted_json(self) -> None:
        """Large JSON string in audit should pass through."""
        big_json = '{"a":' + '"x" * 5000' + "}"
        msgs = build_audit_messages(
            title="T", source_text="S", extracted_json=big_json
        )
        assert len(msgs) == 2
        assert big_json in msgs[1]["content"]
