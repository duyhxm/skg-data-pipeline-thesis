"""Unit tests for affiliation extraction prompt rendering.

Verifies that prompts are correctly split into system + user messages,
that ``{{placeholders}}`` are resolved, and that unknown placeholders
raise ``ValueError``.
"""

from __future__ import annotations

import pytest

from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.prompts import (
    AffiliationExtractionPrompts,
)


class TestRenderExtraction:
    """Tests for ``render_extraction()``."""

    def test_returns_system_and_user_messages(self) -> None:
        """Happy path: content placeholder resolved, two messages returned."""
        prompts = AffiliationExtractionPrompts()

        markdown = "# Sample\n\nAlice Smith"
        messages = prompts.render_extraction(content=markdown)

        assert len(messages) == 2
        assert messages[0].role == "system"
        assert messages[1].role == "user"
        assert "{{content}}" not in messages[1].content
        assert "{{" not in messages[1].content
        assert "Alice Smith" in messages[1].content

    def test_system_message_contains_role_instruction(self) -> None:
        """System message should contain the # ROLE section."""
        prompts = AffiliationExtractionPrompts()
        messages = prompts.render_extraction(content="# Test")
        assert "Academic Header Parser" in messages[0].content


class TestRenderFix:
    """Tests for ``render_fix()``."""

    def test_returns_system_and_user_messages(self) -> None:
        """Happy path: all fix placeholders resolved, two messages."""
        prompts = AffiliationExtractionPrompts()

        original_markdown = "# Original Header"
        invalid_json = '{"audit":{"confidence":"Medium-High"}}'
        validation_errors = "- ENUM_ERROR at audit.confidence: invalid value"

        messages = prompts.render_fix(
            original_markdown=original_markdown,
            invalid_json=invalid_json,
            validation_errors=validation_errors,
        )

        assert len(messages) == 2
        assert messages[0].role == "system"
        assert messages[1].role == "user"
        assert "{{original_markdown}}" not in messages[1].content
        assert "{{invalid_json}}" not in messages[1].content
        assert "{{validation_errors}}" not in messages[1].content
        assert "{{" not in messages[1].content
        assert original_markdown in messages[1].content
        assert invalid_json in messages[1].content
        assert validation_errors in messages[1].content

    def test_system_message_contains_role_instruction(self) -> None:
        """System message should contain the # ROLE section."""
        prompts = AffiliationExtractionPrompts()
        messages = prompts.render_fix(
            original_markdown="# Orig",
            invalid_json="{}",
            validation_errors="none",
        )
        assert "academic data validator" in messages[0].content


class TestUnknownPlaceholder:
    """``render_fix`` must raise ``ValueError`` when placeholders remain
    unresolved — this catches prompt-template drift early."""

    def test_raises_on_unknown_placeholder(self, tmp_path) -> None:
        """Unknown ``{{placeholder}}`` raises ``ValueError`` at render time.

        The test prompt files MUST include the split markers so that
        construction succeeds; the unknown placeholder is left in the
        *user template* to trigger the error at render time.
        """
        prompt_dir = tmp_path / "prompts"
        prompt_dir.mkdir()
        (prompt_dir / "extraction.prompt.md").write_text(
            "# FEW-SHOT EXAMPLES\n\nInput: {{content}}",
            encoding="utf-8",
        )
        (prompt_dir / "fix.prompt.md").write_text(
            "# INPUT CONTEXT\n\n"
            "A={{original_markdown}} "
            "B={{invalid_json}} "
            "C={{validation_errors}} "
            "D={{unknown}}",
            encoding="utf-8",
        )
        prompts = AffiliationExtractionPrompts(prompt_dir=prompt_dir)

        with pytest.raises(ValueError, match="Unresolved prompt placeholders"):
            prompts.render_fix(
                original_markdown="m",
                invalid_json="{}",
                validation_errors="none",
            )

    def test_raises_on_missing_marker_in_extraction(self, tmp_path) -> None:
        """Missing marker in extraction prompt raises at construction time
        (fail-fast)."""
        prompt_dir = tmp_path / "prompts"
        prompt_dir.mkdir()
        (prompt_dir / "extraction.prompt.md").write_text(
            "No marker here",
            encoding="utf-8",
        )
        (prompt_dir / "fix.prompt.md").write_text(
            "# INPUT CONTEXT\n\nok",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="missing the split marker"):
            AffiliationExtractionPrompts(prompt_dir=prompt_dir)

    def test_raises_on_missing_marker_in_fix(self, tmp_path) -> None:
        """Missing marker in fix prompt raises at construction time."""
        prompt_dir = tmp_path / "prompts"
        prompt_dir.mkdir()
        (prompt_dir / "extraction.prompt.md").write_text(
            "# FEW-SHOT EXAMPLES\n\nok",
            encoding="utf-8",
        )
        (prompt_dir / "fix.prompt.md").write_text(
            "No marker here",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="missing the split marker"):
            AffiliationExtractionPrompts(prompt_dir=prompt_dir)
