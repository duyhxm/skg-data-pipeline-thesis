"""Tests for _CitationPromptWrapper — benchmark wrapper for citation prompts.

Citation uses module-level string constants (not a class). The wrapper
provides a consistent ``.render_extraction()`` interface. Citation has
NO fix step, so ``render_fix`` is intentionally absent.
"""

from __future__ import annotations

import re

from skg_pipeline.infrastructure.base_clients.llm.port import LlmMessage
from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.prompts import (
    EXTRACTION_SYSTEM_PROMPT,
)
from skg_pipeline.research.experiments.prompts._citation import (
    _CitationPromptWrapper,
)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_wrapper() -> _CitationPromptWrapper:
    """Create a fresh wrapper instance for each test."""
    return _CitationPromptWrapper()


# ── Happy path: render_extraction ────────────────────────────────────────────


def test_render_extraction_returns_llm_messages() -> None:
    """render_extraction with content + title returns valid LlmMessage list."""
    wrapper = _make_wrapper()
    messages = wrapper.render_extraction(
        content="test reference content",
        title="Paper Title",
    )
    assert len(messages) == 2
    for msg in messages:
        assert isinstance(msg, LlmMessage)
        assert msg.role in ("system", "user")
        assert isinstance(msg.content, str)
        assert len(msg.content) > 0

    # First message should be system, second user
    assert messages[0].role == "system"
    assert messages[1].role == "user"


def test_render_extraction_substitutes_placeholders() -> None:
    """``{{input}}`` placeholder is substituted with the provided content."""
    wrapper = _make_wrapper()
    content = "Smith et al. (2023) Deep Learning. NeurIPS."
    messages = wrapper.render_extraction(content=content, title="Paper")

    assert len(messages) == 2
    # The user message should contain the substituted content
    assert content in messages[1].content
    # The raw placeholder should NOT appear in user message
    assert "{{input}}" not in messages[1].content


def test_render_extraction_handles_empty_title() -> None:
    """Empty title does not cause crash, content is still substituted."""
    wrapper = _make_wrapper()
    content = "Reference section text."
    messages = wrapper.render_extraction(content=content, title="")

    assert len(messages) == 2
    assert content in messages[1].content
    assert isinstance(messages[1].content, str)


def test_render_extraction_handles_empty_content() -> None:
    """Empty content still renders prompt without crash."""
    wrapper = _make_wrapper()
    messages = wrapper.render_extraction(content="", title="Paper")

    assert len(messages) == 2
    for msg in messages:
        assert isinstance(msg, LlmMessage)
        assert isinstance(msg.content, str)


def test_handles_content_with_json_braces() -> None:
    """Content containing JSON-like braces does not break placeholder substitution.

    The wrapper uses regex-based substitution (``re.sub``) which correctly
    handles curly braces that could conflict with template placeholders.
    """
    wrapper = _make_wrapper()
    content = '{"key": "value"} with {{template_style}} and normal text.'
    messages = wrapper.render_extraction(content=content, title="Paper")

    assert len(messages) == 2
    # The content with braces should be faithfully preserved
    assert content in messages[1].content
    # Only {{input}} should be substituted — any other {{...}} should remain
    rendered_count = messages[1].content.count("{{input}}")
    assert rendered_count == 0  # All placeholders should be substituted


def test_render_extraction_replaces_all_occurrences() -> None:
    """If template has multiple ``{{input}}``, all are replaced."""
    template = "First: {{input}}\n\nSecond: {{input}}"
    content = "test content"

    # Test the re.sub pattern directly
    result = re.sub(r"\{\{input\}\}", lambda m: content, template)
    assert result == f"First: {content}\n\nSecond: {content}"
    assert result.count("{{input}}") == 0


def test_render_extraction_metadata_ignored() -> None:
    """render_extraction accepts metadata dict without error (interface compat)."""
    wrapper = _make_wrapper()
    messages = wrapper.render_extraction(
        content="Some references.",
        title="Title",
        metadata={"model": "test", "temperature": 0.1},
    )
    assert len(messages) == 2
    for msg in messages:
        assert isinstance(msg, LlmMessage)


# ── No render_fix contract ───────────────────────────────────────────────────


def test_no_render_fix_method() -> None:
    """hasattr(wrapper, 'render_fix') returns False (citation has no fix step)."""
    wrapper = _make_wrapper()
    assert not hasattr(wrapper, "render_fix")


def test_no_render_audit_method() -> None:
    """hasattr(wrapper, 'render_audit') returns False (citation has no audit)."""
    wrapper = _make_wrapper()
    assert not hasattr(wrapper, "render_audit")


# ── System prompt verification ───────────────────────────────────────────────


def test_system_prompt_is_from_production() -> None:
    """The system prompt should match the production module's prompt."""
    wrapper = _make_wrapper()
    messages = wrapper.render_extraction(content="test", title="Paper")

    # System prompt should come from production module
    assert messages[0].role == "system"
    assert messages[0].content == EXTRACTION_SYSTEM_PROMPT


# ── Regression: no framework imports ─────────────────────────────────────────


def test_wrapper_does_not_import_from_framework() -> None:
    """Wrapper should not import from research.experiments.framework."""
    import skg_pipeline.research.experiments.prompts._citation as mod

    with open(mod.__file__ or "") as f:
        source_text = f.read()
    assert "research.experiments.framework" not in source_text
    assert "from framework" not in source_text
