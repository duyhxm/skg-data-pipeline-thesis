"""Tests for _AffiliationPromptWrapper — benchmark wrapper for production prompts.

Verifies the wrapper normalizes the ``AffiliationExtractionPrompts`` interface
so the benchmark thin loop can use a uniform call signature across all tasks.
"""

from __future__ import annotations

from skg_pipeline.infrastructure.base_clients.llm.port import LlmMessage
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.prompts import (
    AffiliationExtractionPrompts,
)
from skg_pipeline.research.experiments.prompts import _AffiliationPromptWrapper


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_wrapper() -> _AffiliationPromptWrapper:
    """Create a fresh wrapper instance for each test."""
    return _AffiliationPromptWrapper()


# ── Happy path: render_extraction ────────────────────────────────────────────


def test_render_extraction_returns_llm_messages() -> None:
    """render_extraction with content + title returns valid LlmMessage list."""
    wrapper = _make_wrapper()
    messages = wrapper.render_extraction(
        content="page-1 markdown",
        title="Paper",
    )
    assert len(messages) == 2
    for msg in messages:
        assert isinstance(msg, LlmMessage)
        assert msg.role in ("system", "user")
        assert isinstance(msg.content, str)
        assert len(msg.content) > 0


def test_render_extraction_ignores_title_and_metadata() -> None:
    """title and metadata are accepted without TypeError (interface compat)."""
    wrapper = _make_wrapper()
    messages = wrapper.render_extraction(
        content="page-1 markdown",
        title="Any Title",
        metadata={"key": "value"},
    )
    assert len(messages) == 2
    assert isinstance(messages[0], LlmMessage)


# ── Happy path: render_fix ────────────────────────────────────────────────────


def test_render_fix_returns_llm_messages() -> None:
    """render_fix with valid args returns valid LlmMessage list."""
    wrapper = _make_wrapper()
    messages = wrapper.render_fix(
        title="",
        original_markdown="page-1 markdown",
        invalid_json='{"authors": []}',
        validation_errors="Missing affiliations",
    )
    assert len(messages) == 2
    for msg in messages:
        assert isinstance(msg, LlmMessage)
        assert msg.role in ("system", "user")
        assert isinstance(msg.content, str)
        assert len(msg.content) > 0


def test_render_fix_accepts_metadata() -> None:
    """render_fix accepts metadata without TypeError."""
    wrapper = _make_wrapper()
    messages = wrapper.render_fix(
        title="Paper Title",
        original_markdown="page-1 markdown",
        invalid_json='{"authors": []}',
        validation_errors="Missing affiliations",
        metadata={"trial": "v2"},
    )
    assert len(messages) == 2
    assert isinstance(messages[0], LlmMessage)


# ── hasattr contract ─────────────────────────────────────────────────────────


def test_has_render_fix_returns_true() -> None:
    """hasattr(wrapper, 'render_fix') must be True for benchmark retry loop."""
    wrapper = _make_wrapper()
    assert hasattr(wrapper, "render_fix")


# ── Failure path: empty content ──────────────────────────────────────────────


def test_render_extraction_empty_content_does_not_crash() -> None:
    """Empty content still renders prompt without crash."""
    wrapper = _make_wrapper()
    messages = wrapper.render_extraction(content="")
    assert len(messages) == 2
    for msg in messages:
        assert isinstance(msg, LlmMessage)
        assert isinstance(msg.content, str)


def test_render_fix_empty_markdown_does_not_crash() -> None:
    """Empty original_markdown still renders fix prompt without crash."""
    wrapper = _make_wrapper()
    messages = wrapper.render_fix(
        title="",
        original_markdown="",
        invalid_json="{}",
        validation_errors="err",
    )
    assert len(messages) == 2
    assert isinstance(messages[0], LlmMessage)


# ── Regression: delegation only ──────────────────────────────────────────────


def test_wrapper_delegates_not_modifies_production() -> None:
    """Wrapper delegates to production class without modifying it."""
    wrapper = _make_wrapper()

    # Verify the production class is unchanged
    assert hasattr(AffiliationExtractionPrompts, "render_extraction")
    assert hasattr(AffiliationExtractionPrompts, "render_fix")
    assert not hasattr(AffiliationExtractionPrompts, "render_extraction_with_metadata")

    # Verify wrapper delegates correctly by checking that content is passed through
    # (production prompt renders `{{content}}` placeholder, so output should contain it)
    messages = wrapper.render_extraction(content="Hello World Test")
    user_msg = messages[1]
    assert user_msg.role == "user"
    assert "Hello World Test" in user_msg.content


def test_wrapper_does_not_import_from_framework() -> None:
    """Wrapper should not import from research.experiments.framework."""
    import skg_pipeline.research.experiments.prompts._affiliation as mod

    # The module itself should not import framework
    with open(mod.__file__ or "") as f:
        source_text = f.read()
    assert "research.experiments.framework" not in source_text
    assert "from framework" not in source_text
