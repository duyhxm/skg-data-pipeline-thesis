"""Tests for _OntologyPromptWrapper.

Verifies the thin adapter correctly wraps ontology production module
module-level functions (build_extract_messages, build_audit_messages)
into a consistent class interface for the benchmark thin loop.
"""

from __future__ import annotations

from skg_pipeline.infrastructure.base_clients.llm.port import LlmMessage
from skg_pipeline.research.experiments.prompts._ontology import (
    _OntologyPromptWrapper,
)


class TestOntologyPromptWrapper:
    """Suite for _OntologyPromptWrapper."""

    def test_render_extraction_returns_llm_messages(self) -> None:
        """Happy path: render_extraction returns valid LlmMessage list."""
        wrapper = _OntologyPromptWrapper()
        messages = wrapper.render_extraction(
            content="This is an abstract about knowledge graphs.",
            title="A Paper About Knowledge Graphs",
        )

        assert len(messages) == 2
        for msg in messages:
            assert isinstance(msg, LlmMessage)
            assert msg.role in ("system", "user")
            assert isinstance(msg.content, str)
            assert len(msg.content) > 0

        # First message should be system, second should be user
        assert messages[0].role == "system"
        assert messages[1].role == "user"

        # User content should contain the title and source_text
        assert "A Paper About Knowledge Graphs" in messages[1].content
        assert "This is an abstract about knowledge graphs." in messages[1].content

    def test_render_extraction_without_title(self) -> None:
        """render_extraction works with empty title."""
        wrapper = _OntologyPromptWrapper()
        messages = wrapper.render_extraction(
            content="Some abstract text.",
            title="",
        )

        assert len(messages) == 2
        assert isinstance(messages[1], LlmMessage)
        assert messages[1].role == "user"

    def test_render_extraction_metadata_ignored(self) -> None:
        """render_extraction accepts metadata but ignores it."""
        wrapper = _OntologyPromptWrapper()
        messages = wrapper.render_extraction(
            content="Abstract.",
            title="Title",
            metadata={"model": "test-model", "temperature": 0.1},
        )

        assert len(messages) == 2
        for msg in messages:
            assert isinstance(msg, LlmMessage)

    def test_render_audit_returns_llm_messages(self) -> None:
        """Happy path: render_audit returns valid LlmMessage list."""
        wrapper = _OntologyPromptWrapper()
        extraction_output = '{"entities": [{"name": "Knowledge Graph", "type": "concept"}]}'
        messages = wrapper.render_audit(
            title="A Paper About Knowledge Graphs",
            source_text="This is the paper content for audit.",
            extraction_output=extraction_output,
        )

        assert len(messages) == 2
        for msg in messages:
            assert isinstance(msg, LlmMessage)
            assert msg.role in ("system", "user")
            assert isinstance(msg.content, str)
            assert len(msg.content) > 0

        assert messages[0].role == "system"
        assert messages[1].role == "user"

        # Audit user content should contain the extracted JSON
        assert extraction_output in messages[1].content

    def test_render_audit_works_with_empty_output(self) -> None:
        """Failure path: empty extraction_output does not crash."""
        wrapper = _OntologyPromptWrapper()
        messages = wrapper.render_audit(
            title="Paper Title",
            source_text="",
            extraction_output="",
        )

        assert len(messages) == 2
        for msg in messages:
            assert isinstance(msg, LlmMessage)
            assert isinstance(msg.content, str)

    def test_no_render_fix(self) -> None:
        """hasattr(wrapper, 'render_fix') returns False."""
        wrapper = _OntologyPromptWrapper()
        assert not hasattr(wrapper, "render_fix")

    def test_has_render_audit(self) -> None:
        """hasattr(wrapper, 'render_audit') returns True."""
        wrapper = _OntologyPromptWrapper()
        assert hasattr(wrapper, "render_audit")

    def test_has_render_extraction(self) -> None:
        """hasattr(wrapper, 'render_extraction') returns True."""
        wrapper = _OntologyPromptWrapper()
        assert hasattr(wrapper, "render_extraction")

    def test_does_not_import_from_framework(self) -> None:
        """Regression: wrapper does NOT import from research.experiments.framework."""
        import inspect

        source_file = inspect.getfile(_OntologyPromptWrapper)

        with open(source_file) as f:
            content = f.read()

        # Should not import from framework or any framework submodule
        assert "from skg_pipeline.research.experiments.framework" not in content
        assert "from skg_pipeline.research.experiments.core" not in content
        assert "from ..framework" not in content

    # ── Explicit delegation tests ───────────────────────────────────────────

    def test_render_extraction_delegates_to_production(self) -> None:
        """render_extraction delegates to production build_extract_messages.

        Verifies that the production function is called by checking both
        title and source_text appear in the rendered output.
        """
        wrapper = _OntologyPromptWrapper()
        messages = wrapper.render_extraction(
            content="Abstract about transfer learning.",
            title="Transfer Learning Paper",
        )

        assert len(messages) == 2
        # Production function places title and source_text in user message
        assert "Transfer Learning Paper" in messages[1].content
        assert "Abstract about transfer learning." in messages[1].content
        assert messages[0].role == "system"
        assert messages[1].role == "user"

    def test_render_audit_delegates_to_production(self) -> None:
        """render_audit delegates to production build_audit_messages.

        Verifies the extraction_output JSON is passed through to the
        production function by checking it appears in the rendered output.
        """
        wrapper = _OntologyPromptWrapper()
        extraction_output = '{"entities": [{"name": "Knowledge Graph", "type": "concept"}]}'
        messages = wrapper.render_audit(
            title="Paper About Knowledge Graphs",
            source_text="Paper content for audit verification.",
            extraction_output=extraction_output,
        )

        assert len(messages) == 2
        # The extraction output should appear in the audit user message
        assert extraction_output in messages[1].content
        assert messages[0].role == "system"
        assert messages[1].role == "user"

    def test_has_render_audit_not_render_fix(self) -> None:
        """hasattr contract: render_audit present, render_fix absent."""
        wrapper = _OntologyPromptWrapper()
        assert hasattr(wrapper, "render_audit")
        assert not hasattr(wrapper, "render_fix")

    def test_render_audit_accepts_empty_extraction_output(self) -> None:
        """render_audit with empty string still produces valid messages."""
        wrapper = _OntologyPromptWrapper()
        messages = wrapper.render_audit(
            title="Paper Title",
            source_text="",
            extraction_output="",
        )

        assert len(messages) == 2
        for msg in messages:
            assert isinstance(msg, LlmMessage)
            assert isinstance(msg.content, str)
