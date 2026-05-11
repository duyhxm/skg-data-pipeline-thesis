"""Benchmark prompt wrapper for ontology extraction production module.

Ontology uses module-level functions (not a class). This wrapper provides
``render_extraction()`` and ``render_audit()`` interfaces for the benchmark
thin loop. Ontology has NO fix step — it uses audit instead.
"""

from __future__ import annotations

from typing import Any

from skg_pipeline.infrastructure.base_clients.llm.port import LlmMessage


class _OntologyPromptWrapper:
    """Thin adapter wrapping ontology_extraction.prompts module-level functions.

    Provides ``render_extraction()`` and ``render_audit()`` methods.
    No ``render_fix()`` — ontology uses audit instead of fix.
    """

    def __init__(self) -> None:
        from skg_pipeline.modules.stage5_semantic_extraction.ontology_extraction.prompts import (  # type: ignore[attr-defined]
            build_extract_messages,
            build_audit_messages,
        )
        self._build_extract = build_extract_messages
        self._build_audit = build_audit_messages

    def render_extraction(
        self,
        *,
        content: str,
        title: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> list[LlmMessage]:
        """Render the extraction prompt.

        Delegates to ``build_extract_messages(title=, source_text=)``.
        ``metadata`` is accepted for interface compatibility but ignored.

        Args:
            content: The input text (abstract or p1 markdown) to extract
                ontology entities from.
            title: Paper title.
            metadata: Optional metadata (ignored by ontology extraction).

        Returns:
            A list of two LlmMessage objects: ``[system_msg, user_msg]``.
        """
        del metadata
        messages = self._build_extract(title=title, source_text=content)
        return [LlmMessage(**msg) for msg in messages]

    def render_audit(
        self,
        *,
        title: str,
        source_text: str,
        extraction_output: str,
    ) -> list[LlmMessage]:
        """Render the audit prompt.

        Delegates to ``build_audit_messages()`` with the original paper
        content and extraction output for cross-checking.

        Args:
            title: Paper title.
            source_text: Original paper content (abstract/markdown) used
                by audit to verify extraction against source.
            extraction_output: The raw extraction JSON string from the
                extraction step, passed to the audit step for review.

        Returns:
            A list of two LlmMessage objects: ``[system_msg, user_msg]``.
        """
        messages = self._build_audit(
            title=title,
            source_text=source_text,
            extracted_json=extraction_output,
            retry_note=False,
            validation_errors="",
        )
        return [LlmMessage(**msg) for msg in messages]

    # NOTE: No render_fix() — ontology uses render_audit() instead.
    # Benchmark loop detects this via hasattr(prompt, 'render_audit').
