"""Benchmark prompt wrapper for citation extraction production module.

Citation uses module-level string constants, not a class. This wrapper
provides a consistent ``.render_extraction()`` interface for the benchmark
thin loop.
"""

from __future__ import annotations

import re
from typing import Any

from skg_pipeline.infrastructure.base_clients.llm.port import LlmMessage
from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.prompts import (  # type: ignore[attr-defined]
    EXTRACTION_SYSTEM_PROMPT,
    EXTRACTION_USER_TEMPLATE,
)


class _CitationPromptWrapper:
    """Thin wrapper around citation production prompt strings.

    Provides ``render_extraction()`` for the benchmark thin loop.
    Citation has NO fix step, so ``render_fix`` is intentionally absent
    (benchmark loop checks ``hasattr`` before calling).
    """

    def __init__(self) -> None:
        self._system_prompt = EXTRACTION_SYSTEM_PROMPT
        self._user_template = EXTRACTION_USER_TEMPLATE

    def render_extraction(
        self,
        *,
        content: str,
        title: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> list[LlmMessage]:
        """Render the citation extraction prompt.

        Substitutes ``{{input}}`` in the user template with the provided
        ``content`` using placeholder-safe replacement (regex pattern to avoid
        conflicts with JSON braces in content).

        NOTE: ``title`` is accepted for API compatibility with the benchmark
        loop interface, but the citation prompt template does not use it.

        Args:
            content: The reference section text to extract citations from.
            title: Paper title (may be empty; not used by this prompt).
            metadata: Optional metadata (ignored by citation extraction).

        Returns:
            Two LlmMessage objects: ``[system_msg, user_msg]``.
        """
        del metadata, title  # Not used by citation extraction

        user_content = re.sub(r"\{\{input\}\}", lambda m: content, self._user_template)

        return [
            LlmMessage(role="system", content=self._system_prompt),
            LlmMessage(role="user", content=user_content),
        ]

    # NOTE: No render_fix() method — citation has no fix step.
    # Benchmark loop checks hasattr(prompt, 'render_fix') before attempting retry.
