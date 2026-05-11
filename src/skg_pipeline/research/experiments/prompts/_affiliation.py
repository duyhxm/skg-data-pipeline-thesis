"""Benchmark prompt wrapper for affiliation extraction production module.

Normalizes the ``AffiliationExtractionPrompts`` interface so the benchmark
thin loop can use a uniform call signature across all tasks.
"""

from __future__ import annotations

from typing import Any

from skg_pipeline.infrastructure.base_clients.llm.port import LlmMessage
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.prompts import (  # type: ignore[attr-defined]
    AffiliationExtractionPrompts,
)


class _AffiliationPromptWrapper:
    """Thin wrapper normalizing AffiliationExtractionPrompts for benchmark use.

    The production ``AffiliationExtractionPrompts.render_extraction()`` only
    accepts ``content`` (no ``title``/``metadata``). This wrapper adds those
    params (ignored) so the thin loop can use a uniform call signature.
    """

    def __init__(self) -> None:
        self._prompts = AffiliationExtractionPrompts()

    def render_extraction(
        self,
        *,
        content: str,
        title: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> list[LlmMessage]:
        """Render the extraction prompt, delegating to the production class.

        ``title`` and ``metadata`` are accepted for interface compatibility
        but ignored — affiliation page-1 markdown already contains the title.

        Args:
            content: The page-1 markdown text.
            title: Paper title (ignored — page-1 markdown already has it).
            metadata: Optional metadata (ignored by affiliation extraction).

        Returns:
            Two ``LlmMessage`` objects:
            ``[{"role": "system", …}, {"role": "user", …}]``.
        """
        del title, metadata  # Not needed — page-1 markdown already has title
        return self._prompts.render_extraction(content=content)

    def render_fix(
        self,
        *,
        title: str = "",
        original_markdown: str,
        invalid_json: str,
        validation_errors: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[LlmMessage]:
        """Render the fix prompt, delegating to the production class.

        Args:
            title: Paper title (ignored by fix prompt).
            original_markdown: The page-1 markdown originally passed.
            invalid_json: The raw LLM response that failed validation.
            validation_errors: Formatted error string from
                ``ResponseValidator.format_errors_for_retry()``.
            metadata: Optional metadata (ignored by affiliation extraction).

        Returns:
            Two ``LlmMessage`` objects:
            ``[{"role": "system", …}, {"role": "user", …}]``.
        """
        del title, metadata
        return self._prompts.render_fix(
            original_markdown=original_markdown,
            invalid_json=invalid_json,
            validation_errors=validation_errors,
        )

    # NOTE: _AffiliationPromptWrapper has render_fix() — benchmark loop
    # checks hasattr(prompt, 'render_fix') before attempting retry.
