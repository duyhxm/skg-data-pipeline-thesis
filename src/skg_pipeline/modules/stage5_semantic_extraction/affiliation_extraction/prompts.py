"""Prompt loading and rendering for affiliation extraction.

Loads co-located prompt templates from the ``prompts/`` directory,
splits each at a designated marker into system and user template parts,
and renders LLM messages with input content.
"""

from __future__ import annotations

import re
from pathlib import Path

from skg_pipeline.infrastructure.base_clients.llm.port import LlmMessage

_PLACEHOLDER_PATTERN = re.compile(r"\{\{[^{}]+\}\}")

# Markers used to split prompt files into system + user parts.
# Everything before the marker → system prompt (static instructions).
# From the marker onward → user template (contains {{placeholders}}).
_EXTRACTION_SPLIT_MARKER = "# FEW-SHOT EXAMPLES"
_FIX_SPLIT_MARKER = "# INPUT CONTEXT"

# Default path: co-located ``prompts/`` directory next to this file.
_DEFAULT_PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


class AffiliationExtractionPrompts:
    """Load markdown prompt templates and render LLM messages.

    Each prompt file is split at a marker into a **system** part
    (role, instructions, rules, output schema) and a **user** part
    (few-shot examples + ``{{placeholders}}`` that are filled at render time).

    ``render_extraction()`` and ``render_fix()`` each return two
    ``LlmMessage`` objects: first ``role="system"``, then ``role="user"``.

    Args:
        prompt_dir: Override the prompt directory (defaults to the
            co-located ``prompts/`` directory). Used in tests with
            ``tmp_path`` fixtures.
    """

    def __init__(self, prompt_dir: Path | None = None) -> None:
        base_dir = prompt_dir if prompt_dir is not None else _DEFAULT_PROMPT_DIR

        # ── Load and split extraction prompt ────────────────────────────
        raw_extraction = self._load_file(base_dir / "extraction.prompt.md")
        self._extraction_system, self._extraction_user_template = self._split(
            raw_extraction, _EXTRACTION_SPLIT_MARKER,
            "extraction.prompt.md",
        )

        # ── Load and split fix prompt ───────────────────────────────────
        raw_fix = self._load_file(base_dir / "fix.prompt.md")
        self._fix_system, self._fix_user_template = self._split(
            raw_fix, _FIX_SPLIT_MARKER,
            "fix.prompt.md",
        )

    # ── Public API ──────────────────────────────────────────────────────

    def render_extraction(self, *, content: str) -> list[LlmMessage]:
        """Render the extraction prompt with page-1 markdown content.

        Args:
            content: The actual page-1 markdown text.

        Returns:
            Two ``LlmMessage`` objects:
            ``[{"role": "system", …}, {"role": "user", …}]``.
        """
        user_content = self._render_template(
            self._extraction_user_template,
            {"content": content},
        )
        return [
            LlmMessage(role="system", content=self._extraction_system),
            LlmMessage(role="user", content=user_content),
        ]

    def render_fix(
        self,
        *,
        original_markdown: str,
        invalid_json: str,
        validation_errors: str,
    ) -> list[LlmMessage]:
        """Render the fix prompt with original markdown and validation errors.

        Args:
            original_markdown: The page-1 markdown originally passed.
            invalid_json: The raw LLM response that failed validation.
            validation_errors: Formatted error string from
                ``ResponseValidator.format_errors_for_retry()``.

        Returns:
            Two ``LlmMessage`` objects:
            ``[{"role": "system", …}, {"role": "user", …}]``.
        """
        user_content = self._render_template(
            self._fix_user_template,
            {
                "original_markdown": original_markdown,
                "invalid_json": invalid_json,
                "validation_errors": validation_errors,
            },
        )
        return [
            LlmMessage(role="system", content=self._fix_system),
            LlmMessage(role="user", content=user_content),
        ]

    # ── Internal helpers ────────────────────────────────────────────────

    @staticmethod
    def _load_file(path: Path) -> str:
        """Read a prompt file from disk."""
        return path.read_text(encoding="utf-8")

    @staticmethod
    def _split(full_prompt: str, marker: str, filename: str) -> tuple[str, str]:
        """Split a prompt at *marker* into ``(system, user_template)``.

        Raises:
            ValueError: If *marker* is not found in *full_prompt*.
        """
        idx = full_prompt.find(marker)
        if idx == -1:
            raise ValueError(
                f"Prompt file '{filename}' is missing the split marker "
                f"'{marker}'. Every prompt file must contain this marker "
                "to separate system instructions from the user template."
            )
        system = full_prompt[:idx].strip()
        user_template = full_prompt[idx:].strip()
        return system, user_template

    def _render_template(self, template: str, replacements: dict[str, str]) -> str:
        """Replace ``{{key}}`` placeholders and verify none remain."""
        rendered = template
        for key, value in replacements.items():
            rendered = rendered.replace(f"{{{{{key}}}}}", value)

        unresolved = _PLACEHOLDER_PATTERN.findall(rendered)
        if unresolved:
            unresolved_tokens = ", ".join(sorted(set(unresolved)))
            raise ValueError(f"Unresolved prompt placeholders: {unresolved_tokens}")
        return rendered
