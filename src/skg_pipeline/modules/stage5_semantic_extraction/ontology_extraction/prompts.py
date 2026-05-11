"""Prompt loader for ontology extraction.

Loads co-located EXTRACT and AUDIT prompts from the ``prompts/`` directory,
splits each at the ``### INPUT DATA`` marker into system and user template parts,
and provides message builder functions for LLM calls.
"""

from __future__ import annotations

from pathlib import Path

_PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def _load_prompt(filename: str) -> str:
    """Load the full prompt text from a file in the prompts directory.

    Args:
        filename: Name of the prompt file (e.g. ``"extraction.prompt.md"``).

    Returns:
        The full prompt text.
    """
    return (_PROMPT_DIR / filename).read_text(encoding="utf-8")


def _split_system_user(full_prompt: str) -> tuple[str, str]:
    """Split a prompt at the ``### INPUT DATA`` marker.

    Everything before the marker (trimmed) becomes the system prompt.
    Everything from the marker onward (trimmed) becomes the user template.

    Args:
        full_prompt: The full prompt text loaded from file.

    Returns:
        A ``(system_prompt, user_template)`` tuple.

    Raises:
        ValueError: If the ``### INPUT DATA`` marker is not found in the prompt.
    """
    marker = "### INPUT DATA"
    idx = full_prompt.find(marker)
    if idx == -1:
        raise ValueError(
            f"Prompt file missing '{marker}' marker. "
            f"Prompt files must contain '{marker}' for system/user split."
        )
    return full_prompt[:idx].strip(), full_prompt[idx:].strip()


# ── Load prompts at import time ──────────────────────────────────────────────

EXTRACT_SYSTEM: str
EXTRACT_USER_TEMPLATE: str
EXTRACT_SYSTEM, EXTRACT_USER_TEMPLATE = _split_system_user(
    _load_prompt("extraction.prompt.md")
)

AUDIT_SYSTEM: str
AUDIT_USER_TEMPLATE: str
AUDIT_SYSTEM, AUDIT_USER_TEMPLATE = _split_system_user(
    _load_prompt("audit.prompt.md")
)


# ── Message builders ─────────────────────────────────────────────────────────


def build_extract_messages(
    *,
    title: str,
    source_text: str,
) -> list[dict[str, str]]:
    """Build messages for the extraction LLM call.

    Args:
        title: Paper title.
        source_text: The input text (abstract or p1 markdown).

    Returns:
        A list of two dicts with ``role`` and ``content`` keys:
        ``[{"role": "system", "content": EXTRACT_SYSTEM},
           {"role": "user", "content": user_content}]``
    """
    user_content = EXTRACT_USER_TEMPLATE.replace(
        "{{source_text}}", source_text
    ).replace("{{title}}", title)
    return [
        {"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": user_content},
    ]


def build_audit_messages(
    *,
    title: str,
    source_text: str,
    extracted_json: str,
    retry_note: bool = False,
    validation_errors: str = "",
) -> list[dict[str, str]]:
    """Build messages for the audit LLM call.

    Args:
        title: Paper title.
        source_text: The input text (abstract or p1 markdown).
        extracted_json: The raw extraction JSON string from Step 1.
        retry_note: If ``True``, append a note telling the LLM this is a
            retry because the previous audit output was unparseable.
        validation_errors: Validation error details to inject into the
            ``{{validation_errors}}`` placeholder. Defaults to ``""``.

    Returns:
        A list of two dicts with ``role`` and ``content`` keys.
    """
    user_content = (
        AUDIT_USER_TEMPLATE.replace("{{source_text}}", source_text)
        .replace("{{title}}", title)
        .replace("{{extracted_json}}", extracted_json)
        .replace("{{validation_errors}}", validation_errors or "")
    )
    if retry_note:
        user_content += (
            "\n\n[RETRY NOTE] The previous audit response was not valid JSON. "
            "Please ensure your response is valid JSON matching the required schema."
        )
    return [
        {"role": "system", "content": AUDIT_SYSTEM},
        {"role": "user", "content": user_content},
    ]
