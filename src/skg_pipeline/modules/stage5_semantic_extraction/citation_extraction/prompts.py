from __future__ import annotations

from pathlib import Path

_PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def _load_prompt(filename: str) -> str:
    return (_PROMPT_DIR / filename).read_text(encoding="utf-8")


def _split_system_user(full_prompt: str) -> tuple[str, str]:
    """Split full prompt at # FEW-SHOT EXAMPLES marker.

    Everything before → system. From marker onward → user template.
    """
    marker = "# FEW-SHOT EXAMPLES"
    idx = full_prompt.find(marker)
    if idx == -1:
        raise ValueError(f"Prompt file missing '{marker}' marker")
    system = full_prompt[:idx].strip()
    user = full_prompt[idx:].strip()
    return system, user


_raw = _load_prompt("extraction.prompt.md")
EXTRACTION_SYSTEM_PROMPT: str
EXTRACTION_USER_TEMPLATE: str
EXTRACTION_SYSTEM_PROMPT, EXTRACTION_USER_TEMPLATE = _split_system_user(_raw)
