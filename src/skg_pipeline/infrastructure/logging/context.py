"""Context-bound logging helpers for structured runtime events."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, Iterator

_LOG_CONTEXT: ContextVar[dict[str, Any]] = ContextVar(
    "skg_pipeline_log_context",
    default={},
)


def get_log_context() -> dict[str, Any]:
    """Return a defensive copy of the current logging context."""

    return dict(_LOG_CONTEXT.get())


def clear_log_context() -> None:
    """Reset logging context for the active execution scope."""

    _LOG_CONTEXT.set({})


def bind_log_context(**fields: Any) -> dict[str, Any]:
    """Merge fields into the current logging context."""

    current_context = dict(_LOG_CONTEXT.get())
    for key, value in fields.items():
        if value is None:
            continue
        current_context[str(key)] = value

    _LOG_CONTEXT.set(current_context)
    return dict(current_context)


def push_log_context(**fields: Any) -> Token[dict[str, Any]]:
    """Push a context snapshot and return the contextvar token."""

    current_context = dict(_LOG_CONTEXT.get())
    for key, value in fields.items():
        if value is None:
            continue
        current_context[str(key)] = value

    return _LOG_CONTEXT.set(current_context)


def reset_log_context(token: Token[dict[str, Any]]) -> None:
    """Restore logging context using a previously captured token."""

    _LOG_CONTEXT.reset(token)


@contextmanager
def scoped_log_context(**fields: Any) -> Iterator[dict[str, Any]]:
    """Apply temporary logging context fields within a scoped block."""

    token = push_log_context(**fields)
    try:
        yield dict(_LOG_CONTEXT.get())
    finally:
        reset_log_context(token)
