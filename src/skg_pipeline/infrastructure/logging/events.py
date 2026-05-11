"""Helpers for constructing structured logging event payloads."""

from __future__ import annotations

from typing import Any


def build_event_extra(
    *,
    event: str,
    status: str | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Build logger extra payload with deterministic field filtering."""

    payload: dict[str, Any] = {"event": event}
    if status is not None:
        payload["status"] = status

    for key, value in fields.items():
        if value is None:
            continue
        payload[key] = value

    return payload
