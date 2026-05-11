"""Redaction helpers for structured logging payloads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_REDACTED_FIELDS: tuple[str, ...] = (
    "password",
    "secret",
    "token",
    "api_key",
    "access_token",
    "refresh_token",
    "authorization",
    "client_secret",
)
REDACTED_VALUE = "***REDACTED***"


def normalize_redacted_fields(fields: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize redacted field names as deduplicated lowercase values."""

    if fields is None:
        return DEFAULT_REDACTED_FIELDS

    normalized_fields: list[str] = []
    seen: set[str] = set()
    for field in fields:
        normalized = str(field).strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        normalized_fields.append(normalized)

    if not normalized_fields:
        return DEFAULT_REDACTED_FIELDS

    return tuple(normalized_fields)


def redact_payload(
    payload: Any,
    *,
    redacted_fields: Sequence[str] | None = None,
) -> Any:
    """Recursively redact known sensitive keys from payload structures."""

    field_set = set(normalize_redacted_fields(redacted_fields))
    return _redact_payload(payload=payload, redacted_fields=field_set)


def _redact_payload(*, payload: Any, redacted_fields: set[str]) -> Any:
    if isinstance(payload, Mapping):
        redacted_mapping: dict[str, Any] = {}
        for key, value in payload.items():
            normalized_key = str(key).strip().lower()
            if normalized_key in redacted_fields:
                redacted_mapping[str(key)] = REDACTED_VALUE
                continue

            redacted_mapping[str(key)] = _redact_payload(
                payload=value,
                redacted_fields=redacted_fields,
            )

        return redacted_mapping

    if isinstance(payload, list):
        return [
            _redact_payload(payload=item, redacted_fields=redacted_fields)
            for item in payload
        ]

    if isinstance(payload, tuple):
        return tuple(
            _redact_payload(payload=item, redacted_fields=redacted_fields)
            for item in payload
        )

    if isinstance(payload, set):
        return {
            _redact_payload(payload=item, redacted_fields=redacted_fields)
            for item in payload
        }

    return payload
