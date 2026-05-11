"""Structured JSON formatters for SKG runtime logging."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pythonjsonlogger.json import JsonFormatter

from skg_pipeline.infrastructure.logging.context import get_log_context
from skg_pipeline.infrastructure.logging.redaction import (
    normalize_redacted_fields,
    redact_payload,
)


class StructuredJsonFormatter(JsonFormatter):
    """JSON formatter that enriches and redacts runtime events."""

    def __init__(
        self,
        *args: Any,
        redacted_fields: tuple[str, ...] | list[str] | None = None,
        include_traceback: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, json_ensure_ascii=True, **kwargs)
        self._redacted_fields = normalize_redacted_fields(redacted_fields)
        self._include_traceback = bool(include_traceback)

    def add_fields(
        self,
        log_record: dict[str, Any],
        record: Any,
        message_dict: dict[str, Any],
    ) -> None:
        super().add_fields(log_record, record, message_dict)

        log_record.setdefault(
            "timestamp",
            datetime.now(timezone.utc).isoformat(),
        )
        log_record.setdefault("level", record.levelname)
        log_record.setdefault("logger", record.name)
        log_record.setdefault("event", getattr(record, "event", "log"))
        log_record.setdefault("message", record.getMessage())

        for key, value in get_log_context().items():
            log_record.setdefault(key, value)

        if record.exc_info:
            exception = record.exc_info[1]
            if exception is not None:
                log_record.setdefault("error_class", exception.__class__.__name__)
                log_record.setdefault("error_message", str(exception))

            if self._include_traceback:
                log_record.setdefault(
                    "traceback",
                    self.formatException(record.exc_info),
                )
            else:
                log_record.pop("exc_info", None)

        redacted_payload = redact_payload(
            log_record,
            redacted_fields=self._redacted_fields,
        )
        log_record.clear()
        if isinstance(redacted_payload, dict):
            log_record.update(redacted_payload)
            return

        log_record["message"] = str(redacted_payload)
