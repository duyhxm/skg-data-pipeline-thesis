"""Structured runtime logging utilities for SKG pipeline."""

from skg_pipeline.infrastructure.logging.bootstrap import (
    LoggingRuntimeConfig,
    configure_structured_logging,
    get_logger,
)
from skg_pipeline.infrastructure.logging.context import (
    bind_log_context,
    clear_log_context,
    get_log_context,
    scoped_log_context,
)
from skg_pipeline.infrastructure.logging.events import build_event_extra
from skg_pipeline.infrastructure.logging.formatters import StructuredJsonFormatter
from skg_pipeline.infrastructure.logging.redaction import (
    DEFAULT_REDACTED_FIELDS,
    REDACTED_VALUE,
    redact_payload,
)

__all__ = [
    "DEFAULT_REDACTED_FIELDS",
    "LoggingRuntimeConfig",
    "REDACTED_VALUE",
    "StructuredJsonFormatter",
    "bind_log_context",
    "build_event_extra",
    "clear_log_context",
    "configure_structured_logging",
    "get_log_context",
    "get_logger",
    "redact_payload",
    "scoped_log_context",
]
