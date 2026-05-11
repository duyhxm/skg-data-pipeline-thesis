"""Logging bootstrap for structured JSON runtime events."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, replace
from typing import Literal

from skg_pipeline.config.loader import load_runtime_config
from skg_pipeline.config.models import RuntimeConfig, RuntimeSettingsConfig
from skg_pipeline.infrastructure.logging.formatters import StructuredJsonFormatter
from skg_pipeline.infrastructure.logging.redaction import DEFAULT_REDACTED_FIELDS

_LOGGER_NAMESPACE = "skg_pipeline"
_HANDLER_MARKER = "_skg_structured_handler"
_SIGNATURE_ATTR = "_skg_logging_signature"
_ALLOWED_LEVELS = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}


@dataclass(frozen=True)
class LoggingRuntimeConfig:
    """Resolved logging settings used by bootstrap."""

    level: str = "INFO"
    format: Literal["json", "plain"] = "json"
    destination: Literal["stdout", "stderr"] = "stdout"
    include_traceback: bool = True
    redacted_fields: tuple[str, ...] = DEFAULT_REDACTED_FIELDS


def _normalize_log_level(log_level: str) -> str:
    normalized = str(log_level).strip().upper() or "INFO"
    if normalized in _ALLOWED_LEVELS:
        return normalized
    return "INFO"


def _resolve_logging_runtime_config(
    settings: RuntimeSettingsConfig | None,
) -> LoggingRuntimeConfig:
    if settings is None:
        return LoggingRuntimeConfig()

    return LoggingRuntimeConfig(
        level=_normalize_log_level(settings.log_level),
        format=settings.log_format,
        destination=settings.log_destination,
        include_traceback=settings.log_include_traceback,
        redacted_fields=tuple(settings.log_redacted_fields),
    )


def _build_signature(config: LoggingRuntimeConfig) -> tuple[object, ...]:
    return (
        config.level,
        config.format,
        config.destination,
        config.include_traceback,
        config.redacted_fields,
    )


def _build_handler(config: LoggingRuntimeConfig) -> logging.Handler:
    stream = sys.stdout if config.destination == "stdout" else sys.stderr
    handler = logging.StreamHandler(stream=stream)

    if config.format == "json":
        handler.setFormatter(
            StructuredJsonFormatter(
                redacted_fields=config.redacted_fields,
                include_traceback=config.include_traceback,
            )
        )
    else:
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S%z",
            )
        )

    setattr(handler, _HANDLER_MARKER, True)
    return handler


def _remove_managed_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        if not getattr(handler, _HANDLER_MARKER, False):
            continue
        logger.removeHandler(handler)


def configure_structured_logging(
    *,
    runtime_config: RuntimeConfig | None = None,
    settings: RuntimeSettingsConfig | None = None,
    force: bool = False,
    destination_override: Literal["stdout", "stderr"] | None = None,
) -> logging.Logger:
    """Configure namespace logger with structured handler once per settings signature."""

    resolved_settings = settings
    if resolved_settings is None and runtime_config is not None:
        resolved_settings = runtime_config.settings

    if resolved_settings is None:
        resolved_settings = load_runtime_config().settings

    logging_config = _resolve_logging_runtime_config(resolved_settings)
    if destination_override is not None:
        logging_config = replace(logging_config, destination=destination_override)

    logger = logging.getLogger(_LOGGER_NAMESPACE)
    logger.setLevel(logging_config.level)
    logger.propagate = False

    desired_signature = _build_signature(logging_config)
    current_signature = getattr(logger, _SIGNATURE_ATTR, None)

    if force or current_signature != desired_signature:
        _remove_managed_handlers(logger)
        logger.addHandler(_build_handler(logging_config))
        setattr(logger, _SIGNATURE_ATTR, desired_signature)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return namespaced logger instance for pipeline runtime components."""

    if not name:
        return logging.getLogger(_LOGGER_NAMESPACE)

    normalized_name = str(name).strip()
    if not normalized_name:
        return logging.getLogger(_LOGGER_NAMESPACE)
    if normalized_name.startswith(_LOGGER_NAMESPACE):
        return logging.getLogger(normalized_name)

    return logging.getLogger(f"{_LOGGER_NAMESPACE}.{normalized_name}")
