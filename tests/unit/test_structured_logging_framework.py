from __future__ import annotations

import io
import json
import logging

from skg_pipeline.config.models import RuntimeSettingsConfig
from skg_pipeline.infrastructure.logging import (
    StructuredJsonFormatter,
    clear_log_context,
    configure_structured_logging,
    redact_payload,
    scoped_log_context,
)


def test_redact_payload_masks_nested_sensitive_fields() -> None:
    payload = {
        "password": "secret-value",
        "nested": {
            "token": "abc",
            "safe": "value",
        },
        "list": [{"api_key": "key-001"}],
    }

    redacted = redact_payload(payload)

    assert redacted["password"] == "***REDACTED***"
    assert redacted["nested"]["token"] == "***REDACTED***"
    assert redacted["nested"]["safe"] == "value"
    assert redacted["list"][0]["api_key"] == "***REDACTED***"


def test_structured_json_formatter_enriches_context_and_redacts_fields() -> None:
    logger = logging.getLogger("skg_pipeline.tests.structured_formatter")
    logger.handlers.clear()
    logger.setLevel("INFO")
    logger.propagate = False

    stream = io.StringIO()
    handler = logging.StreamHandler(stream=stream)
    handler.setFormatter(StructuredJsonFormatter())
    logger.addHandler(handler)

    with scoped_log_context(pipeline_run_id="run-001", stage="ingest"):
        logger.info(
            "Structured log event",
            extra={
                "event": "test_event",
                "token": "super-secret-token",
                "records_count": 3,
            },
        )

    clear_log_context()

    payload = json.loads(stream.getvalue())
    assert payload["event"] == "test_event"
    assert payload["pipeline_run_id"] == "run-001"
    assert payload["stage"] == "ingest"
    assert payload["records_count"] == 3
    assert payload["token"] == "***REDACTED***"
    assert payload["message"] == "Structured log event"


def test_configure_structured_logging_is_idempotent_for_same_settings() -> None:
    settings = RuntimeSettingsConfig(
        environment="test",
        timezone="UTC",
        log_level="INFO",
        log_format="json",
        log_destination="stdout",
        log_include_traceback=True,
        log_redacted_fields=["password", "token"],
        pipeline_run_namespace="tests",
    )

    logger = configure_structured_logging(
        settings=settings,
        destination_override="stderr",
        force=True,
    )
    first_count = len(
        [
            handler
            for handler in logger.handlers
            if getattr(handler, "_skg_structured_handler", False)
        ]
    )

    configure_structured_logging(
        settings=settings,
        destination_override="stderr",
    )
    second_count = len(
        [
            handler
            for handler in logger.handlers
            if getattr(handler, "_skg_structured_handler", False)
        ]
    )

    assert first_count == 1
    assert second_count == 1


def test_structured_json_output_never_contains_raw_secret_values() -> None:
    logger = logging.getLogger("skg_pipeline.tests.redaction_safety")
    logger.handlers.clear()
    logger.setLevel("INFO")
    logger.propagate = False

    stream = io.StringIO()
    handler = logging.StreamHandler(stream=stream)
    handler.setFormatter(StructuredJsonFormatter())
    logger.addHandler(handler)

    raw_password = "secret-password-001"
    raw_token = "secret-token-001"
    raw_client_secret = "secret-client-value-001"

    logger.info(
        "Emit secret-bearing payload",
        extra={
            "event": "secret_redaction_safety",
            "password": raw_password,
            "token": raw_token,
            "nested": {"client_secret": raw_client_secret},
        },
    )

    raw_output = stream.getvalue()
    assert raw_password not in raw_output
    assert raw_token not in raw_output
    assert raw_client_secret not in raw_output

    payload = json.loads(raw_output)
    assert payload["password"] == "***REDACTED***"
    assert payload["token"] == "***REDACTED***"
    assert payload["nested"]["client_secret"] == "***REDACTED***"
