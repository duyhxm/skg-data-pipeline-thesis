"""Common mode-aware query policy helpers for workflows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode, parse_execution_mode


def resolve_execution_mode(config: Mapping[str, Any] | None) -> ExecutionMode:
    """Resolve execution mode from workflow effective config payload."""
    return parse_execution_mode(config)


def is_reprocess_mode(config: Mapping[str, Any] | None) -> bool:
    """Boolean convenience wrapper for reprocess branches."""
    return resolve_execution_mode(config) == ExecutionMode.REPROCESS
