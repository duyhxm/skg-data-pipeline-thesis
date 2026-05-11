"""Execution mode context utilities for orchestrator and workflows."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any


class ExecutionMode(str, Enum):
    RUN = "run"
    CONTINUE = "continue"
    REPROCESS = "reprocess"


def parse_execution_mode(config: Mapping[str, Any] | None) -> ExecutionMode:
    """Resolve execution mode from explicit mode context.

    Priority:
    1. config["execution_mode"] if valid
    2. config["execution_context"]["execution_mode"] if valid
    3. default -> RUN
    """
    if not config:
        return ExecutionMode.RUN

    direct_value = config.get("execution_mode")
    if direct_value is not None:
        try:
            return ExecutionMode(str(direct_value).strip().lower())
        except ValueError:
            pass

    nested_context = config.get("execution_context")
    if isinstance(nested_context, Mapping):
        nested_value = nested_context.get("execution_mode")
        if nested_value is not None:
            try:
                return ExecutionMode(str(nested_value).strip().lower())
            except ValueError:
                pass

    return ExecutionMode.RUN


def inject_execution_mode_context(
    module_config: dict[str, Any],
    *,
    execution_mode: ExecutionMode,
    reprocess_from_module: str | None = None,
) -> None:
    """Inject normalized mode context onto mutable module config payload."""
    module_config["execution_mode"] = execution_mode.value
    execution_context = module_config.setdefault("execution_context", {})
    if isinstance(execution_context, dict):
        execution_context["execution_mode"] = execution_mode.value
        if reprocess_from_module:
            execution_context["reprocess_from_module"] = reprocess_from_module
