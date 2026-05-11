"""Factory utilities for validated LLM adapter construction."""

from __future__ import annotations

import os

from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.infrastructure.base_clients.llm.errors import (
    LlmConfigError,
    LlmConnectionError,
)
from skg_pipeline.infrastructure.base_clients.llm.litellm_adapter import LiteLlmAdapter
from skg_pipeline.infrastructure.base_clients.llm.port import LlmPort
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger

logger = get_logger(__name__)


def create_llm_adapter(
    runtime_config: RuntimeConfig,
    *,
    skip_health_check: bool = False,
) -> LlmPort:
    """Create a validated LLM adapter from runtime configuration."""
    llm_cfg = runtime_config.llm

    if not llm_cfg.enabled:
        raise LlmConfigError(
            "LLM service is disabled. Set llm.enabled=true in runtime config "
            "and configure llm.api_base to the deployed LiteLLM endpoint."
        )

    api_base = llm_cfg.api_base.strip()
    if not api_base or not api_base.startswith(("http://", "https://")):
        raise LlmConfigError(
            f"Invalid llm.api_base: '{llm_cfg.api_base}'. Must be a valid HTTP/HTTPS URL."
        )

    api_key_env = llm_cfg.api_key_env.strip()
    if not api_key_env:
        raise LlmConfigError("Invalid llm.api_key_env: value must be a non-empty string.")

    api_key = os.environ.get(api_key_env, "dummy")
    adapter = LiteLlmAdapter(
        api_base=api_base,
        api_key=api_key,
        timeout_seconds=llm_cfg.timeout_seconds,
        max_retries=llm_cfg.max_retries,
    )

    if not skip_health_check and not adapter.health_check():
        raise LlmConnectionError(
            api_base=api_base,
            message=(
                f"LLM API at {api_base} is not reachable at startup. "
                "Ensure the server is running and verify network/connectivity settings."
            ),
        )

    logger.info(
        "llm_factory_adapter_created",
        extra=build_event_extra(
            event="llm_factory_adapter_created",
            status="completed",
            api_base=api_base,
            api_key_env=api_key_env,
            health_check_skipped=skip_health_check,
        ),
    )
    return adapter
