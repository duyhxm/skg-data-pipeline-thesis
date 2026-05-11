"""Deterministic runtime secret reference resolution and readiness checks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

from skg_pipeline.config.models import RuntimeConfig, SecretServiceConfig


class MissingRequiredSecretsError(ValueError):
    """Raised when one or more required secret references are unresolved."""


@dataclass(frozen=True)
class SecretCapabilityReadinessResult:
    """Resolved readiness summary for one service capability."""

    service_name: str
    capability_name: str
    resolved_required_refs: tuple[str, ...]
    missing_required_refs: tuple[str, ...]
    resolved_optional_refs: tuple[str, ...]
    missing_optional_refs: tuple[str, ...]


class SecretsResolver:
    """Resolve and validate secret references declared in runtime config."""

    def __init__(
        self,
        *,
        runtime_config: RuntimeConfig,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._runtime_config = runtime_config
        self._env = env or os.environ
        self._treat_empty_as_missing = bool(
            runtime_config.secrets.defaults.treat_empty_as_missing
        )

    def has_reference(self, reference_id: str) -> bool:
        return (
            self._runtime_config.secrets.get_reference_by_id(reference_id) is not None
        )

    def resolve_reference(
        self,
        reference_id: str,
        *,
        required: bool | None = None,
    ) -> str | None:
        service_name, reference_name = self._runtime_config.secrets.parse_reference_id(
            reference_id
        )
        return self.resolve_secret(
            service_name=service_name,
            reference_name=reference_name,
            required=required,
        )

    def resolve_secret(
        self,
        *,
        service_name: str,
        reference_name: str,
        required: bool | None = None,
    ) -> str | None:
        reference_payload = self._runtime_config.secrets.get_reference(
            service_name=service_name,
            reference_name=reference_name,
        )
        if reference_payload is None:
            raise ValueError(
                "Unknown secret reference "
                f"'{service_name}.{reference_name}'. "
                "Declare it in config/runtime/secrets/services/*.yaml"
            )

        is_required = (
            bool(required) if required is not None else bool(reference_payload.required)
        )
        env_value = self._read_env_value(reference_payload.env_key)

        if env_value is None and is_required:
            raise MissingRequiredSecretsError(
                "Missing required secret reference "
                f"'{service_name}.{reference_name}' from env key "
                f"'{reference_payload.env_key}'"
            )

        return env_value

    def resolve_secret_refs(
        self,
        *,
        secret_refs: Mapping[str, str],
        required: bool | None = None,
    ) -> dict[str, str | None]:
        resolved_values: dict[str, str | None] = {}
        for field_name, reference_id in sorted(secret_refs.items()):
            normalized_field_name = str(field_name).strip().lower()
            if not normalized_field_name:
                continue
            resolved_values[normalized_field_name] = self.resolve_reference(
                str(reference_id),
                required=required,
            )
        return resolved_values

    def validate_capability_requirements(
        self,
        *,
        capability_plan: Mapping[str, list[str]],
    ) -> list[SecretCapabilityReadinessResult]:
        readiness_results: list[SecretCapabilityReadinessResult] = []
        missing_required_messages: list[str] = []

        for service_name in sorted(capability_plan):
            service_payload = self._resolve_service(service_name)
            capability_names = sorted(
                {
                    str(capability_name).strip().lower()
                    for capability_name in capability_plan[service_name]
                    if str(capability_name).strip()
                }
            )

            for capability_name in capability_names:
                required_refs, optional_refs = self._resolve_capability_refs(
                    service_name=service_name,
                    service_payload=service_payload,
                    capability_name=capability_name,
                )

                (
                    resolved_required,
                    missing_required,
                ) = self._resolve_reference_names(
                    service_name=service_name,
                    reference_names=required_refs,
                    required=True,
                )
                (
                    resolved_optional,
                    missing_optional,
                ) = self._resolve_reference_names(
                    service_name=service_name,
                    reference_names=optional_refs,
                    required=False,
                )

                if missing_required:
                    missing_required_messages.append(
                        f"{service_name}.{capability_name} -> {', '.join(missing_required)}"
                    )

                readiness_results.append(
                    SecretCapabilityReadinessResult(
                        service_name=service_name,
                        capability_name=capability_name,
                        resolved_required_refs=tuple(resolved_required),
                        missing_required_refs=tuple(missing_required),
                        resolved_optional_refs=tuple(resolved_optional),
                        missing_optional_refs=tuple(missing_optional),
                    )
                )

        if missing_required_messages:
            details = "; ".join(missing_required_messages)
            raise MissingRequiredSecretsError(
                "Missing required secrets for runtime capabilities: " f"{details}"
            )

        return readiness_results

    def _resolve_service(self, service_name: str) -> SecretServiceConfig:
        normalized_service_name = str(service_name).strip().lower()
        service_payload = self._runtime_config.secrets.services.get(
            normalized_service_name
        )
        if service_payload is None:
            raise ValueError(
                f"Unknown secret service '{service_name}'. "
                "Declare it under config/runtime/secrets/services/*.yaml"
            )
        if not service_payload.enabled:
            raise ValueError(
                f"Secret service '{service_name}' is disabled in runtime secrets registry."
            )
        return service_payload

    def _resolve_capability_refs(
        self,
        *,
        service_name: str,
        service_payload: SecretServiceConfig,
        capability_name: str,
    ) -> tuple[list[str], list[str]]:
        capability_payload = service_payload.capabilities.get(capability_name)
        if capability_payload is None:
            raise ValueError(
                f"Unknown secret capability '{service_name}.{capability_name}'. "
                "Declare it in config/runtime/secrets/services/*.yaml"
            )

        return list(capability_payload.required_refs), list(
            capability_payload.optional_refs
        )

    def _resolve_reference_names(
        self,
        *,
        service_name: str,
        reference_names: list[str],
        required: bool,
    ) -> tuple[list[str], list[str]]:
        resolved_refs: list[str] = []
        missing_refs: list[str] = []

        for reference_name in reference_names:
            env_value = self.resolve_secret(
                service_name=service_name,
                reference_name=reference_name,
                required=False,
            )
            qualified_reference_name = f"{service_name}.{reference_name}"
            if env_value is None:
                if required:
                    missing_refs.append(qualified_reference_name)
                else:
                    missing_refs.append(qualified_reference_name)
                continue

            resolved_refs.append(qualified_reference_name)

        return resolved_refs, missing_refs

    def _read_env_value(self, env_key: str) -> str | None:
        raw_value = self._env.get(env_key)
        if raw_value is None:
            return None

        if self._treat_empty_as_missing:
            normalized = raw_value.strip()
            if not normalized:
                return None
            return normalized

        return raw_value


def build_secrets_resolver(
    *,
    runtime_config: object,
    env: Mapping[str, str] | None = None,
) -> SecretsResolver | None:
    """Create a resolver for a typed runtime config; return None for non-runtime mocks."""

    if not isinstance(runtime_config, RuntimeConfig):
        return None

    if not runtime_config.secrets.defaults.enabled:
        return None

    return SecretsResolver(runtime_config=runtime_config, env=env)
