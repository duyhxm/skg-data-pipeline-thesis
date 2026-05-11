"""Environment override helpers for runtime configuration payloads."""

from __future__ import annotations

import copy
import json
from typing import Any, Mapping

_BOOLEAN_TRUE_VALUES = {"1", "true", "yes", "on"}
_BOOLEAN_FALSE_VALUES = {"0", "false", "no", "off"}


def _read_env_value(
    env: Mapping[str, str],
    key: str,
) -> str | None:
    raw_value = env.get(key)
    if raw_value is None:
        return None

    normalized = raw_value.strip()
    if not normalized:
        return None
    return normalized


def _parse_boolean_env_value(raw_value: str, *, key: str) -> bool:
    normalized = raw_value.strip().lower()
    if normalized in _BOOLEAN_TRUE_VALUES:
        return True
    if normalized in _BOOLEAN_FALSE_VALUES:
        return False
    raise ValueError(
        f"{key} must be a boolean value: true/false, yes/no, on/off, or 1/0."
    )


def _parse_integer_env_value(raw_value: str, *, key: str) -> int:
    try:
        return int(raw_value.strip())
    except ValueError as error:
        raise ValueError(f"{key} must be an integer value.") from error


def _parse_float_env_value(raw_value: str, *, key: str) -> float:
    try:
        return float(raw_value.strip())
    except ValueError as error:
        raise ValueError(f"{key} must be a numeric value.") from error


def _to_api_service_env_token(service_name: str) -> str:
    token = "".join(
        character if character.isalnum() else "_"
        for character in service_name.strip().upper()
    )
    return "_".join(part for part in token.split("_") if part)


def _apply_api_service_env_overrides(
    *,
    service_name: str,
    service_payload: dict[str, Any],
    env: Mapping[str, str],
) -> None:
    service_token = _to_api_service_env_token(service_name)
    if not service_token:
        return

    env_prefix = f"SKG_API_{service_token}"

    enabled = _read_env_value(env, f"{env_prefix}_ENABLED")
    if enabled is not None:
        service_payload["enabled"] = _parse_boolean_env_value(
            enabled,
            key=f"{env_prefix}_ENABLED",
        )

    max_retries = _read_env_value(env, f"{env_prefix}_MAX_RETRIES")
    if max_retries is not None:
        service_payload.setdefault("retry", {})["max_retries"] = (
            _parse_integer_env_value(
                max_retries,
                key=f"{env_prefix}_MAX_RETRIES",
            )
        )

    initial_delay_seconds = _read_env_value(
        env,
        f"{env_prefix}_INITIAL_DELAY_SECONDS",
    )
    if initial_delay_seconds is not None:
        service_payload.setdefault("retry", {})["initial_delay_seconds"] = (
            _parse_float_env_value(
                initial_delay_seconds,
                key=f"{env_prefix}_INITIAL_DELAY_SECONDS",
            )
        )

    backoff_factor = _read_env_value(env, f"{env_prefix}_BACKOFF_FACTOR")
    if backoff_factor is not None:
        service_payload.setdefault("retry", {})["backoff_factor"] = (
            _parse_float_env_value(
                backoff_factor,
                key=f"{env_prefix}_BACKOFF_FACTOR",
            )
        )

    max_delay_seconds = _read_env_value(env, f"{env_prefix}_MAX_DELAY_SECONDS")
    if max_delay_seconds is not None:
        service_payload.setdefault("retry", {})["max_delay_seconds"] = (
            _parse_float_env_value(
                max_delay_seconds,
                key=f"{env_prefix}_MAX_DELAY_SECONDS",
            )
        )

    retry_status_codes = _read_env_value(env, f"{env_prefix}_RETRY_STATUS_CODES")
    if retry_status_codes is not None:
        service_payload.setdefault("retry", {})["retry_on_status_codes"] = (
            _parse_integer_csv_env_value(
                retry_status_codes,
                key=f"{env_prefix}_RETRY_STATUS_CODES",
            )
        )

    delay_seconds = _read_env_value(env, f"{env_prefix}_DELAY_SECONDS")
    if delay_seconds is not None:
        service_payload.setdefault("rate_limit", {})["delay_seconds"] = (
            _parse_float_env_value(
                delay_seconds,
                key=f"{env_prefix}_DELAY_SECONDS",
            )
        )

    requests_per_minute = _read_env_value(env, f"{env_prefix}_REQUESTS_PER_MINUTE")
    if requests_per_minute is not None:
        service_payload.setdefault("rate_limit", {})["requests_per_minute"] = (
            _parse_integer_env_value(
                requests_per_minute,
                key=f"{env_prefix}_REQUESTS_PER_MINUTE",
            )
        )

    rate_limit_mode = _read_env_value(env, f"{env_prefix}_RATE_LIMIT_MODE")
    if rate_limit_mode is not None:
        service_payload.setdefault("rate_limit", {})["mode"] = rate_limit_mode.lower()

    burst = _read_env_value(env, f"{env_prefix}_BURST")
    if burst is not None:
        service_payload.setdefault("rate_limit", {})["burst"] = (
            _parse_integer_env_value(
                burst,
                key=f"{env_prefix}_BURST",
            )
        )

    connect_timeout = _read_env_value(env, f"{env_prefix}_CONNECT_TIMEOUT_SECONDS")
    if connect_timeout is not None:
        service_payload.setdefault("timeouts", {})["connect_seconds"] = (
            _parse_float_env_value(
                connect_timeout,
                key=f"{env_prefix}_CONNECT_TIMEOUT_SECONDS",
            )
        )

    read_timeout = _read_env_value(env, f"{env_prefix}_READ_TIMEOUT_SECONDS")
    if read_timeout is not None:
        service_payload.setdefault("timeouts", {})["read_seconds"] = (
            _parse_float_env_value(
                read_timeout,
                key=f"{env_prefix}_READ_TIMEOUT_SECONDS",
            )
        )

    total_timeout = _read_env_value(env, f"{env_prefix}_TOTAL_TIMEOUT_SECONDS")
    if total_timeout is not None:
        service_payload.setdefault("timeouts", {})["total_seconds"] = (
            _parse_float_env_value(
                total_timeout,
                key=f"{env_prefix}_TOTAL_TIMEOUT_SECONDS",
            )
        )

    max_inflight = _read_env_value(env, f"{env_prefix}_MAX_INFLIGHT")
    if max_inflight is not None:
        service_payload.setdefault("concurrency", {})["max_inflight"] = (
            _parse_integer_env_value(
                max_inflight,
                key=f"{env_prefix}_MAX_INFLIGHT",
            )
        )

    transport = _read_env_value(env, f"{env_prefix}_TRANSPORT")
    if transport is not None:
        service_payload["transport"] = transport.lower()


def _parse_csv_env_value(raw_value: str) -> list[str]:
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def _parse_integer_csv_env_value(raw_value: str, *, key: str) -> list[int]:
    return [
        _parse_integer_env_value(item, key=key)
        for item in _parse_csv_env_value(raw_value)
    ]


def _parse_openreview_accounts_env_value(
    raw_value: str,
    *,
    key: str,
) -> list[dict[str, str]]:
    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError as error:
        raise ValueError(f"{key} must be a valid JSON array.") from error

    if not isinstance(parsed, list):
        raise ValueError(f"{key} must be a JSON array of account objects.")

    normalized_accounts: list[dict[str, str]] = []
    seen_aliases: set[str] = set()
    for index, entry in enumerate(parsed):
        if not isinstance(entry, dict):
            raise ValueError(f"{key}[{index}] must be an object.")

        username = str(entry.get("username", "")).strip()
        password = str(entry.get("password", "")).strip()
        alias = str(entry.get("alias", "")).strip()

        if not username:
            raise ValueError(f"{key}[{index}].username must be non-empty.")
        if not password:
            raise ValueError(f"{key}[{index}].password must be non-empty.")

        normalized: dict[str, str] = {"username": username, "password": password}
        if alias:
            normalized_alias = alias.lower()
            if normalized_alias in seen_aliases:
                raise ValueError(f"{key} contains duplicated alias '{alias}'.")
            seen_aliases.add(normalized_alias)
            normalized["alias"] = alias
        normalized_accounts.append(normalized)

    if not normalized_accounts:
        raise ValueError(f"{key} must include at least one account object.")
    return normalized_accounts


def apply_env_overrides(
    payload: dict[str, Any],
    *,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Apply supported SKG_ env overrides after YAML load and before validation.

    Deterministic precedence in runtime config code paths is:
    runtime YAML -> env overrides -> typed model validation -> runtime resolvers.
    """

    overridden = copy.deepcopy(payload)

    mongodb_payload = overridden.setdefault("mongodb", {})
    settings_payload = overridden.setdefault("settings", {})
    llm_payload = overridden.setdefault("llm", {})

    log_level = _read_env_value(env, "SKG_LOG_LEVEL")
    if log_level is not None:
        settings_payload["log_level"] = log_level.upper()

    log_format = _read_env_value(env, "SKG_LOG_FORMAT")
    if log_format is not None:
        settings_payload["log_format"] = log_format.lower()

    log_destination = _read_env_value(env, "SKG_LOG_DESTINATION")
    if log_destination is not None:
        settings_payload["log_destination"] = log_destination.lower()

    log_include_traceback = _read_env_value(env, "SKG_LOG_INCLUDE_TRACEBACK")
    if log_include_traceback is not None:
        settings_payload["log_include_traceback"] = _parse_boolean_env_value(
            log_include_traceback,
            key="SKG_LOG_INCLUDE_TRACEBACK",
        )

    log_redacted_fields = _read_env_value(env, "SKG_LOG_REDACTED_FIELDS")
    if log_redacted_fields is not None:
        settings_payload["log_redacted_fields"] = _parse_csv_env_value(
            log_redacted_fields
        )

    mongodb_enabled = _read_env_value(env, "SKG_MONGODB_ENABLED")
    if mongodb_enabled is not None:
        mongodb_payload["enabled"] = _parse_boolean_env_value(
            mongodb_enabled,
            key="SKG_MONGODB_ENABLED",
        )

    mongodb_database = _read_env_value(env, "SKG_MONGO_DATABASE")
    if mongodb_database is not None:
        mongodb_payload["database"] = mongodb_database

    mongodb_uri_env = _read_env_value(env, "SKG_MONGODB_URI_ENV")
    if mongodb_uri_env is not None:
        mongodb_payload["uri_env"] = mongodb_uri_env

    records_collection = _read_env_value(env, "SKG_MONGO_RECORDS_COLLECTION")
    if records_collection is not None:
        mongodb_payload["records_collection"] = records_collection

    raw_responses_collection = _read_env_value(
        env,
        "SKG_MONGO_RAW_RESPONSES_COLLECTION",
    )
    if raw_responses_collection is not None:
        mongodb_payload["raw_responses_collection"] = raw_responses_collection

    pipeline_jobs_collection = _read_env_value(
        env, "SKG_MONGO_PIPELINE_JOBS_COLLECTION"
    )
    if pipeline_jobs_collection is not None:
        mongodb_payload["pipeline_jobs_collection"] = pipeline_jobs_collection

    server_selection_timeout = _read_env_value(
        env,
        "SKG_MONGO_SERVER_SELECTION_TIMEOUT_MS",
    )
    if server_selection_timeout is not None:
        mongodb_payload["server_selection_timeout_ms"] = _parse_integer_env_value(
            server_selection_timeout,
            key="SKG_MONGO_SERVER_SELECTION_TIMEOUT_MS",
        )

    connect_timeout = _read_env_value(env, "SKG_MONGO_CONNECT_TIMEOUT_MS")
    if connect_timeout is not None:
        mongodb_payload["connect_timeout_ms"] = _parse_integer_env_value(
            connect_timeout,
            key="SKG_MONGO_CONNECT_TIMEOUT_MS",
        )

    llm_enabled = _read_env_value(env, "SKG_LLM_ENABLED")
    if llm_enabled is not None:
        llm_payload["enabled"] = _parse_boolean_env_value(
            llm_enabled,
            key="SKG_LLM_ENABLED",
        )

    llm_api_base = _read_env_value(env, "SKG_LLM_API_BASE")
    if llm_api_base is not None:
        llm_payload["api_base"] = llm_api_base

    llm_api_key_env = _read_env_value(env, "SKG_LLM_API_KEY_ENV")
    if llm_api_key_env is not None:
        llm_payload["api_key_env"] = llm_api_key_env

    llm_timeout_seconds = _read_env_value(env, "SKG_LLM_TIMEOUT_SECONDS")
    if llm_timeout_seconds is not None:
        llm_payload["timeout_seconds"] = _parse_float_env_value(
            llm_timeout_seconds,
            key="SKG_LLM_TIMEOUT_SECONDS",
        )

    llm_max_retries = _read_env_value(env, "SKG_LLM_MAX_RETRIES")
    if llm_max_retries is not None:
        llm_payload["max_retries"] = _parse_integer_env_value(
            llm_max_retries,
            key="SKG_LLM_MAX_RETRIES",
        )

    llm_default_temperature = _read_env_value(env, "SKG_LLM_DEFAULT_TEMPERATURE")
    if llm_default_temperature is not None:
        llm_payload["default_temperature"] = _parse_float_env_value(
            llm_default_temperature,
            key="SKG_LLM_DEFAULT_TEMPERATURE",
        )

    llm_default_max_tokens = _read_env_value(env, "SKG_LLM_DEFAULT_MAX_TOKENS")
    if llm_default_max_tokens is not None:
        llm_payload["default_max_tokens"] = _parse_integer_env_value(
            llm_default_max_tokens,
            key="SKG_LLM_DEFAULT_MAX_TOKENS",
        )

    storage_payload = overridden.setdefault("storage", {})
    gdrive_payload = storage_payload.setdefault("gdrive", {})

    backend = _read_env_value(env, "SKG_OBJECT_STORAGE_BACKEND")
    if backend is not None:
        storage_payload["backend"] = backend.lower()

    oauth_client_secret_path = _read_env_value(
        env,
        "SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH",
    )
    if oauth_client_secret_path is not None:
        gdrive_payload["oauth_client_secret_path"] = oauth_client_secret_path

    folder_id = _read_env_value(env, "SKG_GDRIVE_FOLDER_ID")
    if folder_id is not None:
        gdrive_payload["folder_id"] = folder_id

    token_path = _read_env_value(env, "SKG_GDRIVE_TOKEN_PATH")
    if token_path is not None:
        gdrive_payload["token_path"] = token_path

    allow_interactive_auth = _read_env_value(
        env,
        "SKG_GDRIVE_ALLOW_INTERACTIVE_AUTH",
    )
    if allow_interactive_auth is not None:
        gdrive_payload["allow_interactive_auth"] = _parse_boolean_env_value(
            allow_interactive_auth,
            key="SKG_GDRIVE_ALLOW_INTERACTIVE_AUTH",
        )

    openreview_accounts_json = _read_env_value(env, "OPENREVIEW_ACCOUNTS_JSON")
    if openreview_accounts_json is not None:
        stages_payload = overridden.setdefault("stages", {})
        artifact_payload = stages_payload.setdefault("artifact", {})
        pdf_download_payload = artifact_payload.setdefault("pdf_download", {})
        pdf_download_payload["openreview_accounts"] = _parse_openreview_accounts_env_value(
            openreview_accounts_json,
            key="OPENREVIEW_ACCOUNTS_JSON",
        )

    apis_payload = overridden.get("apis")
    if isinstance(apis_payload, dict):
        services_payload = apis_payload.get("services")
        if isinstance(services_payload, dict):
            for service_name, service_payload in services_payload.items():
                if not isinstance(service_payload, dict):
                    continue
                _apply_api_service_env_overrides(
                    service_name=str(service_name),
                    service_payload=service_payload,
                    env=env,
                )

    return overridden


def resolve_required_env(
    *,
    env: Mapping[str, str],
    key: str,
) -> str:
    """Resolve a non-empty environment variable value or raise."""

    value = _read_env_value(env, key)
    if value is None:
        raise ValueError(f"Missing required environment variable: {key}")
    return value


def resolve_env_with_fallback(
    *,
    env: Mapping[str, str],
    key: str,
    fallback: str | None,
) -> str:
    """Resolve env var value, falling back to non-empty fallback value."""

    value = _read_env_value(env, key)
    if value is not None:
        return value

    normalized_fallback = (fallback or "").strip()
    if not normalized_fallback:
        raise ValueError(f"Expected non-empty value from env key {key} or fallback")
    return normalized_fallback
