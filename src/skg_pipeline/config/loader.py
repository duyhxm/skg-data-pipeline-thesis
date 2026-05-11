"""Runtime configuration loading and validation entrypoint."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import yaml
from dotenv import load_dotenv
from jsonschema import Draft202012Validator

from skg_pipeline.config.env_overrides import (
    apply_env_overrides,
    resolve_env_with_fallback,
    resolve_required_env,
)
from skg_pipeline.config.models import (
    FieldMappingConfig,
    IngestTrialProfileConfig,
    ResolvedGDriveStorageConfig,
    RuntimeConfig,
    StorageConfig,
    VenueProfileConfig,
)
from skg_pipeline.config.secrets_resolver import build_secrets_resolver


class ConfigFileNotFoundError(FileNotFoundError):
    """Raised when a required runtime configuration file is missing."""


class SecretNotFoundError(ValueError):
    """Raised when a required secret environment variable cannot be resolved."""


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_config_root(config_root: str | Path | None) -> Path:
    if config_root is not None:
        return Path(config_root).resolve()
    return (_project_root() / "config").resolve()


def _read_yaml_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigFileNotFoundError(f"Missing required config file: {path}")

    raw_payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw_payload is None:
        return {}
    if not isinstance(raw_payload, dict):
        raise ValueError(f"Configuration file must contain a YAML object: {path}")
    return dict(raw_payload)


def _validate_schema_if_exists(
    *,
    payload: dict[str, Any],
    schema_path: Path,
    source_path: Path,
) -> None:
    if not schema_path.exists():
        return

    schema_payload = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    if not isinstance(schema_payload, dict):
        raise ValueError(f"Schema file must contain an object: {schema_path}")

    validator = Draft202012Validator(schema_payload)
    errors = sorted(validator.iter_errors(payload), key=lambda item: item.path)
    if not errors:
        return

    first_error = errors[0]
    error_path = ".".join(str(part) for part in first_error.path)
    if error_path:
        raise ValueError(
            f"Config validation failed for {source_path} at '{error_path}': "
            f"{first_error.message}"
        )

    raise ValueError(
        f"Config validation failed for {source_path}: {first_error.message}"
    )


def _load_stage_payloads(runtime_dir: Path) -> dict[str, dict[str, Any]]:
    stages_dir = runtime_dir / "stages"
    if not stages_dir.exists():
        return {}

    stages: dict[str, dict[str, Any]] = {}
    for stage_file in sorted(stages_dir.glob("*.yaml")):
        stages[stage_file.stem] = _read_yaml_file(stage_file)
    return stages


def _load_api_policy_payloads(
    *,
    runtime_dir: Path,
    schema_dir: Path,
) -> dict[str, Any]:
    apis_dir = runtime_dir / "apis"
    if not apis_dir.exists():
        return {}

    defaults_path = apis_dir / "defaults.yaml"
    defaults_payload = _read_yaml_file(defaults_path)
    _validate_schema_if_exists(
        payload=defaults_payload,
        schema_path=schema_dir / "apis" / "defaults.schema.json",
        source_path=defaults_path,
    )

    service_schema_path = schema_dir / "apis" / "service.schema.json"
    services_payload: dict[str, dict[str, Any]] = {}

    for service_path in sorted(apis_dir.glob("*.yaml")):
        if service_path.name == "defaults.yaml":
            continue

        service_payload = _read_yaml_file(service_path)
        _validate_schema_if_exists(
            payload=service_payload,
            schema_path=service_schema_path,
            source_path=service_path,
        )
        services_payload[service_path.stem] = service_payload

    return {
        "defaults": defaults_payload,
        "services": services_payload,
    }


def _load_secret_registry_payloads(
    *,
    runtime_dir: Path,
    schema_dir: Path,
) -> dict[str, Any]:
    secrets_dir = runtime_dir / "secrets"
    if not secrets_dir.exists():
        return {}

    defaults_path = secrets_dir / "defaults.yaml"
    defaults_payload = _read_yaml_file(defaults_path)
    _validate_schema_if_exists(
        payload=defaults_payload,
        schema_path=schema_dir / "secrets" / "defaults.schema.json",
        source_path=defaults_path,
    )

    service_schema_path = schema_dir / "secrets" / "service.schema.json"
    services_payload: dict[str, dict[str, Any]] = {}
    services_dir = secrets_dir / "services"

    if services_dir.exists():
        for service_path in sorted(services_dir.glob("*.yaml")):
            service_payload = _read_yaml_file(service_path)
            _validate_schema_if_exists(
                payload=service_payload,
                schema_path=service_schema_path,
                source_path=service_path,
            )
            services_payload[service_path.stem] = service_payload

    return {
        "defaults": defaults_payload,
        "services": services_payload,
    }


def _load_task_model_payloads(
    *,
    runtime_dir: Path,
    schema_dir: Path,
) -> dict[str, dict[str, Any]]:
    task_models: dict[str, dict[str, Any]] = {}

    task_models_dir = runtime_dir / "models" / "tasks"
    if not task_models_dir.exists():
        return task_models

    for task_file in sorted(task_models_dir.glob("*.yaml")):
        payload = _read_yaml_file(task_file)
        payload.setdefault("task", task_file.stem)
        task_models[task_file.stem] = payload

    return task_models


def _load_ingest_trial_profile_models(
    *,
    runtime_dir: Path,
    schema_dir: Path,
) -> dict[str, IngestTrialProfileConfig]:
    trial_profiles_dir = runtime_dir / "trials" / "ingest"
    if not trial_profiles_dir.exists():
        return {}

    trial_schema_path = schema_dir / "trials" / "ingest_trial_profile.schema.json"
    profiles: dict[str, IngestTrialProfileConfig] = {}
    profile_sources: dict[str, Path] = {}

    for profile_path in sorted(trial_profiles_dir.glob("*.yaml")):
        profile_payload = _read_yaml_file(profile_path)
        _validate_schema_if_exists(
            payload=profile_payload,
            schema_path=trial_schema_path,
            source_path=profile_path,
        )
        profile = IngestTrialProfileConfig.model_validate(profile_payload)

        duplicate_source = profile_sources.get(profile.profile_id)
        if duplicate_source is not None:
            raise ValueError(
                "Duplicate ingest trial profile_id "
                f"'{profile.profile_id}' found in "
                f"'{duplicate_source}' and '{profile_path}'."
            )

        filename_profile_id = profile_path.stem
        if profile.profile_id != filename_profile_id:
            raise ValueError(
                "Ingest trial profile filename/profile_id mismatch for "
                f"{profile_path}: filename '{filename_profile_id}' does not match "
                f"payload profile_id '{profile.profile_id}'."
            )

        profile_sources[profile.profile_id] = profile_path
        profiles[profile.profile_id] = profile

    return profiles


def _validate_ingest_trial_profile_payloads(
    *,
    runtime_dir: Path,
    schema_dir: Path,
) -> None:
    _load_ingest_trial_profile_models(runtime_dir=runtime_dir, schema_dir=schema_dir)


def _validate_runtime_references(runtime_config: RuntimeConfig) -> None:
    if runtime_config.storage.backend == "gdrive":
        resolve_gdrive_storage_config(
            runtime_config.storage,
            runtime_config=runtime_config,
        )

    _validate_api_secret_reference_alignment(runtime_config)

    model_ids = {profile.id for profile in runtime_config.model_catalog.models}

    for task_name, task_profile in runtime_config.task_models.items():
        task_model_ids = {
            task_profile.default_model_id,
            *task_profile.candidate_model_ids,
        }
        missing_model_ids = sorted(task_model_ids - model_ids)
        if missing_model_ids:
            missing = ", ".join(missing_model_ids)
            raise ValueError(
                f"Task model profile '{task_name}' references unknown model ids: "
                f"{missing}"
            )


def _load_venue_profiles(config_root: Path) -> dict[str, VenueProfileConfig]:
    """Load venue profiles from config/venues/{venue}/venue_profile.yaml."""
    venues_root = config_root / "venues"
    if not venues_root.exists():
        return {}

    venue_profiles: dict[str, VenueProfileConfig] = {}

    for venue_dir in sorted(venues_root.iterdir()):
        if not venue_dir.is_dir():
            continue

        venue_profile_path = venue_dir / "venue_profile.yaml"
        if not venue_profile_path.exists():
            continue

        payload = _read_yaml_file(venue_profile_path)
        venue_key = payload.get("venue", "").lower()

        if not venue_key:
            raise ValueError(
                f"Venue profile missing required 'venue' field: {venue_profile_path}"
            )

        venue_profile = VenueProfileConfig.model_validate(payload)
        venue_profiles[venue_key] = venue_profile

    return venue_profiles


def _load_field_mappings(config_root: Path) -> dict[str, FieldMappingConfig]:
    """Load field mapping rules from config/field_mappings/*.yaml."""
    field_mappings_dir = config_root / "field_mappings"
    if not field_mappings_dir.exists():
        return {}

    field_mappings: dict[str, FieldMappingConfig] = {}

    for mapping_file in sorted(field_mappings_dir.glob("*.yaml")):
        profile_id = mapping_file.stem

        payload = _read_yaml_file(mapping_file)
        field_mapping = FieldMappingConfig.model_validate(payload)
        field_mappings[profile_id] = field_mapping

    return field_mappings


def _build_runtime_config_payload(config_root: Path) -> dict[str, Any]:
    runtime_dir = config_root / "runtime"
    schema_dir = config_root / "schemas" / "runtime"

    settings_payload = _read_yaml_file(runtime_dir / "settings.yaml")
    mongodb_payload = _read_yaml_file(runtime_dir / "mongodb.yaml")
    llm_payload = _read_yaml_file(runtime_dir / "llm.yaml")
    storage_payload = _read_yaml_file(runtime_dir / "storage.yaml")
    model_catalog_payload = _read_yaml_file(runtime_dir / "models" / "catalog.yaml")
    hitl_path = runtime_dir / "hitl.yaml"
    hitl_payload = _read_yaml_file(hitl_path) if hitl_path.exists() else {}

    _validate_schema_if_exists(
        payload=settings_payload,
        schema_path=schema_dir / "settings.schema.json",
        source_path=runtime_dir / "settings.yaml",
    )
    _validate_schema_if_exists(
        payload=mongodb_payload,
        schema_path=schema_dir / "mongodb.schema.json",
        source_path=runtime_dir / "mongodb.yaml",
    )
    _validate_schema_if_exists(
        payload=llm_payload,
        schema_path=schema_dir / "llm.schema.json",
        source_path=runtime_dir / "llm.yaml",
    )
    _validate_schema_if_exists(
        payload=storage_payload,
        schema_path=schema_dir / "storage.schema.json",
        source_path=runtime_dir / "storage.yaml",
    )
    _validate_schema_if_exists(
        payload=model_catalog_payload,
        schema_path=schema_dir / "model_catalog.schema.json",
        source_path=runtime_dir / "models" / "catalog.yaml",
    )
    _validate_ingest_trial_profile_payloads(
        runtime_dir=runtime_dir,
        schema_dir=schema_dir,
    )

    api_payload = _load_api_policy_payloads(
        runtime_dir=runtime_dir,
        schema_dir=schema_dir,
    )
    secrets_payload = _load_secret_registry_payloads(
        runtime_dir=runtime_dir,
        schema_dir=schema_dir,
    )

    stage_payloads = _load_stage_payloads(runtime_dir)

    runtime_payload = {
        "settings": settings_payload,
        "mongodb": mongodb_payload,
        "llm": llm_payload,
        "storage": storage_payload,
        "stages": stage_payloads,
        "model_catalog": model_catalog_payload,
        "task_models": _load_task_model_payloads(
            runtime_dir=runtime_dir,
            schema_dir=schema_dir,
        ),
        "hitl": hitl_payload,
    }

    if api_payload:
        runtime_payload["apis"] = api_payload

    if secrets_payload:
        runtime_payload["secrets"] = secrets_payload

    # Load venue profiles and field mappings (optional, with defaults)
    venue_profiles = _load_venue_profiles(config_root)
    if venue_profiles:
        runtime_payload["venues"] = venue_profiles

    field_mappings = _load_field_mappings(config_root)
    if field_mappings:
        runtime_payload["field_mappings"] = field_mappings

    return runtime_payload


def _validate_api_secret_reference_alignment(runtime_config: RuntimeConfig) -> None:
    for service_name in sorted(runtime_config.apis.services):
        service_policy = runtime_config.apis.services[service_name]
        auth_policy = service_policy.auth
        if auth_policy is None:
            continue

        for auth_field, reference_id in sorted(auth_policy.secret_refs.items()):
            try:
                reference_payload = runtime_config.secrets.get_reference_by_id(
                    reference_id
                )
            except ValueError as error:
                raise ValueError(
                    "API policy auth reference has invalid format for service "
                    f"'{service_name}' field '{auth_field}': {reference_id}"
                ) from error

            if reference_payload is None:
                raise ValueError(
                    "API policy auth reference points to undeclared secret: "
                    f"service='{service_name}', field='{auth_field}', "
                    f"reference='{reference_id}'"
                )


@lru_cache(maxsize=4)
def _load_runtime_config_cached(config_root_key: str) -> RuntimeConfig:
    config_root = Path(config_root_key)
    load_dotenv(dotenv_path=config_root.parent / ".env", override=False)

    payload = _build_runtime_config_payload(config_root)
    payload = apply_env_overrides(payload, env=os.environ)
    runtime_config = RuntimeConfig.model_validate(payload)
    _validate_runtime_references(runtime_config)
    return runtime_config


def load_runtime_config(
    config_root: str | Path | None = None,
    *,
    refresh_cache: bool = False,
) -> RuntimeConfig:
    """Load and validate runtime config from config/runtime with env overrides."""

    resolved_config_root = _resolve_config_root(config_root)

    if refresh_cache:
        _load_runtime_config_cached.cache_clear()

    return _load_runtime_config_cached(str(resolved_config_root))


def load_ingest_trial_profiles(
    config_root: str | Path | None = None,
) -> dict[str, IngestTrialProfileConfig]:
    """Load typed ingest trial profiles indexed by payload `profile_id`."""

    resolved_config_root = _resolve_config_root(config_root)
    runtime_dir = resolved_config_root / "runtime"
    schema_dir = resolved_config_root / "schemas" / "runtime"

    return _load_ingest_trial_profile_models(
        runtime_dir=runtime_dir,
        schema_dir=schema_dir,
    )


def load_ingest_trial_profile(
    profile_id: str,
    config_root: str | Path | None = None,
) -> IngestTrialProfileConfig:
    """Resolve one ingest trial profile by payload `profile_id` with deterministic errors."""

    resolved_profile_id = profile_id.strip()
    if not resolved_profile_id:
        raise ValueError("profile_id must be non-empty.")

    profiles = load_ingest_trial_profiles(config_root=config_root)
    profile = profiles.get(resolved_profile_id)
    if profile is not None:
        return profile

    available_profile_ids = ", ".join(sorted(profiles)) if profiles else "<none>"
    raise ValueError(
        f"Ingest trial profile '{resolved_profile_id}' was not found. "
        f"Available profile_ids: {available_profile_ids}"
    )


def resolve_gdrive_storage_config(
    storage_config: StorageConfig,
    *,
    env: Mapping[str, str] | None = None,
    runtime_config: RuntimeConfig | None = None,
) -> ResolvedGDriveStorageConfig:
    """Resolve runtime values for gdrive storage from config + environment."""

    if storage_config.backend != "gdrive":
        raise ValueError("Storage backend is not configured for gdrive.")

    source_env = env or os.environ
    secrets_resolver = (
        build_secrets_resolver(runtime_config=runtime_config, env=source_env)
        if runtime_config is not None
        else None
    )
    gdrive_config = storage_config.gdrive

    oauth_client_secret_path = (gdrive_config.oauth_client_secret_path or "").strip()
    if not oauth_client_secret_path:
        try:
            if secrets_resolver is not None and secrets_resolver.has_reference(
                "gdrive.oauth_client_secret_path"
            ):
                oauth_client_secret_path = (
                    secrets_resolver.resolve_reference(
                        "gdrive.oauth_client_secret_path",
                        required=True,
                    )
                    or ""
                ).strip()
            else:
                oauth_client_secret_path = resolve_required_env(
                    env=source_env,
                    key=gdrive_config.oauth_client_secret_env,
                )
        except ValueError as error:
            raise SecretNotFoundError(str(error)) from error

    folder_id = (gdrive_config.folder_id or "").strip()
    if not folder_id:
        try:
            if secrets_resolver is not None and secrets_resolver.has_reference(
                "gdrive.folder_id"
            ):
                folder_id = (
                    secrets_resolver.resolve_reference(
                        "gdrive.folder_id",
                        required=True,
                    )
                    or ""
                ).strip()
            else:
                folder_id = resolve_env_with_fallback(
                    env=source_env,
                    key=gdrive_config.folder_id_env,
                    fallback=gdrive_config.folder_id,
                )
        except ValueError as error:
            raise SecretNotFoundError(str(error)) from error

    token_path = gdrive_config.token_path.strip()
    if not token_path:
        raise ValueError("GDrive token_path must be non-empty.")

    return ResolvedGDriveStorageConfig(
        oauth_client_secret_path=oauth_client_secret_path,
        folder_id=folder_id,
        token_path=token_path,
        allow_interactive_auth=gdrive_config.allow_interactive_auth,
    )
