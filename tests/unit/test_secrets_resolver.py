from __future__ import annotations

from types import SimpleNamespace

import pytest

from skg_pipeline.config.models import SecretsConfig
from skg_pipeline.config.secrets_resolver import (
    MissingRequiredSecretsError,
    SecretsResolver,
)


def _runtime_stub() -> SimpleNamespace:
    secrets_config = SecretsConfig.model_validate(
        {
            "defaults": {
                "enabled": True,
                "treat_empty_as_missing": True,
            },
            "services": {
                "openreview": {
                    "enabled": True,
                    "references": {
                        "username": {
                            "env_key": "OPENREVIEW_USERNAME",
                            "required": False,
                            "classification": "credential",
                        },
                        "password": {
                            "env_key": "OPENREVIEW_PASSWORD",
                            "required": False,
                            "classification": "credential",
                        },
                    },
                    "capabilities": {
                        "metadata_collect_live": {
                            "required_refs": ["username"],
                            "optional_refs": ["password"],
                        }
                    },
                },
                "mongodb": {
                    "enabled": True,
                    "references": {
                        "uri": {
                            "env_key": "SKG_MONGODB_URI",
                            "required": True,
                            "classification": "connection_uri",
                        }
                    },
                    "capabilities": {
                        "ingest_runtime": {
                            "required_refs": ["uri"],
                            "optional_refs": [],
                        }
                    },
                },
            },
        }
    )
    return SimpleNamespace(secrets=secrets_config)


def test_secrets_resolver_resolves_reference_value_when_present() -> None:
    resolver = SecretsResolver(
        runtime_config=_runtime_stub(),
        env={"OPENREVIEW_USERNAME": "user-a"},
    )

    resolved = resolver.resolve_reference("openreview.username")

    assert resolved == "user-a"


def test_secrets_resolver_required_missing_raises_actionable_error() -> None:
    resolver = SecretsResolver(runtime_config=_runtime_stub(), env={})

    with pytest.raises(MissingRequiredSecretsError, match="mongodb.uri"):
        resolver.resolve_reference("mongodb.uri", required=True)


def test_secrets_resolver_optional_missing_returns_none() -> None:
    resolver = SecretsResolver(runtime_config=_runtime_stub(), env={})

    resolved = resolver.resolve_reference("openreview.password", required=False)

    assert resolved is None


def test_secrets_resolver_capability_validation_fails_on_missing_required_refs() -> (
    None
):
    resolver = SecretsResolver(runtime_config=_runtime_stub(), env={})

    with pytest.raises(
        MissingRequiredSecretsError, match="openreview.metadata_collect_live"
    ):
        resolver.validate_capability_requirements(
            capability_plan={"openreview": ["metadata_collect_live"]}
        )


def test_secrets_resolver_capability_validation_tracks_optional_missing_refs() -> None:
    resolver = SecretsResolver(
        runtime_config=_runtime_stub(),
        env={"OPENREVIEW_USERNAME": "resolved-user"},
    )

    readiness = resolver.validate_capability_requirements(
        capability_plan={"openreview": ["metadata_collect_live"]}
    )

    assert len(readiness) == 1
    assert readiness[0].resolved_required_refs == ("openreview.username",)
    assert readiness[0].missing_optional_refs == ("openreview.password",)


def test_secrets_resolver_treats_empty_string_as_missing_for_required_secret() -> None:
    resolver = SecretsResolver(
        runtime_config=_runtime_stub(),
        env={"SKG_MONGODB_URI": "   "},
    )

    with pytest.raises(MissingRequiredSecretsError, match="mongodb.uri"):
        resolver.resolve_reference("mongodb.uri", required=True)


def test_secrets_resolver_unknown_reference_raises_deterministic_error() -> None:
    resolver = SecretsResolver(runtime_config=_runtime_stub(), env={})

    with pytest.raises(ValueError, match="Unknown secret reference"):
        resolver.resolve_reference("openreview.missing_ref")
