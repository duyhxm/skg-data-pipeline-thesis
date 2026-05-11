"""MongoDB client factory for SKG pipeline persistence adapters."""

from __future__ import annotations

import importlib
import os
from typing import Any, Mapping

from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.config.secrets_resolver import SecretsResolver, build_secrets_resolver


class MongoClientFactory:
    """Build MongoDB client/database handles from runtime config and env."""

    def __init__(
        self,
        *,
        runtime_config: RuntimeConfig,
        env: Mapping[str, str] | None = None,
        mongo_client_cls: type[Any] | None = None,
        secrets_resolver: SecretsResolver | None = None,
    ) -> None:
        self._runtime_config = runtime_config
        self._env = env or os.environ
        self._mongo_client_cls = mongo_client_cls
        self._secrets_resolver = secrets_resolver or build_secrets_resolver(
            runtime_config=runtime_config,
            env=self._env,
        )

    def _resolve_uri(self) -> str:
        if self._secrets_resolver is not None and self._secrets_resolver.has_reference(
            "mongodb.uri"
        ):
            resolved_uri = self._secrets_resolver.resolve_reference(
                "mongodb.uri",
                required=True,
            )
            if resolved_uri is None:
                raise ValueError("Missing required MongoDB URI from secrets registry")
            return resolved_uri

        uri_env_key = self._runtime_config.mongodb.uri_env
        uri_value = (self._env.get(uri_env_key) or "").strip()
        if not uri_value:
            raise ValueError(
                f"Missing required MongoDB URI environment variable: {uri_env_key}"
            )
        return uri_value

    def create_client(self) -> Any:
        """Create a configured Mongo client instance."""

        uri_value = self._resolve_uri()

        if self._mongo_client_cls is None:
            try:
                mongo_module = importlib.import_module("pymongo")
            except ImportError as error:  # pragma: no cover - optional dependency path
                raise RuntimeError(
                    "Mongo persistence requires pymongo. Install it with `uv add pymongo`."
                ) from error
            mongo_client_cls = mongo_module.MongoClient
        else:
            mongo_client_cls = self._mongo_client_cls

        return mongo_client_cls(
            uri_value,
            serverSelectionTimeoutMS=self._runtime_config.mongodb.server_selection_timeout_ms,
            connectTimeoutMS=self._runtime_config.mongodb.connect_timeout_ms,
        )

    def get_database(self) -> Any:
        """Return configured Mongo database handle."""

        client = self.create_client()
        return client[self._runtime_config.mongodb.database]
