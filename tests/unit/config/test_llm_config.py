from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from skg_pipeline.config.loader import load_runtime_config
from skg_pipeline.config.models import LlmServiceConfig


def _write_yaml(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")


def _build_config_tree(tmp_path: Path) -> Path:
    config_root = tmp_path / "config"

    _write_yaml(
        config_root / "runtime" / "settings.yaml",
        """
        environment: test
        timezone: UTC
        log_level: INFO
        log_format: json
        log_destination: stdout
        log_include_traceback: true
        log_redacted_fields:
          - password
          - token
          - api_key
        pipeline_run_namespace: tests
        """,
    )
    _write_yaml(
        config_root / "runtime" / "mongodb.yaml",
        """
        enabled: false
        database: skg_pipeline
        uri_env: SKG_MONGODB_URI
        collections_schema_file: config/runtime/mongodb-collections.yaml
        papers_collection: papers
        raw_responses_collection: raw_responses
        pipeline_jobs_collection: pipeline_jobs
        server_selection_timeout_ms: 5000
        connect_timeout_ms: 10000
        """,
    )
    _write_yaml(
        config_root / "runtime" / "llm.yaml",
        """
        enabled: false
        api_base: http://localhost:4000
        api_key_env: SKG_LLM_API_KEY
        timeout_seconds: 120.0
        max_retries: 3
        default_temperature: 0.0
        default_max_tokens: 2048
        """,
    )
    _write_yaml(
        config_root / "runtime" / "storage.yaml",
        """
        backend: local
        local:
          root_dir: data/test/object_storage
        gdrive:
          oauth_client_secret_path: null
          oauth_client_secret_env: SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH
          folder_id: null
          folder_id_env: SKG_GDRIVE_FOLDER_ID
          token_path: data/.tokens/gdrive_oauth_token.json
          allow_interactive_auth: true
        """,
    )
    _write_yaml(
        config_root / "runtime" / "models" / "catalog.yaml",
        """
        models:
          - id: pdfmd.grobid
            provider: grobid
            model_name: grobid-default
            modality: pdf_to_markdown
            parameters: {}
        """,
    )

    return config_root


def test_llm_service_config_defaults_are_loaded() -> None:
    config = LlmServiceConfig.model_validate({})

    assert config.enabled is False
    assert config.api_base == "http://localhost:4000"
    assert config.api_key_env == "SKG_LLM_API_KEY"
    assert config.timeout_seconds == pytest.approx(120.0)
    assert config.max_retries == 3
    assert config.default_temperature == pytest.approx(0.0)
    assert config.default_max_tokens == 2048


def test_llm_service_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        LlmServiceConfig.model_validate(
            {
                "enabled": True,
                "unknown_key": "not-allowed",
            }
        )


def test_runtime_config_loader_includes_llm_namespace(tmp_path: Path) -> None:
    config_root = _build_config_tree(tmp_path)

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert runtime_config.llm.enabled is False
    assert runtime_config.llm.api_base == "http://localhost:4000"
    assert runtime_config.llm.api_key_env == "SKG_LLM_API_KEY"


def test_runtime_config_loader_overrides_llm_from_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_root = _build_config_tree(tmp_path)
    monkeypatch.setenv("SKG_LLM_ENABLED", "true")
    monkeypatch.setenv("SKG_LLM_API_BASE", "http://10.10.10.10:4000")
    monkeypatch.setenv("SKG_LLM_TIMEOUT_SECONDS", "45.5")
    monkeypatch.setenv("SKG_LLM_MAX_RETRIES", "7")
    monkeypatch.setenv("SKG_LLM_DEFAULT_TEMPERATURE", "0.2")
    monkeypatch.setenv("SKG_LLM_DEFAULT_MAX_TOKENS", "4096")

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert runtime_config.llm.enabled is True
    assert runtime_config.llm.api_base == "http://10.10.10.10:4000"
    assert runtime_config.llm.timeout_seconds == pytest.approx(45.5)
    assert runtime_config.llm.max_retries == 7
    assert runtime_config.llm.default_temperature == pytest.approx(0.2)
    assert runtime_config.llm.default_max_tokens == 4096
