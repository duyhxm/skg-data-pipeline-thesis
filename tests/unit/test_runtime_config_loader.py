from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import pytest

import skg_pipeline.config as config_module
from skg_pipeline.config import (
    SecretNotFoundError,
    load_ingest_trial_profile,
    load_ingest_trial_profiles,
    load_runtime_config,
    resolve_gdrive_storage_config,
)
from pydantic import ValidationError as PydanticValidationError

from skg_pipeline.config.models import (
    AffiliationMatchingStageConfig,
    AffiliationExtractionStageConfig,
    ArtifactPdfDownloadStageConfig,
    CitationMatchingStageConfig,
    PdfParsingStageConfig,
)

_RUNTIME_ENV_KEYS = [
    "SKG_LOG_LEVEL",
    "SKG_LOG_FORMAT",
    "SKG_LOG_DESTINATION",
    "SKG_LOG_INCLUDE_TRACEBACK",
    "SKG_LOG_REDACTED_FIELDS",
    "SKG_OBJECT_STORAGE_BACKEND",
    "SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH",
    "SKG_GDRIVE_FOLDER_ID",
    "SKG_GDRIVE_TOKEN_PATH",
    "SKG_GDRIVE_ALLOW_INTERACTIVE_AUTH",
    "SKG_MONGODB_ENABLED",
    "SKG_MONGO_DATABASE",
    "SKG_MONGODB_URI_ENV",
    "SKG_MONGO_RECORDS_COLLECTION",
    "SKG_MONGO_RAW_RESPONSES_COLLECTION",
    "SKG_MONGO_PIPELINE_OPS_COLLECTION",
    "SKG_MONGO_SERVER_SELECTION_TIMEOUT_MS",
    "SKG_MONGO_CONNECT_TIMEOUT_MS",
    "SKG_API_OPENREVIEW_ENABLED",
    "SKG_API_OPENREVIEW_MAX_RETRIES",
    "SKG_API_OPENREVIEW_INITIAL_DELAY_SECONDS",
    "SKG_API_OPENREVIEW_BACKOFF_FACTOR",
    "SKG_API_OPENREVIEW_MAX_DELAY_SECONDS",
    "SKG_API_OPENREVIEW_RETRY_STATUS_CODES",
    "SKG_API_OPENREVIEW_DELAY_SECONDS",
    "SKG_API_OPENREVIEW_REQUESTS_PER_MINUTE",
    "SKG_API_OPENREVIEW_RATE_LIMIT_MODE",
    "SKG_API_OPENREVIEW_BURST",
    "SKG_API_OPENREVIEW_CONNECT_TIMEOUT_SECONDS",
    "SKG_API_OPENREVIEW_READ_TIMEOUT_SECONDS",
    "SKG_API_OPENREVIEW_TOTAL_TIMEOUT_SECONDS",
    "SKG_API_OPENREVIEW_MAX_INFLIGHT",
    "SKG_API_OPENREVIEW_TRANSPORT",
    "OPENREVIEW_ACCOUNTS_JSON",
]


def _clear_runtime_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _RUNTIME_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _write_yaml(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_ingest_trial_profile_schema(config_root: Path) -> None:
    _write_json(
        config_root
        / "schemas"
        / "runtime"
        / "trials"
        / "ingest_trial_profile.schema.json",
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": [
                "profile_id",
                "description",
                "module_plan_defaults",
                "source_request_defaults",
                "allowed_run_overrides",
                "tracking_tags",
            ],
            "properties": {
                "profile_id": {
                    "type": "string",
                    "minLength": 1,
                },
                "description": {
                    "type": "string",
                    "minLength": 1,
                },
                "module_plan_defaults": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "metadata_collect": {"type": "boolean"},
                        "arxiv_enrich": {"type": "boolean"},
                        "pdf_discovery": {"type": "boolean"},
                        "pdf_download": {"type": "boolean"},
                        "pdf_to_markdown": {"type": "boolean"},
                        "markdown_quality_check": {"type": "boolean"},
                    },
                    "required": ["metadata_collect"],
                },
                "source_request_defaults": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["source_name", "fetch_config"],
                    "properties": {
                        "source_name": {
                            "type": "string",
                            "minLength": 1,
                        },
                        "year": {"type": "integer"},
                        "track": {
                            "type": "string",
                            "minLength": 1,
                        },
                        "fetch_config": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "use_seeded_data",
                                "api_version_default",
                                "fetch_forum_notes",
                            ],
                            "properties": {
                                "use_seeded_data": {"type": "boolean"},
                                "api_version_default": {
                                    "type": "string",
                                    "minLength": 1,
                                },
                                "fetch_forum_notes": {"type": "boolean"},
                                "venue_id": {
                                    "type": "string",
                                    "minLength": 1,
                                },
                            },
                        },
                    },
                },
                "allowed_run_overrides": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "minLength": 1,
                    },
                    "uniqueItems": True,
                },
                "tracking_tags": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "minLength": 1,
                    },
                    "uniqueItems": True,
                },
            },
        },
    )


def _write_ingest_trial_profile(
    config_root: Path,
    *,
    file_stem: str,
    profile_id: str,
) -> None:
    _write_yaml(
        config_root / "runtime" / "trials" / "ingest" / f"{file_stem}.yaml",
        f"""
                profile_id: {profile_id}
                description: Test ingest profile {profile_id}
                module_plan_defaults:
                    metadata_collect: true
                    arxiv_enrich: false
                    pdf_discovery: false
                    pdf_download: false
                    pdf_to_markdown: false
                    markdown_quality_check: false
                source_request_defaults:
                    source_name: openreview
                    year: 2026
                    track: Conference
                    fetch_config:
                        use_seeded_data: true
                        api_version_default: v2
                        fetch_forum_notes: false
                allowed_run_overrides:
                    - source_request.year
                tracking_tags:
                    - ingest
                    - trial
                """,
    )


def _write_api_policy_config_tree(
    *,
    config_root: Path,
    invalid_api_policy_shape: bool,
    include_auth_secret_refs: bool,
    auth_secret_refs: dict[str, str] | None = None,
) -> None:
    _write_json(
        config_root / "schemas" / "runtime" / "apis" / "defaults.schema.json",
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean"},
                "transport": {"type": "string"},
                "timeouts": {"type": "object"},
                "retry": {"type": "object"},
                "rate_limit": {"type": "object"},
                "concurrency": {"type": "object"},
            },
            "required": [
                "enabled",
                "transport",
                "timeouts",
                "retry",
                "rate_limit",
                "concurrency",
            ],
            "additionalProperties": False,
        },
    )
    _write_json(
        config_root / "schemas" / "runtime" / "apis" / "service.schema.json",
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean"},
                "transport": {"type": "string"},
                "timeouts": {"type": "object"},
                "retry": {"type": "object"},
                "rate_limit": {"type": "object"},
                "concurrency": {"type": "object"},
                "auth": {"type": "object"},
                "operations": {"type": "object"},
            },
            "additionalProperties": False,
        },
    )

    _write_yaml(
        config_root / "runtime" / "apis" / "defaults.yaml",
        """
                enabled: true
                transport: requests
                timeouts:
                    connect_seconds: 1.5
                    read_seconds: 15.0
                    total_seconds: 20.0
                retry:
                    max_retries: 2
                    initial_delay_seconds: 0.2
                    backoff_factor: 2.0
                    max_delay_seconds: 2.0
                    retry_on_status_codes:
                        - 429
                        - 503
                rate_limit:
                    mode: token_bucket
                    requests_per_minute: 120
                    delay_seconds: 0.0
                    burst: 10
                concurrency:
                    max_inflight: 4
                """,
    )

    if invalid_api_policy_shape:
        _write_yaml(
            config_root / "runtime" / "apis" / "openreview.yaml",
            """
                        enabled: maybe
                        transport: library
                        retry:
                            max_retries: not-an-integer
                        operations:
                            list_notes: true
                        """,
        )
    else:
        auth_secret_refs = auth_secret_refs or {
            "username": "openreview.username",
            "password": "openreview.password",
        }
        openreview_lines = [
            "enabled: true",
            "transport: library",
            "timeouts:",
            "  connect_seconds: 2.5",
            "retry:",
            "  max_retries: 4",
            "rate_limit:",
            "  mode: token_bucket",
            "  requests_per_minute: 90",
            "concurrency:",
            "  max_inflight: 3",
        ]

        if include_auth_secret_refs:
            openreview_lines.extend(["auth:", "  secret_refs:"])
            for key in sorted(auth_secret_refs):
                openreview_lines.append(f"    {key}: {auth_secret_refs[key]}")

        openreview_lines.extend(
            [
                "operations:",
                "  list_notes:",
                "    retry:",
                "      max_retries: 6",
                "    rate_limit:",
                "      requests_per_minute: 80",
            ]
        )

        _write_yaml(
            config_root / "runtime" / "apis" / "openreview.yaml",
            "\n".join(openreview_lines),
        )

    _write_yaml(
        config_root / "runtime" / "apis" / "arxiv.yaml",
        """
                enabled: true
                transport: library
                retry:
                    max_retries: 1
                rate_limit:
                    mode: fixed_delay
                    delay_seconds: 3.0
                """,
    )


def _write_secrets_config_tree(*, config_root: Path) -> None:
    _write_json(
        config_root / "schemas" / "runtime" / "secrets" / "defaults.schema.json",
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["enabled", "treat_empty_as_missing"],
            "properties": {
                "enabled": {"type": "boolean"},
                "treat_empty_as_missing": {"type": "boolean"},
            },
        },
    )
    _write_json(
        config_root / "schemas" / "runtime" / "secrets" / "service.schema.json",
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["enabled", "references", "capabilities"],
            "properties": {
                "enabled": {"type": "boolean"},
                "references": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["env_key", "required"],
                        "properties": {
                            "env_key": {"type": "string", "minLength": 1},
                            "required": {"type": "boolean"},
                            "description": {"type": ["string", "null"]},
                            "classification": {"type": "string"},
                        },
                    },
                },
                "capabilities": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["required_refs", "optional_refs"],
                        "properties": {
                            "required_refs": {
                                "type": "array",
                                "items": {"type": "string", "minLength": 1},
                                "uniqueItems": True,
                            },
                            "optional_refs": {
                                "type": "array",
                                "items": {"type": "string", "minLength": 1},
                                "uniqueItems": True,
                            },
                        },
                    },
                },
            },
        },
    )

    _write_yaml(
        config_root / "runtime" / "secrets" / "defaults.yaml",
        """
                enabled: true
                treat_empty_as_missing: true
                """,
    )
    _write_yaml(
        config_root / "runtime" / "secrets" / "services" / "openreview.yaml",
        """
                enabled: true
                references:
                  username:
                    env_key: OPENREVIEW_USERNAME
                    required: false
                    description: OpenReview username.
                    classification: credential
                  password:
                    env_key: OPENREVIEW_PASSWORD
                    required: false
                    description: OpenReview password.
                    classification: credential
                capabilities:
                  metadata_collect_live:
                    required_refs: []
                    optional_refs:
                      - username
                      - password
                """,
    )


def _resolve_api_policy(
    runtime_config: object,
    *,
    service_name: str,
    operation_name: str | None = None,
) -> object:
    runtime_resolver = getattr(runtime_config, "resolve_api_policy", None)
    if callable(runtime_resolver):
        return runtime_resolver(
            service_name=service_name,
            operation_name=operation_name,
        )

    module_resolver = getattr(config_module, "resolve_api_policy", None)
    if callable(module_resolver):
        return module_resolver(
            runtime_config,
            service_name=service_name,
            operation_name=operation_name,
        )

    pytest.fail(
        "Missing API policy resolver. Expected resolve_api_policy("
        "service_name, operation_name=None)."
    )


def _build_runtime_config_tree(
    *,
    tmp_path: Path,
    storage_backend: str = "local",
    include_api_policies: bool = False,
    invalid_api_policy_shape: bool = False,
    include_secrets_registry: bool = False,
    include_api_auth_secret_refs: bool = False,
    auth_secret_refs: dict[str, str] | None = None,
) -> Path:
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
        raw_responses_collection: raw_responses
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
        f"""
        backend: {storage_backend}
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
          - id: pdfmd.gpt4o-mini
            provider: openai
            model_name: gpt-4o-mini
            modality: pdf_to_markdown
            parameters: {}
        """,
    )
    _write_yaml(
        config_root / "runtime" / "models" / "tasks" / "pdf_to_markdown.yaml",
        """
        task: pdf_to_markdown
        default_model_id: pdfmd.grobid
        candidate_model_ids:
          - pdfmd.grobid
          - pdfmd.gpt4o-mini
        evaluation_metric_ids:
          - markdown_structure_f1
        """,
    )

    if include_api_policies:
        _write_api_policy_config_tree(
            config_root=config_root,
            invalid_api_policy_shape=invalid_api_policy_shape,
            include_auth_secret_refs=include_api_auth_secret_refs,
            auth_secret_refs=auth_secret_refs,
        )

    if include_secrets_registry:
        _write_secrets_config_tree(config_root=config_root)

    return config_root


def test_load_runtime_config_returns_typed_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert runtime_config.settings.environment == "test"
    assert runtime_config.storage.backend == "local"


def test_load_runtime_config_parses_artifact_stage_pdf_download_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)
    _write_yaml(
        config_root / "runtime" / "stages" / "artifact.yaml",
        """
                pdf_download:
                    enabled: true
                    batch_size: 32
                    workers: 3
                    concurrency_batch_size: 12
                    split_pdf: false
                    storage_path_template: "{database_name}/{primary_source}/{paper_id}"
                    request:
                        connect_timeout_seconds: 2.5
                        read_timeout_seconds: 15.0
                    retry:
                        max_retries: 2
                        initial_delay_seconds: 0.5
                        backoff_factor: 2.0
                        max_delay_seconds: 8.0
                        retry_on_status_codes:
                            - 429
                            - 503
                """,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)
    pdf_config = runtime_config.stages.artifact.pdf_download

    assert pdf_config.enabled is True
    assert pdf_config.batch_size == 32
    assert pdf_config.workers == 3
    assert pdf_config.concurrency_batch_size == 12
    assert pdf_config.split_pdf is False
    assert (
        pdf_config.storage_path_template
        == "{database_name}/{primary_source}/{paper_id}"
    )
    assert pdf_config.request.connect_timeout_seconds == pytest.approx(2.5)
    assert pdf_config.request.read_timeout_seconds == pytest.approx(15.0)
    assert pdf_config.retry.max_retries == 2
    assert pdf_config.retry.retry_on_status_codes == [429, 503]


def test_load_runtime_config_parses_artifact_stage_pdf_parsing_concurrency_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)
    _write_yaml(
        config_root / "runtime" / "stages" / "artifact.yaml",
        """
                pdf_parsing:
                    enabled: true
                    batch_size: 50
                    workers: 3
                    concurrency_batch_size: 8
                    docling_concurrency_mode: process_pool_safe
                    process_start_method: forkserver
                    process_task_timeout_seconds: 240
                    shutdown_drain_timeout_seconds: 420
                    failure_rate_degrade_threshold: 0.75
                    allow_auto_degrade: false
                    parse_parts:
                        - p1
                        - rest
                    parser_engine: docling
                    do_ocr: false
                    do_table_structure: true
                    storage_path_template: "{database_name}/{primary_source}/{paper_id}"
                """,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)
    pdf_parsing_config = runtime_config.stages.artifact.pdf_parsing

    assert pdf_parsing_config.enabled is True
    assert pdf_parsing_config.batch_size == 50
    assert pdf_parsing_config.workers == 3
    assert pdf_parsing_config.concurrency_batch_size == 8
    assert pdf_parsing_config.docling_concurrency_mode == "process_pool_safe"
    assert pdf_parsing_config.process_start_method == "forkserver"
    assert pdf_parsing_config.process_task_timeout_seconds == pytest.approx(240.0)
    assert pdf_parsing_config.shutdown_drain_timeout_seconds == pytest.approx(420.0)
    assert pdf_parsing_config.failure_rate_degrade_threshold == pytest.approx(0.75)
    assert pdf_parsing_config.allow_auto_degrade is False
    assert pdf_parsing_config.parse_parts == ["p1", "rest"]
    assert pdf_parsing_config.parser_engine == "docling"
    assert (
        pdf_parsing_config.storage_path_template
        == "{database_name}/{primary_source}/{paper_id}"
    )


def test_load_runtime_config_parses_semantic_stage_affiliation_extraction_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)
    _write_yaml(
        config_root / "runtime" / "stages" / "semantic.yaml",
        """
                affiliation_extraction:
                    model_name: qwen3.6-27b
                    max_retries: 2
                    use_guided_decoding: true
                    batch_size: 64
                """,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)
    semantic_config = runtime_config.stages.semantic.affiliation_extraction

    assert semantic_config.model_name == "qwen3.6-27b"
    assert semantic_config.max_retries == 2
    assert semantic_config.use_guided_decoding is True
    assert semantic_config.batch_size == 64


def test_load_runtime_config_parses_semantic_stage_affiliation_matching_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)
    _write_yaml(
        config_root / "runtime" / "stages" / "semantic.yaml",
        """
                affiliation_extraction:
                    model_name: qwen3.6-27b
                    max_retries: 1
                    use_guided_decoding: false
                    batch_size: 100
                affiliation_matching:
                    fuzzy_threshold: 0.9
                    positional_confidence: 0.7
                    positional_min_similarity: 0.55
                    batch_size: 32
                """,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)
    semantic_config = runtime_config.stages.semantic.affiliation_matching

    assert semantic_config.fuzzy_threshold == pytest.approx(0.9)
    assert semantic_config.positional_confidence == pytest.approx(0.7)
    assert semantic_config.positional_min_similarity == pytest.approx(0.55)
    assert semantic_config.batch_size == 32


def test_affiliation_extraction_stage_config_defaults_remain_stable() -> None:
    config = AffiliationExtractionStageConfig.model_validate({})

    assert config.model_name == "qwen3.6-27b"
    assert config.max_retries == 1
    assert config.use_guided_decoding is False
    assert config.batch_size == 100


def test_affiliation_extraction_config_extra_forbid() -> None:
    """extra="forbid" — unknown field raises ValidationError."""
    with pytest.raises(PydanticValidationError):
        AffiliationExtractionStageConfig.model_validate(
            {"unknown_field": "should_not_be_allowed"}
        )


def test_affiliation_matching_stage_config_defaults_remain_stable() -> None:
    config = AffiliationMatchingStageConfig.model_validate({})

    assert config.fuzzy_threshold == pytest.approx(0.85)
    assert config.positional_confidence == pytest.approx(0.6)
    assert config.positional_min_similarity == pytest.approx(0.5)
    assert config.batch_size == 100


# ── CitationMatchingStageConfig ──────────────────────────────────────


def test_citation_matching_stage_config_enabled_defaults_to_false() -> None:
    """``enabled`` resolves to ``False`` by default."""
    config = CitationMatchingStageConfig.model_validate({})
    assert config.enabled is False


def test_citation_matching_stage_config_enabled_can_be_overridden() -> None:
    """``enabled: true`` overrides the default to ``True``."""
    config = CitationMatchingStageConfig.model_validate({"enabled": True})
    assert config.enabled is True


def test_citation_matching_stage_config_batch_size_validates_ge_1() -> None:
    """``batch_size=0`` raises Pydantic ``ValidationError``."""
    with pytest.raises(PydanticValidationError):
        CitationMatchingStageConfig.model_validate({"batch_size": 0})


def test_citation_matching_stage_config_batch_size_validates_le_10000() -> None:
    """``batch_size=10001`` raises Pydantic ``ValidationError``."""
    with pytest.raises(PydanticValidationError):
        CitationMatchingStageConfig.model_validate({"batch_size": 10001})


def test_citation_matching_stage_config_extra_forbid() -> None:
    """``extra="forbid"`` rejects unknown fields."""
    with pytest.raises(PydanticValidationError):
        CitationMatchingStageConfig.model_validate(
            {"unknown_field": "should_not_be_allowed"}
        )


def test_citation_matching_stage_config_loads_without_enabled_key() -> None:
    """Existing config without ``enabled`` key loads using default ``False``."""
    config = CitationMatchingStageConfig.model_validate(
        {
            "batch_size": 200,
            "internal_venues": {
                "neurips": {
                    "match_keywords": ["neurips"],
                    "match_mode": "word_boundary",
                }
            },
            "title_weight": 0.7,
            "author_weight": 0.3,
            "title_min_threshold": 0.75,
            "author_min_threshold": 0.3,
            "final_score_threshold": 0.85,
            "ambiguous_margin": 0.03,
        }
    )
    assert config.enabled is False
    assert config.batch_size == 200


def test_citation_matching_stage_config_defaults_remain_stable() -> None:
    """Validate all default field values."""
    config = CitationMatchingStageConfig.model_validate({})
    assert config.enabled is False
    assert config.batch_size == 200
    assert "neurips" in config.internal_venues
    assert config.title_weight == pytest.approx(0.7)
    assert config.author_weight == pytest.approx(0.3)
    assert config.title_min_threshold == pytest.approx(0.75)
    assert config.final_score_threshold == pytest.approx(0.85)
    assert config.ambiguous_margin == pytest.approx(0.03)


def test_artifact_pdf_download_stage_config_keeps_backward_compatible_defaults() -> None:
    config = ArtifactPdfDownloadStageConfig.model_validate(
        {
            "enabled": True,
            "batch_size": 100,
            "split_pdf": True,
            "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
            "request": {
                "connect_timeout_seconds": 3.0,
                "read_timeout_seconds": 30.0,
            },
            "retry": {
                "max_retries": 4,
                "initial_delay_seconds": 1.0,
                "backoff_factor": 2.0,
                "max_delay_seconds": 16.0,
                "retry_on_status_codes": [429, 500, 502, 503, 504],
            },
        }
    )

    assert config.workers == 6
    assert config.openreview_sdk_max_retries == 3
    assert config.concurrency_batch_size == 25
    assert config.openreview_accounts == []
    assert config.openreview_requeue_max_attempts == 2
    assert config.openreview_retryable_status_codes == [429, 500, 502, 503, 504]


def test_env_override_parses_openreview_accounts_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)
    _write_yaml(
        config_root / "runtime" / "stages" / "artifact.yaml",
        """
                pdf_download:
                    enabled: true
                    openreview_sdk_enabled: true
                    storage_path_template: "{database_name}/{primary_source}/{paper_id}"
                """,
    )

    monkeypatch.setenv(
        "OPENREVIEW_ACCOUNTS_JSON",
        '[{"alias":"acc1","username":"user1","password":"pass1"},{"username":"user2","password":"pass2"}]',
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)
    accounts = runtime_config.stages.artifact.pdf_download.openreview_accounts
    assert len(accounts) == 2
    assert accounts[0].alias == "acc1"
    assert accounts[0].username == "user1"
    assert accounts[1].alias is None
    assert accounts[1].username == "user2"


def test_env_override_rejects_duplicate_openreview_account_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)
    _write_yaml(
        config_root / "runtime" / "stages" / "artifact.yaml",
        """
                pdf_download:
                    enabled: true
                    openreview_sdk_enabled: true
                    storage_path_template: "{database_name}/{primary_source}/{paper_id}"
                """,
    )
    monkeypatch.setenv(
        "OPENREVIEW_ACCOUNTS_JSON",
        '[{"alias":"dup","username":"user1","password":"pass1"},{"alias":"dup","username":"user2","password":"pass2"}]',
    )

    with pytest.raises(ValueError, match="duplicated alias"):
        load_runtime_config(config_root=config_root, refresh_cache=True)


def test_pdf_parsing_stage_config_keeps_backward_compatible_concurrency_defaults() -> None:
    config = PdfParsingStageConfig.model_validate(
        {
            "enabled": True,
            "batch_size": 100,
            "parse_parts": ["p1", "rest"],
            "parser_engine": "docling",
            "do_ocr": False,
            "do_table_structure": True,
            "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
        }
    )

    assert config.workers == 2
    assert config.concurrency_batch_size == 10
    assert config.docling_concurrency_mode == "safe_thread_local"
    assert config.docling_max_workers == 4
    assert config.process_start_method == "spawn"
    assert config.process_task_timeout_seconds == pytest.approx(180.0)
    assert config.shutdown_drain_timeout_seconds == pytest.approx(300.0)
    assert config.failure_rate_degrade_threshold == pytest.approx(0.5)
    assert config.allow_auto_degrade is True
    assert config.workers >= 1
    assert config.process_cuda_device_ids is None


def test_pdf_parsing_stage_config_rejects_invalid_concurrency_controls() -> None:
    with pytest.raises(ValueError, match="workers"):
        PdfParsingStageConfig.model_validate(
            {
                "workers": 0,
                "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
            }
        )

    with pytest.raises(ValueError, match="concurrency_batch_size"):
        PdfParsingStageConfig.model_validate(
            {
                "concurrency_batch_size": 0,
                "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
            }
        )

    with pytest.raises(ValueError, match="docling_max_workers"):
        PdfParsingStageConfig.model_validate(
            {
                "docling_max_workers": 0,
                "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
            }
        )

    with pytest.raises(ValueError, match="process_start_method"):
        PdfParsingStageConfig.model_validate(
            {
                "process_start_method": "fork",
                "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
            }
        )

    with pytest.raises(ValueError, match="process_task_timeout_seconds"):
        PdfParsingStageConfig.model_validate(
            {
                "process_task_timeout_seconds": 0,
                "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
            }
        )

    with pytest.raises(ValueError, match="shutdown_drain_timeout_seconds"):
        PdfParsingStageConfig.model_validate(
            {
                "shutdown_drain_timeout_seconds": 0,
                "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
            }
        )

    with pytest.raises(ValueError, match="failure_rate_degrade_threshold"):
        PdfParsingStageConfig.model_validate(
            {
                "failure_rate_degrade_threshold": 0,
                "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
            }
        )

    with pytest.raises(ValueError, match="failure_rate_degrade_threshold"):
        PdfParsingStageConfig.model_validate(
            {
                "failure_rate_degrade_threshold": 1.01,
                "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
            }
        )


def test_artifact_pdf_download_stage_config_rejects_invalid_concurrency_controls() -> None:
    with pytest.raises(ValueError, match="workers"):
        ArtifactPdfDownloadStageConfig.model_validate(
            {
                "workers": 0,
                "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
            }
        )

    with pytest.raises(ValueError, match="concurrency_batch_size"):
        ArtifactPdfDownloadStageConfig.model_validate(
            {
                "concurrency_batch_size": 0,
                "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
            }
        )


def test_load_runtime_config_parses_quality_stage_rules_map(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)

    _write_yaml(
        config_root / "runtime" / "stages" / "quality.yaml",
        """
                stages:
                    quality_gate:
                        quality_assurance:
                            batch_size: 500
                            rules:
                                INT_REQ_TITLE:
                                    enabled: true
                                    severity: ERROR
                                INT_REQ_ABSTRACT:
                                    enabled: true
                                    severity: WARNING
                                INT_REQ_AUTHORS:
                                    enabled: true
                                    severity: ERROR
                                SCH_DOM_SUBMISSION_STATUS:
                                    enabled: true
                                    severity: ERROR
                                SCH_RNG_DATE:
                                    enabled: true
                                    severity: WARNING
                                SCH_CARD_AUTHOR_COUNT:
                                    enabled: true
                                    severity: WARNING
                                CON_SAN_MOJIBAKE:
                                    enabled: true
                                    severity: WARNING
                                    error_threshold: 0.6
                                CON_SAN_SPECIAL_CHAR:
                                    enabled: true
                                    severity: WARNING
                                    error_threshold: 0.7
                                    allowed_cf_chars:
                                      - "\\u2009"
                                      - "\\u00A0"
                                CON_SAN_CONFUSABLE:
                                    enabled: true
                                    severity: WARNING
                                    error_threshold: 0.7
                                    exclude_fields:
                                      - authors
                                CON_STD_LANG_EN:
                                    enabled: true
                                    severity: ERROR
                                    model: lite
                                    min_en_score_warning: 0.7
                                    min_en_score_error: 0.5
                                CNS_IDR_INTERNAL_DUP:
                                    enabled: true
                                    severity: ERROR
                                CNS_IDR_EXTERNAL_DUP:
                                    enabled: true
                                    severity: ERROR
                """,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)
    qa_config = (
        runtime_config.stages.quality.stages.quality_gate.quality_assurance
    )

    assert qa_config.batch_size == 500
    assert len(qa_config.rules) == 12
    assert qa_config.rules["INT_REQ_TITLE"].enabled is True
    assert qa_config.rules["INT_REQ_TITLE"].severity == "ERROR"
    assert qa_config.rules["CON_SAN_MOJIBAKE"].error_threshold == pytest.approx(0.6)
    assert qa_config.rules["CON_SAN_SPECIAL_CHAR"].allowed_cf_chars == ["\u2009", "\u00A0"]
    assert qa_config.rules["CON_STD_LANG_EN"].model == "lite"


def test_env_override_precedence_applies_to_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)

    monkeypatch.setenv("SKG_OBJECT_STORAGE_BACKEND", "gdrive")
    monkeypatch.setenv(
        "SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH",
        "/tmp/gdrive-client-secret.json",
    )
    monkeypatch.setenv("SKG_GDRIVE_FOLDER_ID", "folder-001")
    monkeypatch.setenv("SKG_GDRIVE_TOKEN_PATH", "/tmp/gdrive-token.json")
    monkeypatch.setenv("SKG_GDRIVE_ALLOW_INTERACTIVE_AUTH", "false")

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)
    gdrive_runtime = resolve_gdrive_storage_config(runtime_config.storage)

    assert runtime_config.storage.backend == "gdrive"
    assert gdrive_runtime.oauth_client_secret_path == "/tmp/gdrive-client-secret.json"
    assert gdrive_runtime.folder_id == "folder-001"
    assert gdrive_runtime.token_path == "/tmp/gdrive-token.json"
    assert gdrive_runtime.allow_interactive_auth is False


def test_gdrive_backend_missing_secret_fails_runtime_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        storage_backend="gdrive",
    )

    with pytest.raises(
        SecretNotFoundError,
        match="SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH",
    ):
        load_runtime_config(config_root=config_root, refresh_cache=True)


def test_env_override_applies_mongo_runtime_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)

    monkeypatch.setenv("SKG_MONGODB_ENABLED", "true")
    monkeypatch.setenv("SKG_MONGO_DATABASE", "skg_pipeline_test")
    monkeypatch.setenv("SKG_MONGO_SERVER_SELECTION_TIMEOUT_MS", "7000")
    monkeypatch.setenv("SKG_MONGO_CONNECT_TIMEOUT_MS", "12000")

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert runtime_config.mongodb.enabled is True
    assert runtime_config.mongodb.database == "skg_pipeline_test"
    assert runtime_config.mongodb.server_selection_timeout_ms == 7000
    assert runtime_config.mongodb.connect_timeout_ms == 12000


def test_env_override_applies_structured_logging_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)

    monkeypatch.setenv("SKG_LOG_LEVEL", "debug")
    monkeypatch.setenv("SKG_LOG_FORMAT", "plain")
    monkeypatch.setenv("SKG_LOG_DESTINATION", "stderr")
    monkeypatch.setenv("SKG_LOG_INCLUDE_TRACEBACK", "false")
    monkeypatch.setenv("SKG_LOG_REDACTED_FIELDS", "password,token,api_key")

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert runtime_config.settings.log_level == "DEBUG"
    assert runtime_config.settings.log_format == "plain"
    assert runtime_config.settings.log_destination == "stderr"
    assert runtime_config.settings.log_include_traceback is False
    assert runtime_config.settings.log_redacted_fields == [
        "password",
        "token",
        "api_key",
    ]


def test_load_runtime_config_includes_api_policy_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_api_policies=True,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert hasattr(runtime_config, "apis")
    assert runtime_config.apis.defaults.retry.max_retries == 2
    assert "openreview" in runtime_config.apis.services


def test_api_policy_precedence_resolves_defaults_service_operation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_api_policies=True,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)
    resolved_policy = _resolve_api_policy(
        runtime_config,
        service_name="openreview",
        operation_name="list_notes",
    )

    assert resolved_policy.retry.max_retries == 6
    assert resolved_policy.timeouts.connect_seconds == pytest.approx(2.5)
    assert resolved_policy.timeouts.read_seconds == pytest.approx(15.0)
    assert resolved_policy.rate_limit.requests_per_minute == 80
    assert resolved_policy.concurrency.max_inflight == 3


def test_api_policy_env_overrides_apply_with_type_coercion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_api_policies=True,
    )

    monkeypatch.setenv("SKG_API_OPENREVIEW_ENABLED", "false")
    monkeypatch.setenv("SKG_API_OPENREVIEW_MAX_RETRIES", "9")
    monkeypatch.setenv("SKG_API_OPENREVIEW_DELAY_SECONDS", "1.25")
    monkeypatch.setenv("SKG_API_OPENREVIEW_REQUESTS_PER_MINUTE", "42")
    monkeypatch.setenv("SKG_API_OPENREVIEW_CONNECT_TIMEOUT_SECONDS", "4.5")
    monkeypatch.setenv("SKG_API_OPENREVIEW_READ_TIMEOUT_SECONDS", "27.0")

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)
    resolved_policy = _resolve_api_policy(
        runtime_config,
        service_name="openreview",
    )

    assert resolved_policy.enabled is False
    assert resolved_policy.retry.max_retries == 9
    assert resolved_policy.rate_limit.delay_seconds == pytest.approx(1.25)
    assert resolved_policy.rate_limit.requests_per_minute == 42
    assert resolved_policy.timeouts.connect_seconds == pytest.approx(4.5)
    assert resolved_policy.timeouts.read_seconds == pytest.approx(27.0)


def test_api_policy_env_override_surface_covers_retry_rate_limit_and_transport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_api_policies=True,
    )

    monkeypatch.setenv("SKG_API_OPENREVIEW_INITIAL_DELAY_SECONDS", "0.75")
    monkeypatch.setenv("SKG_API_OPENREVIEW_BACKOFF_FACTOR", "1.5")
    monkeypatch.setenv("SKG_API_OPENREVIEW_MAX_DELAY_SECONDS", "9.0")
    monkeypatch.setenv("SKG_API_OPENREVIEW_RETRY_STATUS_CODES", "408,429,503")
    monkeypatch.setenv("SKG_API_OPENREVIEW_RATE_LIMIT_MODE", "fixed_delay")
    monkeypatch.setenv("SKG_API_OPENREVIEW_BURST", "7")
    monkeypatch.setenv("SKG_API_OPENREVIEW_TOTAL_TIMEOUT_SECONDS", "33")
    monkeypatch.setenv("SKG_API_OPENREVIEW_MAX_INFLIGHT", "6")
    monkeypatch.setenv("SKG_API_OPENREVIEW_TRANSPORT", "requests")

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)
    resolved_policy = _resolve_api_policy(runtime_config, service_name="openreview")

    assert resolved_policy.retry.initial_delay_seconds == pytest.approx(0.75)
    assert resolved_policy.retry.backoff_factor == pytest.approx(1.5)
    assert resolved_policy.retry.max_delay_seconds == pytest.approx(9.0)
    assert resolved_policy.retry.retry_on_status_codes == [408, 429, 503]
    assert resolved_policy.rate_limit.mode == "fixed_delay"
    assert resolved_policy.rate_limit.burst == 7
    assert resolved_policy.timeouts.total_seconds == pytest.approx(33.0)
    assert resolved_policy.concurrency.max_inflight == 6
    assert resolved_policy.transport == "requests"


def test_api_policy_env_override_invalid_type_fails_fast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_api_policies=True,
    )

    monkeypatch.setenv("SKG_API_OPENREVIEW_MAX_RETRIES", "not-an-int")

    with pytest.raises(ValueError, match="SKG_API_OPENREVIEW_MAX_RETRIES"):
        load_runtime_config(config_root=config_root, refresh_cache=True)


def test_api_policy_missing_operation_override_falls_back_to_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_api_policies=True,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)
    service_policy = _resolve_api_policy(runtime_config, service_name="openreview")
    fallback_policy = _resolve_api_policy(
        runtime_config,
        service_name="openreview",
        operation_name="missing_operation",
    )

    assert fallback_policy == service_policy


def test_invalid_api_policy_shape_fails_fast_with_useful_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_api_policies=True,
        invalid_api_policy_shape=True,
    )

    with pytest.raises(ValueError, match="openreview|api policy|validation"):
        load_runtime_config(config_root=config_root, refresh_cache=True)


def test_runtime_config_loads_secrets_registry_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_secrets_registry=True,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert runtime_config.secrets.defaults.enabled is True
    assert runtime_config.secrets.defaults.treat_empty_as_missing is True
    reference = runtime_config.secrets.get_reference_by_id("openreview.username")
    assert reference is not None
    assert reference.env_key == "OPENREVIEW_USERNAME"


def test_api_policy_auth_secret_reference_guardrail_fails_for_undeclared_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_api_policies=True,
        include_api_auth_secret_refs=True,
    )

    with pytest.raises(ValueError, match="undeclared secret"):
        load_runtime_config(config_root=config_root, refresh_cache=True)


def test_api_policy_auth_secret_reference_guardrail_passes_when_registry_declares_refs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_api_policies=True,
        include_api_auth_secret_refs=True,
        include_secrets_registry=True,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert runtime_config.apis.services["openreview"].auth is not None


def test_non_api_runtime_sections_remain_stable_when_api_policy_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_api_policies=True,
    )

    monkeypatch.setenv("SKG_API_OPENREVIEW_MAX_RETRIES", "11")

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert runtime_config.settings.environment == "test"
    assert runtime_config.storage.backend == "local"
    assert runtime_config.mongodb.enabled is False


def test_ingest_trial_profiles_validate_successfully_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    baseline_config_root = _build_runtime_config_tree(tmp_path=tmp_path / "baseline")
    baseline_runtime_config = load_runtime_config(
        config_root=baseline_config_root,
        refresh_cache=True,
    )

    config_root = _build_runtime_config_tree(tmp_path=tmp_path / "with_profiles")
    _write_ingest_trial_profile_schema(config_root)

    _write_yaml(
        config_root / "runtime" / "trials" / "ingest" / "smoke.yaml",
        """
                profile_id: smoke
                description: Seeded smoke ingest profile.
                module_plan_defaults:
                    metadata_collect: true
                    arxiv_enrich: false
                    pdf_discovery: false
                    pdf_download: false
                    pdf_to_markdown: false
                    markdown_quality_check: false
                source_request_defaults:
                    source_name: openreview
                    year: 2026
                    track: Conference
                    fetch_config:
                        use_seeded_data: true
                        api_version_default: v2
                        fetch_forum_notes: false
                allowed_run_overrides:
                    - source_request.year
                    - source_request.track
                tracking_tags:
                    - ingest
                    - smoke
                """,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert (
        runtime_config.settings.model_dump()
        == baseline_runtime_config.settings.model_dump()
    )
    assert (
        runtime_config.mongodb.model_dump()
        == baseline_runtime_config.mongodb.model_dump()
    )
    assert (
        runtime_config.storage.model_dump()
        == baseline_runtime_config.storage.model_dump()
    )
    assert (
        runtime_config.stages.model_dump()
        == baseline_runtime_config.stages.model_dump()
    )


def test_ingest_trial_profile_schema_with_missing_profiles_keeps_loader_compatible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    baseline_config_root = _build_runtime_config_tree(tmp_path=tmp_path / "baseline")
    baseline_runtime_config = load_runtime_config(
        config_root=baseline_config_root,
        refresh_cache=True,
    )

    config_root = _build_runtime_config_tree(tmp_path=tmp_path / "schema_only")
    _write_ingest_trial_profile_schema(config_root)
    (config_root / "runtime" / "trials" / "ingest").mkdir(parents=True, exist_ok=True)

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert (
        runtime_config.settings.model_dump()
        == baseline_runtime_config.settings.model_dump()
    )
    assert (
        runtime_config.mongodb.model_dump()
        == baseline_runtime_config.mongodb.model_dump()
    )
    assert (
        runtime_config.storage.model_dump()
        == baseline_runtime_config.storage.model_dump()
    )
    assert (
        runtime_config.stages.model_dump()
        == baseline_runtime_config.stages.model_dump()
    )


def test_invalid_ingest_trial_profile_fails_fast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)
    _write_ingest_trial_profile_schema(config_root)

    _write_yaml(
        config_root / "runtime" / "trials" / "ingest" / "smoke.yaml",
        """
                profile_id: smoke
                description: Invalid ingest profile.
                module_plan_defaults:
                    metadata_collect: true
                source_request_defaults:
                    source_name: openreview
                    fetch_config:
                        use_seeded_data: true
                        api_version_default: v2
                        fetch_forum_notes: false
                allowed_run_overrides:
                    - source_request.year
                    - source_request.year
                tracking_tags:
                    - ingest
                """,
    )

    with pytest.raises(ValueError, match="trials/ingest/smoke.yaml"):
        load_runtime_config(config_root=config_root, refresh_cache=True)


def test_load_ingest_trial_profile_resolves_typed_profile_by_payload_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)
    _write_ingest_trial_profile_schema(config_root)
    _write_ingest_trial_profile(
        config_root,
        file_stem="smoke",
        profile_id="smoke",
    )

    profiles = load_ingest_trial_profiles(config_root=config_root)
    profile = load_ingest_trial_profile("smoke", config_root=config_root)

    assert list(profiles) == ["smoke"]
    assert profile.profile_id == "smoke"
    assert profile.module_plan_defaults.metadata_collect is True
    assert profile.source_request_defaults.fetch_config.use_seeded_data is True


def test_load_ingest_trial_profile_missing_profile_id_has_deterministic_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)
    _write_ingest_trial_profile_schema(config_root)
    _write_ingest_trial_profile(
        config_root,
        file_stem="smoke",
        profile_id="smoke",
    )

    with pytest.raises(
        ValueError,
        match="Ingest trial profile 'missing' was not found. Available profile_ids: smoke",
    ):
        load_ingest_trial_profile("missing", config_root=config_root)


def test_load_ingest_trial_profiles_duplicate_profile_id_fails_fast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)
    _write_ingest_trial_profile_schema(config_root)
    _write_ingest_trial_profile(
        config_root,
        file_stem="smoke",
        profile_id="smoke",
    )
    _write_ingest_trial_profile(
        config_root,
        file_stem="z_smoke_duplicate",
        profile_id="smoke",
    )

    with pytest.raises(
        ValueError,
        match="Duplicate ingest trial profile_id 'smoke'",
    ):
        load_ingest_trial_profiles(config_root=config_root)


def test_load_ingest_trial_profiles_filename_profile_id_mismatch_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)
    _write_ingest_trial_profile_schema(config_root)
    _write_ingest_trial_profile(
        config_root,
        file_stem="smoke",
        profile_id="not_smoke",
    )

    with pytest.raises(
        ValueError,
        match="filename 'smoke' does not match payload profile_id 'not_smoke'",
    ):
        load_ingest_trial_profiles(config_root=config_root)


def test_runtime_config_loads_multiple_secrets_service_families(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_secrets_registry=True,
    )
    _write_yaml(
        config_root / "runtime" / "secrets" / "services" / "mongodb.yaml",
        """
                enabled: true
                references:
                  uri:
                    env_key: SKG_MONGODB_URI
                    required: true
                    classification: connection_uri
                capabilities:
                  ingest_runtime:
                    required_refs:
                      - uri
                    optional_refs: []
                """,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert set(runtime_config.secrets.services) == {"mongodb", "openreview"}
    assert runtime_config.secrets.services["mongodb"].references["uri"].env_key == (
        "SKG_MONGODB_URI"
    )


def test_invalid_secret_defaults_payload_fails_schema_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_secrets_registry=True,
    )
    _write_yaml(
        config_root / "runtime" / "secrets" / "defaults.yaml",
        """
                enabled: maybe
                treat_empty_as_missing: true
                """,
    )

    with pytest.raises(ValueError, match="runtime/secrets/defaults.yaml"):
        load_runtime_config(config_root=config_root, refresh_cache=True)


def test_invalid_secret_service_capability_reference_fails_fast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_secrets_registry=True,
    )
    _write_yaml(
        config_root / "runtime" / "secrets" / "services" / "openreview.yaml",
        """
                enabled: true
                references:
                  username:
                    env_key: OPENREVIEW_USERNAME
                    required: false
                    classification: credential
                capabilities:
                  metadata_collect_live:
                    required_refs:
                      - password
                    optional_refs: []
                """,
    )

    with pytest.raises(ValueError, match="undefined secret keys"):
        load_runtime_config(config_root=config_root, refresh_cache=True)


def test_invalid_api_auth_secret_reference_format_fails_fast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(
        tmp_path=tmp_path,
        include_api_policies=True,
        include_api_auth_secret_refs=True,
        include_secrets_registry=True,
        auth_secret_refs={
            "username": "openreview",
            "password": "openreview.password",
        },
    )

    with pytest.raises(ValueError, match="invalid format"):
        load_runtime_config(config_root=config_root, refresh_cache=True)


def test_load_runtime_config_includes_venue_profiles_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)

    # Create venue profile
    _write_yaml(
        config_root / "venues" / "neurips" / "venue_profile.yaml",
        """
            version: "2.0"
            source: "openreview"
            venue: "neurips"
            venue_label: "NeurIPS"
            description: "Neural Information Processing Systems"
            supported_years:
              - 2024
            api_by_year:
              "2024": "v2"
            venue_ids_by_year_track:
              "2024":
                conference:
                  - "NeurIPS.cc/2024/Conference"
            defaults:
              venue_type: "conference"
        """,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert runtime_config.venues is not None
    assert "neurips" in runtime_config.venues
    venue_profile = runtime_config.venues["neurips"]
    assert venue_profile.venue == "neurips"
    assert venue_profile.version == "2.0"
    assert venue_profile.api_by_year["2024"] == "v2"


def test_load_runtime_config_includes_field_mappings_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)

    # Create field mapping
    _write_yaml(
        config_root / "field_mappings" / "neurips_2024.yaml",
        """
            version: "1.0"
            venue: "neurips"
            title:
              path: "content.title"
            abstract:
              path: "content.abstract"
              default: ""
            submission_status:
              path: "_forum_notes"
              transformer: "extract_decision_status"
        """,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert runtime_config.field_mappings is not None
    assert "neurips_2024" in runtime_config.field_mappings
    field_mapping = runtime_config.field_mappings["neurips_2024"]
    assert field_mapping.venue == "neurips"
    assert field_mapping.version == "1.0"

    # Check that rules were parsed
    rules = field_mapping.get_rules()
    assert "title" in rules
    assert rules["title"].path == "content.title"
    assert "submission_status" in rules
    assert rules["submission_status"].transformer == "extract_decision_status"


def test_load_runtime_config_handles_missing_venue_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)

    # Don't create venues directory - should still load successfully
    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert runtime_config.venues == {}


def test_load_runtime_config_handles_missing_field_mappings_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)

    # Don't create field_mappings directory - should still load successfully
    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert runtime_config.field_mappings == {}


def test_load_runtime_config_parses_hitl_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)
    _write_yaml(
        config_root / "runtime" / "hitl.yaml",
        """
                profiles:
                    Dev:
                        workspace_root: data/pipeline/hitl
                        dataset_key: dev_local
                    staging:
                        workspace_root: /tmp/hitl-staging
                        dataset_key: staging_cluster_a
                """,
    )

    runtime_config = load_runtime_config(config_root=config_root, refresh_cache=True)

    assert set(runtime_config.hitl.profiles) == {"dev", "staging"}
    assert runtime_config.hitl.profiles["dev"].workspace_root == "data/pipeline/hitl"
    assert runtime_config.hitl.profiles["dev"].dataset_key == "dev_local"
    assert runtime_config.hitl.profiles["staging"].workspace_root == "/tmp/hitl-staging"


def test_venue_profile_missing_required_fields_fails_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_env(monkeypatch)
    config_root = _build_runtime_config_tree(tmp_path=tmp_path)

    # Create invalid venue profile (missing 'venue' field)
    _write_yaml(
        config_root / "venues" / "neurips" / "venue_profile.yaml",
        """
            version: "2.0"
            source: "openreview"
            venue_label: "NeurIPS"
        """,
    )

    with pytest.raises(
        ValueError, match="Venue profile missing required 'venue' field"
    ):
        load_runtime_config(config_root=config_root, refresh_cache=True)
