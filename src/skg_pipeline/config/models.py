"""Typed runtime configuration models for the SKG pipeline."""

from __future__ import annotations

from typing import Any, Literal, Mapping, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class RuntimeSettingsConfig(BaseModel):
    """Global runtime settings loaded from config/runtime/settings.yaml."""

    model_config = ConfigDict(extra="forbid")

    environment: str = "development"
    timezone: str = "UTC"
    log_level: str = "INFO"
    log_format: Literal["json", "plain"] = "json"
    log_destination: Literal["stdout", "stderr"] = "stdout"
    log_include_traceback: bool = True
    log_redacted_fields: list[str] = Field(
        default_factory=lambda: [
            "password",
            "secret",
            "token",
            "api_key",
            "access_token",
            "refresh_token",
            "authorization",
            "client_secret",
        ]
    )
    pipeline_run_namespace: str = "neurips"

    @model_validator(mode="after")
    def _normalize_logging_settings(self) -> "RuntimeSettingsConfig":
        self.log_level = str(self.log_level).strip().upper() or "INFO"

        normalized_fields: list[str] = []
        seen_fields: set[str] = set()
        for field in self.log_redacted_fields:
            normalized_field = str(field).strip().lower()
            if not normalized_field or normalized_field in seen_fields:
                continue
            seen_fields.add(normalized_field)
            normalized_fields.append(normalized_field)

        if not normalized_fields:
            normalized_fields = ["password", "secret", "token", "api_key"]

        self.log_redacted_fields = normalized_fields
        return self


class MongoDBConfig(BaseModel):
    """MongoDB connection configuration metadata."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    database: str = "skg_pipeline"
    uri_env: str = "SKG_MONGODB_URI"
    collections_schema_file: str = "config/runtime/mongodb-collections.yaml"
    # Deprecated fields (kept for backward compatibility)
    papers_collection: str = "papers"
    raw_responses_collection: str = "raw_responses"
    pipeline_jobs_collection: str = "pipeline_jobs"
    server_selection_timeout_ms: int = 5000
    connect_timeout_ms: int = 10000


class LlmServiceConfig(BaseModel):
    """LLM API service connection configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    api_base: str = "http://localhost:4000"
    api_key_env: str = "SKG_LLM_API_KEY"
    timeout_seconds: float = 120.0
    max_retries: int = 3
    default_temperature: float = 0.0
    default_max_tokens: int = 2048


class LocalStorageConfig(BaseModel):
    """Local object storage adapter defaults."""

    model_config = ConfigDict(extra="forbid")

    root_dir: str = "data/02_interim/object_storage"


class GDriveStorageConfig(BaseModel):
    """Google Drive object storage adapter defaults and env references."""

    model_config = ConfigDict(extra="forbid")

    oauth_client_secret_path: str | None = None
    oauth_client_secret_env: str = "SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH"
    folder_id: str | None = None
    folder_id_env: str = "SKG_GDRIVE_FOLDER_ID"
    token_path: str = "data/.tokens/gdrive_oauth_token.json"
    allow_interactive_auth: bool = True


class StorageConfig(BaseModel):
    """Storage backend selection and backend-specific config."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["local", "gdrive"] = "local"
    local: LocalStorageConfig = Field(default_factory=LocalStorageConfig)
    gdrive: GDriveStorageConfig = Field(default_factory=GDriveStorageConfig)


class PdfDownloadStageConfig(BaseModel):
    """Stage 4 pdf_download module configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    batch_size: int = Field(default=100, ge=1)
    workers: int = Field(default=6, ge=1)
    concurrency_batch_size: int = Field(default=25, ge=1)
    split_pdf: bool = True
    storage_path_template: str = (
        "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}"
    )


class PdfDownloadRequestConfig(BaseModel):
    """HTTP timeout policy for Stage 4 pdf_download requests."""

    model_config = ConfigDict(extra="forbid")

    connect_timeout_seconds: float = Field(default=3.0, gt=0.0)
    read_timeout_seconds: float = Field(default=30.0, gt=0.0)


class PdfDownloadRetryConfig(BaseModel):
    """Retry policy for Stage 4 pdf_download requests."""

    model_config = ConfigDict(extra="forbid")

    max_retries: int = Field(default=4, ge=0)
    initial_delay_seconds: float = Field(default=1.0, ge=0.0)
    backoff_factor: float = Field(default=2.0, ge=1.0)
    max_delay_seconds: float = Field(default=16.0, ge=0.0)
    retry_on_status_codes: list[int] = Field(
        default_factory=lambda: [429, 500, 502, 503, 504]
    )


class OpenReviewAccountConfig(BaseModel):
    """One OpenReview account credential entry loaded from runtime config."""

    model_config = ConfigDict(extra="forbid")

    alias: str | None = None
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)

    @model_validator(mode="after")
    def _normalize_fields(self) -> "OpenReviewAccountConfig":
        normalized_alias = (self.alias or "").strip()
        normalized_username = str(self.username).strip()
        normalized_password = str(self.password).strip()

        self.alias = normalized_alias or None
        self.username = normalized_username
        self.password = normalized_password
        return self


class ArtifactPdfDownloadStageConfig(PdfDownloadStageConfig):
    """Stage 4 pdf_download config with request/retry namespaces."""

    openreview_sdk_enabled: bool = True
    openreview_accounts: list[OpenReviewAccountConfig] = Field(default_factory=list)
    openreview_sdk_max_retries: int = Field(default=3, ge=0)
    openreview_sdk_retry_backoff_seconds: float = Field(default=0.8, ge=0.0)
    openreview_requeue_max_attempts: int = Field(default=2, ge=1)
    openreview_retryable_status_codes: list[int] = Field(
        default_factory=lambda: [429, 500, 502, 503, 504]
    )
    request: PdfDownloadRequestConfig = Field(default_factory=PdfDownloadRequestConfig)
    retry: PdfDownloadRetryConfig = Field(default_factory=PdfDownloadRetryConfig)

    @model_validator(mode="after")
    def _validate_storage_path_template(self) -> "ArtifactPdfDownloadStageConfig":
        if "{paper_id}" not in self.storage_path_template:
            raise ValueError("storage_path_template must include '{paper_id}'.")

        seen_aliases: set[str] = set()
        for index, account in enumerate(self.openreview_accounts):
            if account.alias is None:
                continue
            normalized_alias = account.alias.strip().lower()
            if normalized_alias in seen_aliases:
                raise ValueError(
                    f"openreview_accounts contains duplicated alias "
                    f"'{account.alias}' at index {index}."
                )
            seen_aliases.add(normalized_alias)
        return self


class PdfParsingStageConfig(BaseModel):
    """Stage 4 pdf_parsing module configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    batch_size: int = Field(default=100, ge=1)
    workers: int = Field(default=2, ge=1)
    concurrency_batch_size: int = Field(default=10, ge=1)
    docling_concurrency_mode: Literal[
        "safe_thread_local", "serial_safe", "process_pool_safe"
    ] = "safe_thread_local"
    docling_max_workers: int = Field(default=4, ge=1)
    process_start_method: Literal["spawn", "forkserver"] = "spawn"
    process_task_timeout_seconds: float = Field(default=180.0, gt=0.0)
    shutdown_drain_timeout_seconds: float = Field(default=300.0, gt=0.0)
    failure_rate_degrade_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    allow_auto_degrade: bool = True
    parse_parts: list[str] = Field(
        default_factory=lambda: ["p1", "rest"],
        description="PDF parts to parse. Values: p1, rest, full.",
    )
    parser_engine: str = "docling"
    do_ocr: bool = False
    do_table_structure: bool = True
    accelerator_device: Literal["cpu", "cuda", "mps", "auto"] = "cpu"
    accelerator_num_threads: int | None = Field(default=None, ge=1)
    # When set (e.g. ``[0, 1]`` on Kaggle T4x2), each process-pool worker pins to one
    # physical GPU via ``CUDA_VISIBLE_DEVICES`` before Docling/torch import (spawn-safe).
    # Requires ``docling_concurrency_mode=process_pool_safe`` and ``accelerator_device=cuda``.
    process_cuda_device_ids: list[int] | None = None
    storage_path_template: str = (
        "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}"
    )

    @field_validator("process_cuda_device_ids")
    @classmethod
    def _normalize_process_cuda_device_ids(
        cls, value: list[int] | None
    ) -> list[int] | None:
        if value is None:
            return None
        normalized: list[int] = []
        for raw in value:
            device_id = int(raw)
            if device_id < 0:
                raise ValueError(
                    "process_cuda_device_ids must contain only non-negative integers."
                )
            normalized.append(device_id)
        return normalized or None

    @model_validator(mode="after")
    def _validate_pdf_parsing_policy(self) -> "PdfParsingStageConfig":
        if "{paper_id}" not in self.storage_path_template:
            raise ValueError("storage_path_template must include '{paper_id}'.")

        normalized_parts: list[str] = []
        seen_parts: set[str] = set()
        allowed_parts = {"p1", "rest", "full"}
        for part in self.parse_parts:
            normalized_part = str(part).strip().lower()
            if not normalized_part:
                continue
            if normalized_part not in allowed_parts:
                allowed = ", ".join(sorted(allowed_parts))
                raise ValueError(
                    f"parse_parts contains unsupported value '{part}'. Allowed: {allowed}."
                )
            if normalized_part in seen_parts:
                continue
            seen_parts.add(normalized_part)
            normalized_parts.append(normalized_part)

        if not normalized_parts:
            raise ValueError(
                "parse_parts must be non-empty and include at least one of: p1, rest, full."
            )

        normalized_engine = str(self.parser_engine).strip().lower()
        if normalized_engine != "docling":
            raise ValueError(
                "parser_engine currently supports only 'docling' in this phase."
            )

        self.parse_parts = normalized_parts
        self.parser_engine = normalized_engine
        self.docling_concurrency_mode = cast(
            Literal["safe_thread_local", "serial_safe", "process_pool_safe"],
            str(self.docling_concurrency_mode).strip().lower(),
        )
        self.accelerator_device = cast(
            Literal["cpu", "cuda", "mps", "auto"],
            str(self.accelerator_device).strip().lower(),
        )
        if self.process_cuda_device_ids:
            if self.docling_concurrency_mode != "process_pool_safe":
                raise ValueError(
                    "process_cuda_device_ids is only supported when "
                    "docling_concurrency_mode is 'process_pool_safe'."
                )
            if self.accelerator_device != "cuda":
                raise ValueError(
                    "process_cuda_device_ids requires accelerator_device='cuda' "
                    "(pinning uses CUDA_VISIBLE_DEVICES)."
                )
        return self


class EnrichStageConfig(BaseModel):
    """Enrich stage configuration namespace."""

    model_config = ConfigDict(extra="forbid")

    enabled_modules: list[str] = Field(default_factory=list)
    arxiv_enrichment: "ArxivEnrichmentModuleConfig" = Field(
        default_factory=lambda: ArxivEnrichmentModuleConfig()
    )
    cso_enrichment: "CsoEnrichmentModuleConfig" = Field(
        default_factory=lambda: CsoEnrichmentModuleConfig()
    )


class ArxivEnrichmentMatchingConfig(BaseModel):
    """Default matching thresholds/weights for stage2 arXiv enrichment."""

    model_config = ConfigDict(extra="forbid")

    title_weight: float = 0.7
    author_weight: float = 0.3
    title_min_threshold: float = 0.6
    author_min_threshold: float = 0.5
    final_score_threshold: float = 0.6
    early_stop_threshold: float = 0.85
    ambiguous_margin: float = 0.03


class ArxivEnrichmentModuleConfig(BaseModel):
    """Default module config for orchestrator stage2 arXiv enrichment workflow."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_paper_retries: int = 3
    batch_size: int = 100
    limit: int | None = None
    matching: ArxivEnrichmentMatchingConfig = Field(
        default_factory=ArxivEnrichmentMatchingConfig
    )


class CsoEnrichmentModuleConfig(BaseModel):
    """Default module config for orchestrator stage2 CSO enrichment workflow."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False)
    max_paper_retries: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum transient retry attempts before escalation to TERMINAL",
    )
    batch_size: int = Field(default=100, ge=1, le=10000)
    limit: int | None = Field(default=None, ge=0)
    workers: int = Field(
        default=4,
        ge=1,
        le=32,
        description=(
            "Number of worker processes for CSO classification. "
            "Conservative default for 16GB RAM. "
            "Tune via YAML only (no auto-detect)."
        ),
    )


class QualityGateRuleConfig(BaseModel):
    """Rule toggle + severity for quality gate checks."""

    model_config = ConfigDict(extra="allow")

    enabled: bool
    severity: Literal["ERROR", "WARNING"]
    error_threshold: float | None = None
    allowed_cf_chars: list[str] | None = None
    exclude_fields: list[str] | None = None
    model: Literal["lite", "full", "auto"] | None = None
    min_en_score_warning: float | None = None
    min_en_score_error: float | None = None


class QualityGateQualityAssuranceConfig(BaseModel):
    """Runtime policy for quality gate QA execution."""

    model_config = ConfigDict(extra="forbid")

    batch_size: int = 500
    rules: dict[str, QualityGateRuleConfig] = Field(default_factory=dict)


class QualityGateModuleConfig(BaseModel):
    """quality_gate stage module configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False)
    quality_assurance: QualityGateQualityAssuranceConfig = Field(
        default_factory=QualityGateQualityAssuranceConfig
    )


class QualityStageNamespaceConfig(BaseModel):
    """Container for nested `stages.quality_gate` payload."""

    model_config = ConfigDict(extra="forbid")

    quality_gate: QualityGateModuleConfig = Field(default_factory=QualityGateModuleConfig)


class QualityStageConfig(BaseModel):
    """Quality stage config loaded from `runtime/stages/quality.yaml`."""

    model_config = ConfigDict(extra="forbid")

    stages: QualityStageNamespaceConfig = Field(default_factory=QualityStageNamespaceConfig)


class ArtifactStageConfig(BaseModel):
    """Artifact stage configuration namespace."""

    model_config = ConfigDict(extra="forbid")

    pdf_download: ArtifactPdfDownloadStageConfig = Field(
        default_factory=ArtifactPdfDownloadStageConfig
    )
    pdf_parsing: PdfParsingStageConfig = Field(default_factory=PdfParsingStageConfig)


class AffiliationExtractionStageConfig(BaseModel):
    """Stage 5 affiliation_extraction module configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    model_name: str = "qwen3.6-27b"
    max_retries: int = Field(default=1, ge=0,
                             description="Step 1 LLM-level retry (handles timeout/rate-limit)")
    max_attempts: int = Field(default=3, ge=1,
                              description="Total extraction attempts across continue runs "
                                          "before auto-upgrade to TERMINAL")
    use_guided_decoding: bool = False
    enable_thinking: bool = False
    batch_size: int = Field(default=100, ge=1)
    workers: int = Field(default=1, ge=1)
    concurrency_batch_size: int = Field(default=25, ge=1)


class OntologyExtractionStageConfig(BaseModel):
    """Stage 5 ontology_extraction module configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    model_name: str = "qwen3.6-27b"
    max_retries: int = Field(
        default=1, ge=0, le=3,
        description="Step 2 LLM-level retry (handles malformed audit JSON)"
    )
    max_attempts: int = Field(
        default=3, ge=1,
        description="Total extraction attempts across continue runs "
                    "before auto-upgrade to TERMINAL"
    )
    use_guided_decoding: bool = False
    enable_thinking: bool = False
    enable_audit: bool = True
    batch_size: int = Field(default=100, ge=1)
    workers: int = Field(default=1, ge=1)
    concurrency_batch_size: int = Field(default=25, ge=1)


class AffiliationMatchingStageConfig(BaseModel):
    """Stage 5 affiliation_matching module configuration."""

    model_config = ConfigDict(extra="forbid")

    fuzzy_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    positional_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    positional_min_similarity: float = Field(default=0.5, ge=0.0, le=1.0)
    batch_size: int = Field(default=100, ge=1)


class CitationExtractionStageConfig(BaseModel):
    """Stage 5 citation_extraction module configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    batch_size: int = Field(default=100, ge=1)
    workers: int = Field(default=5, ge=1)
    chunk_size: int = Field(default=10, ge=1)
    max_chunks_per_paper: int = Field(default=30, ge=1)
    model_name: str = "qwen3.6-27b"
    use_guided_decoding: bool = True
    max_attempts: int = Field(
        default=3,
        ge=1,
        description="Total attempts across continue runs before auto-upgrade to TERMINAL.",
    )
    # promote_state_to: Removed in T-08. Engine now handles stage promotion via
    # _promote_stages_after_run() bulk update in Phase D.


class CitationVenueProfileConfig(BaseModel):
    """Keyword matching profile for one internal venue (e.g., NeurIPS, ICLR).

    Used by citation_matching to classify whether a reference's
    venue belongs to the internal corpus.
    """

    model_config = ConfigDict(extra="forbid")

    match_keywords: list[str] = Field(min_length=1)
    match_mode: Literal["word_boundary", "substring"] = "word_boundary"


class CitationMatchingStageConfig(BaseModel):
    """Stage 5 citation_matching module configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False, description="Enable/disable this module")
    batch_size: int = Field(default=200, ge=1, le=10000, description="MongoDB cursor batch size")
    internal_venues: dict[str, CitationVenueProfileConfig] = Field(
        default_factory=lambda: {
            "neurips": CitationVenueProfileConfig(
                match_keywords=[
                    "neurips",
                    "nips",
                    "advances in neural information processing systems",
                    "neural information processing systems",
                ],
                match_mode="word_boundary",
            )
        }
    )
    title_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    author_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    title_min_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    author_min_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    final_score_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    ambiguous_margin: float = Field(default=0.03, ge=0.0, le=1.0)


class SemanticStageConfig(BaseModel):
    """Semantic stage configuration namespace."""

    model_config = ConfigDict(extra="forbid")

    affiliation_extraction: AffiliationExtractionStageConfig = Field(
        default_factory=AffiliationExtractionStageConfig
    )
    affiliation_matching: AffiliationMatchingStageConfig = Field(
        default_factory=AffiliationMatchingStageConfig
    )
    citation_extraction: CitationExtractionStageConfig = Field(
        default_factory=CitationExtractionStageConfig
    )
    citation_matching: CitationMatchingStageConfig = Field(
        default_factory=CitationMatchingStageConfig
    )
    ontology_extraction: OntologyExtractionStageConfig = Field(
        default_factory=OntologyExtractionStageConfig
    )


class RdfConverterCoreMapperConfig(BaseModel):
    """Core mapper configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    emit_author_keywords: bool = Field(default=True)
    keyword_normalize: str = Field(default="lowercase_strip")
    keyword_min_length: int = Field(default=2, ge=1)
    keyword_language_tag: str = Field(default="en")


class RdfConverterSourceMapperConfig(BaseModel):
    """Source mapper configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)


class RdfConverterAffiliationsMapperConfig(BaseModel):
    """Affiliations mapper configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    emit_organization_type: bool = Field(default=True)


class RdfConverterSemanticsMapperConfig(BaseModel):
    """Semantics mapper configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    emit_predicate_invalid_warnings: bool = Field(default=True)


class RdfConverterCitationsMapperConfig(BaseModel):
    """Citations mapper configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)


class RdfConverterOutputConfig(BaseModel):
    """Output artifact paths and IRI base."""

    model_config = ConfigDict(extra="forbid")

    output_dir: str = Field(
        default="data/pipeline",
        description="Root output directory under which graph_export/{run_id}/ is created",
    )
    base_iri_resource: str = Field(
        default="https://duyhxm.github.io/skg-ontology/resource/core/",
        description="Base IRI for minting resource IRIs. Defaults to skgr: namespace.",
    )
    base_iri_by_venue: dict[str, str] = Field(
        default_factory=lambda: {
            "neurips": "https://duyhxm.github.io/skg-ontology/resource/neurips/",
        },
        description="Per-venue ABox resource namespace. Key = venue key (lowercase).",
    )


class RdfConverterMapperConfig(BaseModel):
    """Per-mapper toggles and fine-grained controls."""

    model_config = ConfigDict(extra="forbid")

    core: "RdfConverterCoreMapperConfig" = Field(
        default_factory=lambda: RdfConverterCoreMapperConfig()
    )
    source: "RdfConverterSourceMapperConfig" = Field(
        default_factory=lambda: RdfConverterSourceMapperConfig()
    )
    affiliations: "RdfConverterAffiliationsMapperConfig" = Field(
        default_factory=lambda: RdfConverterAffiliationsMapperConfig()
    )
    semantics: "RdfConverterSemanticsMapperConfig" = Field(
        default_factory=lambda: RdfConverterSemanticsMapperConfig()
    )
    citations: "RdfConverterCitationsMapperConfig" = Field(
        default_factory=lambda: RdfConverterCitationsMapperConfig()
    )


class VenueMappingConfig(BaseModel):
    """Per-venue track and presentation type mappings."""

    model_config = ConfigDict(extra="forbid")

    track_mapping: dict[str, str] = Field(default_factory=dict)
    presentation_mapping: dict[str, str] = Field(default_factory=dict)


class RdfConverterModuleConfig(BaseModel):
    """Default module config for Stage 6 RDF converter workflow."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False)
    batch_size: int = Field(default=200, ge=1, le=10000)

    # Output configuration
    output: "RdfConverterOutputConfig" = Field(
        default_factory=lambda: RdfConverterOutputConfig()
    )

    # Mapper-level configuration
    mappers: "RdfConverterMapperConfig" = Field(
        default_factory=lambda: RdfConverterMapperConfig()
    )

    # Canonical identifier priority (first present wins)
    canonical_identifier_priority: list[str] = Field(
        default_factory=lambda: ["doi", "arxiv", "openreview"]
    )

    # Seed IRI mappings for venue-specific individuals, keyed by venue name
    venue_mappings: dict[str, VenueMappingConfig] = Field(
        default_factory=lambda: {
            "neurips": VenueMappingConfig(
                track_mapping={
                    "main": "skgr-neurips:trackMain",
                    "datasets and benchmarks": "skgr-neurips:trackDatasetsAndBenchmarks",
                },
                presentation_mapping={
                    "Oral": "skgr-neurips:presentationOral",
                    "Poster": "skgr-neurips:presentationPoster",
                    "Spotlight": "skgr-neurips:presentationSpotlight",
                },
            )
        }
    )

    # Store backend
    store_backend: Literal["disk", "memory"] = "disk"
    store_path: str | None = Field(
        default=None,
        description=(
            "Path for disk-backed RocksDB store. "
            "Default: data/pipeline/{job_id}/rdf_store/"
        ),
    )


class GraphdbConnectionConfig(BaseModel):
    """GraphDB connection settings."""

    model_config = ConfigDict(extra="forbid")

    endpoint_url: str = Field(default="http://localhost:7200")
    repository_id_template: str = Field(
        default="skg-{venue}",
        description="Template for GraphDB repository ID. {venue} replaced at runtime.",
    )
    username: str | None = Field(default=None)
    password_env: str | None = Field(
        default=None, description="Env var name for GraphDB password"
    )


class SeedLoadingConfig(BaseModel):
    """Seed individuals loading config."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    seed_ttl: str = Field(
        default="src/skg_pipeline/infrastructure/ontology/skg-neurips-seed.ttl",
        description="Resolved seed TTL path (set at runtime by graphdb_loader workflow)."
    )
    seed_ttl_by_venue: dict[str, str] = Field(
        default_factory=dict,
        description="Per-venue seed TTL file path lookup",
    )


class OntologyLoadingConfig(BaseModel):
    """TBox + seed ontology loading config."""

    model_config = ConfigDict(extra="forbid")

    core_ttl: str = Field(
        default="src/skg_pipeline/infrastructure/ontology/skg-core.ttl"
    )
    extension_ttl: str = Field(
        default="src/skg_pipeline/infrastructure/ontology/skg-neurips-extension.ttl",
        description="Resolved extension TTL path (set at runtime by graphdb_loader workflow)."
    )
    extension_ttl_by_venue: dict[str, str] = Field(
        default_factory=dict,
        description="Per-venue extension TTL file path lookup",
    )
    seed: SeedLoadingConfig = Field(default_factory=SeedLoadingConfig)


class GraphdbOutputDiscoveryConfig(BaseModel):
    """File discovery for rdf_converter artifacts."""

    model_config = ConfigDict(extra="forbid")

    base_dir: str = Field(default="data/pipeline")
    rdf_run_id: str | None = Field(
        default=None,
        description="Override run_id for standalone reprocess scenarios",
    )


class GraphdbLoaderModuleConfig(BaseModel):
    """Default module config for Stage 6 GraphDB loader workflow."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False)
    batch_size: int = Field(default=5000, ge=1, le=50000)
    graphdb: GraphdbConnectionConfig = Field(default_factory=GraphdbConnectionConfig)
    auto_create_repo: bool = Field(default=True)
    clear_before_load: bool = Field(default=False)
    ontology: OntologyLoadingConfig = Field(default_factory=OntologyLoadingConfig)
    output: GraphdbOutputDiscoveryConfig = Field(
        default_factory=GraphdbOutputDiscoveryConfig
    )
    timeout_seconds: float = Field(default=300.0, ge=1.0)
    max_retries: int = Field(
        default=0,
        ge=0,
        description="Max retry attempts for TRANSIENT errors (0 = orchestrator handles retry)",
    )


class ExportStageConfig(BaseModel):
    """Export stage (Stage 6) configuration namespace."""

    model_config = ConfigDict(extra="forbid")

    rdf_converter: RdfConverterModuleConfig = Field(
        default_factory=RdfConverterModuleConfig
    )
    graphdb_loader: GraphdbLoaderModuleConfig = Field(
        default_factory=GraphdbLoaderModuleConfig
    )


class StageConfigBundle(BaseModel):
    """Container for stage-level configuration."""

    model_config = ConfigDict(extra="forbid")

    enrich: EnrichStageConfig = Field(default_factory=EnrichStageConfig)
    quality: QualityStageConfig = Field(default_factory=QualityStageConfig)
    artifact: ArtifactStageConfig = Field(default_factory=ArtifactStageConfig)
    semantic: SemanticStageConfig = Field(default_factory=SemanticStageConfig)
    export: ExportStageConfig = Field(default_factory=ExportStageConfig)


class ModelProfileConfig(BaseModel):
    """Single model profile entry in the model catalog."""

    model_config = ConfigDict(extra="forbid")

    id: str
    provider: str
    model_name: str
    modality: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class ModelCatalogConfig(BaseModel):
    """Collection of reusable model profiles."""

    model_config = ConfigDict(extra="forbid")

    models: list[ModelProfileConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_model_ids(self) -> "ModelCatalogConfig":
        model_ids = [model.id for model in self.models]
        duplicated_ids = sorted(
            {model_id for model_id in model_ids if model_ids.count(model_id) > 1}
        )
        if duplicated_ids:
            duplicated = ", ".join(duplicated_ids)
            raise ValueError(f"Duplicate model ids detected in catalog: {duplicated}")
        return self


class TaskModelProfileConfig(BaseModel):
    """Task-scoped model selection policy."""

    model_config = ConfigDict(extra="forbid")

    task: str
    default_model_id: str
    candidate_model_ids: list[str] = Field(default_factory=list)
    evaluation_metric_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _normalize_candidate_models(self) -> "TaskModelProfileConfig":
        if self.default_model_id not in self.candidate_model_ids:
            self.candidate_model_ids = [
                self.default_model_id,
                *self.candidate_model_ids,
            ]
        return self


class ExperimentProfileConfig(BaseModel):
    """One runnable experiment profile."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    task: str
    model_id: str
    dataset_uri: str
    output_dir: str
    random_seed: int = 42
    description: str | None = None


class IngestTrialModulePlanDefaultsConfig(BaseModel):
    """Default ingest module execution plan for one trial profile."""

    model_config = ConfigDict(extra="forbid")

    metadata_collect: bool
    arxiv_enrich: bool = False
    pdf_discovery: bool = False
    pdf_download: bool = False
    pdf_to_markdown: bool = False
    markdown_quality_check: bool = False


class IngestTrialFetchConfigDefaultsConfig(BaseModel):
    """Default source fetch configuration bundled in a trial profile."""

    model_config = ConfigDict(extra="forbid")

    use_seeded_data: bool
    api_version_default: str = Field(min_length=1)
    fetch_forum_notes: bool
    venue_id: str | None = None


class IngestTrialSourceRequestDefaultsConfig(BaseModel):
    """Default source request values bundled in a trial profile."""

    model_config = ConfigDict(extra="forbid")

    source_name: str = Field(min_length=1)
    venue: str | None = Field(default=None, min_length=1)
    year: int | None = None
    track: str | None = None
    fetch_config: IngestTrialFetchConfigDefaultsConfig


class IngestTrialProfileConfig(BaseModel):
    """Typed ingest trial profile loaded from runtime trial YAML files."""

    model_config = ConfigDict(extra="forbid")

    profile_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    module_plan_defaults: IngestTrialModulePlanDefaultsConfig
    source_request_defaults: IngestTrialSourceRequestDefaultsConfig
    allowed_run_overrides: list[str]
    tracking_tags: list[str]


def _deep_merge_dicts(
    base: dict[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(value, Mapping):
            merged[key] = _deep_merge_dicts(base_value, value)
            continue
        merged[key] = value
    return merged


def _normalize_name_token(token: str) -> str:
    return str(token).strip().lower()


def _normalize_name_list(values: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()

    for value in values:
        normalized_value = _normalize_name_token(value)
        if not normalized_value or normalized_value in seen:
            continue
        seen.add(normalized_value)
        normalized.append(normalized_value)

    return normalized


class APITimeoutsConfig(BaseModel):
    """Connection and read timeout policy values in seconds."""

    model_config = ConfigDict(extra="forbid")

    connect_seconds: float = 3.0
    read_seconds: float = 30.0
    total_seconds: float | None = None


class APIRetryConfig(BaseModel):
    """Retry and backoff policy configuration."""

    model_config = ConfigDict(extra="forbid")

    max_retries: int = 0
    initial_delay_seconds: float = 0.0
    backoff_factor: float = 2.0
    max_delay_seconds: float = 30.0
    retry_on_status_codes: list[int] = Field(default_factory=list)


class APIRateLimitConfig(BaseModel):
    """Rate limit policy configuration."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["none", "fixed_delay", "token_bucket"] = "none"
    requests_per_minute: int | None = None
    delay_seconds: float = 0.0
    burst: int | None = None
    pause_on_429_minutes: int = 5
    max_429_pauses: int = 5


class APIConcurrencyConfig(BaseModel):
    """Concurrency policy configuration."""

    model_config = ConfigDict(extra="forbid")

    max_inflight: int = 1


class APIResolvedPolicyConfig(BaseModel):
    """Fully resolved request policy for a specific API call context."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    transport: Literal["library", "requests", "aiohttp"] = "requests"
    timeouts: APITimeoutsConfig = Field(default_factory=APITimeoutsConfig)
    retry: APIRetryConfig = Field(default_factory=APIRetryConfig)
    rate_limit: APIRateLimitConfig = Field(default_factory=APIRateLimitConfig)
    concurrency: APIConcurrencyConfig = Field(default_factory=APIConcurrencyConfig)


class APITimeoutsOverrideConfig(BaseModel):
    """Partial timeout override values for service or operation policy."""

    model_config = ConfigDict(extra="forbid")

    connect_seconds: float | None = None
    read_seconds: float | None = None
    total_seconds: float | None = None


class APIRetryOverrideConfig(BaseModel):
    """Partial retry override values for service or operation policy."""

    model_config = ConfigDict(extra="forbid")

    max_retries: int | None = None
    initial_delay_seconds: float | None = None
    backoff_factor: float | None = None
    max_delay_seconds: float | None = None
    retry_on_status_codes: list[int] | None = None


class APIRateLimitOverrideConfig(BaseModel):
    """Partial rate-limit override values for service or operation policy."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["none", "fixed_delay", "token_bucket"] | None = None
    requests_per_minute: int | None = None
    delay_seconds: float | None = None
    burst: int | None = None
    pause_on_429_minutes: int | None = None
    max_429_pauses: int | None = None


class APIConcurrencyOverrideConfig(BaseModel):
    """Partial concurrency override values for service or operation policy."""

    model_config = ConfigDict(extra="forbid")

    max_inflight: int | None = None


class APIAuthPolicyConfig(BaseModel):
    """Service-level auth references into runtime secrets registry."""

    model_config = ConfigDict(extra="forbid")

    secret_refs: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _normalize_secret_refs(self) -> "APIAuthPolicyConfig":
        normalized_secret_refs: dict[str, str] = {}
        for auth_field, reference_id in self.secret_refs.items():
            normalized_auth_field = _normalize_name_token(auth_field)
            normalized_reference_id = str(reference_id).strip().lower()
            if not normalized_auth_field or not normalized_reference_id:
                continue
            normalized_secret_refs[normalized_auth_field] = normalized_reference_id

        self.secret_refs = normalized_secret_refs
        return self


class APIPolicyOverrideConfig(BaseModel):
    """Partial request policy fields that can override a lower-precedence policy."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    transport: Literal["library", "requests", "aiohttp"] | None = None
    timeouts: APITimeoutsOverrideConfig | None = None
    retry: APIRetryOverrideConfig | None = None
    rate_limit: APIRateLimitOverrideConfig | None = None
    concurrency: APIConcurrencyOverrideConfig | None = None


class APIServicePolicyConfig(APIPolicyOverrideConfig):
    """Service-level policy with optional operation-level overrides."""

    auth: APIAuthPolicyConfig | None = None
    operations: dict[str, APIPolicyOverrideConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _normalize_operation_names(self) -> "APIServicePolicyConfig":
        normalized_operations: dict[str, APIPolicyOverrideConfig] = {}
        for operation_name, operation_policy in self.operations.items():
            normalized_name = str(operation_name).strip().lower()
            if not normalized_name:
                continue
            normalized_operations[normalized_name] = operation_policy
        self.operations = normalized_operations
        return self


class APIPoliciesConfig(BaseModel):
    """Top-level API policy namespace for defaults and service policies."""

    model_config = ConfigDict(extra="forbid")

    defaults: APIResolvedPolicyConfig = Field(default_factory=APIResolvedPolicyConfig)
    services: dict[str, APIServicePolicyConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _normalize_service_names(self) -> "APIPoliciesConfig":
        normalized_services: dict[str, APIServicePolicyConfig] = {}
        for service_name, service_policy in self.services.items():
            normalized_name = str(service_name).strip().lower()
            if not normalized_name:
                continue
            normalized_services[normalized_name] = service_policy
        self.services = normalized_services
        return self


class SecretRegistryDefaultsConfig(BaseModel):
    """Global runtime secrets resolver behavior defaults."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    treat_empty_as_missing: bool = True


class SecretReferenceConfig(BaseModel):
    """One secret reference declaration for a runtime capability."""

    model_config = ConfigDict(extra="forbid")

    env_key: str = Field(min_length=1)
    required: bool = True
    description: str | None = None
    classification: Literal[
        "credential",
        "token",
        "endpoint_key",
        "connection_uri",
        "path",
        "other",
    ] = "credential"


class SecretCapabilityConfig(BaseModel):
    """Capability-scoped required and optional secret references."""

    model_config = ConfigDict(extra="forbid")

    required_refs: list[str] = Field(default_factory=list)
    optional_refs: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _normalize_references(self) -> "SecretCapabilityConfig":
        self.required_refs = _normalize_name_list(self.required_refs)
        self.optional_refs = _normalize_name_list(self.optional_refs)
        return self


class SecretServiceConfig(BaseModel):
    """Service-scoped secret references and capability mappings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    references: dict[str, SecretReferenceConfig] = Field(default_factory=dict)
    capabilities: dict[str, SecretCapabilityConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _normalize_and_validate(self) -> "SecretServiceConfig":
        normalized_references: dict[str, SecretReferenceConfig] = {}
        for reference_name, reference_payload in self.references.items():
            normalized_reference_name = _normalize_name_token(reference_name)
            if not normalized_reference_name:
                continue
            normalized_references[normalized_reference_name] = reference_payload

        normalized_capabilities: dict[str, SecretCapabilityConfig] = {}
        for capability_name, capability_payload in self.capabilities.items():
            normalized_capability_name = _normalize_name_token(capability_name)
            if not normalized_capability_name:
                continue
            normalized_capabilities[normalized_capability_name] = capability_payload

        self.references = normalized_references
        self.capabilities = normalized_capabilities

        known_references = set(self.references)
        unknown_references: set[str] = set()

        for capability_payload in self.capabilities.values():
            for reference_name in capability_payload.required_refs:
                if reference_name not in known_references:
                    unknown_references.add(reference_name)
            for reference_name in capability_payload.optional_refs:
                if reference_name not in known_references:
                    unknown_references.add(reference_name)

        if unknown_references:
            missing = ", ".join(sorted(unknown_references))
            raise ValueError(
                "Secret capability mappings reference undefined secret keys: "
                f"{missing}"
            )

        return self


class SecretsConfig(BaseModel):
    """Top-level runtime secrets registry."""

    model_config = ConfigDict(extra="forbid")

    defaults: SecretRegistryDefaultsConfig = Field(
        default_factory=SecretRegistryDefaultsConfig
    )
    services: dict[str, SecretServiceConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _normalize_service_names(self) -> "SecretsConfig":
        normalized_services: dict[str, SecretServiceConfig] = {}
        for service_name, service_payload in self.services.items():
            normalized_service_name = _normalize_name_token(service_name)
            if not normalized_service_name:
                continue
            normalized_services[normalized_service_name] = service_payload

        self.services = normalized_services
        return self

    def get_reference(
        self,
        *,
        service_name: str,
        reference_name: str,
    ) -> SecretReferenceConfig | None:
        normalized_service_name = _normalize_name_token(service_name)
        normalized_reference_name = _normalize_name_token(reference_name)
        if not normalized_service_name or not normalized_reference_name:
            return None

        service_payload = self.services.get(normalized_service_name)
        if service_payload is None:
            return None
        return service_payload.references.get(normalized_reference_name)

    def get_reference_by_id(self, reference_id: str) -> SecretReferenceConfig | None:
        service_name, reference_name = self.parse_reference_id(reference_id)
        return self.get_reference(
            service_name=service_name,
            reference_name=reference_name,
        )

    @staticmethod
    def parse_reference_id(reference_id: str) -> tuple[str, str]:
        normalized_reference_id = str(reference_id).strip().lower()
        if not normalized_reference_id:
            raise ValueError("secret reference id must be non-empty.")

        if "." not in normalized_reference_id:
            raise ValueError(
                "secret reference id must use '<service>.<reference>' format: "
                f"{reference_id}"
            )

        service_name, reference_name = normalized_reference_id.split(".", 1)
        if not service_name or not reference_name:
            raise ValueError(
                "secret reference id must use '<service>.<reference>' format: "
                f"{reference_id}"
            )

        return service_name, reference_name


class ResolvedGDriveStorageConfig(BaseModel):
    """Resolved runtime values required to initialize the GDrive adapter."""

    model_config = ConfigDict(extra="forbid")

    oauth_client_secret_path: str
    folder_id: str
    token_path: str
    allow_interactive_auth: bool


class CollectionIndexConfig(BaseModel):
    """Single index configuration for a MongoDB collection."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    fields: dict[str, int]  # e.g., {"canonical_id": 1, "created_at": -1}
    unique: bool = False
    sparse: bool = False
    background: bool = False


class CollectionTTLConfig(BaseModel):
    """TTL (time-to-live) configuration for auto-expiring documents."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(min_length=1)  # e.g., "created_at"
    seconds: int = Field(ge=1)  # e.g., 2592000 (30 days)


class CollectionSchema(BaseModel):
    """Single collection schema definition (loaded from YAML)."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(min_length=1)
    tier: str = Field(min_length=1)  # "domain", "evidence", "operations", "review"
    indexes: list[CollectionIndexConfig] = Field(default_factory=list)
    ttl: CollectionTTLConfig | None = None
    validation: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_no_ttl_and_regular_index_on_same_field(self) -> "CollectionSchema":
        """Prevent single-field index on TTL field (redundant)."""
        if self.ttl is None:
            return self

        ttl_field = self.ttl.field
        for index_config in self.indexes:
            # Only prevent single-field indexes on TTL field
            # Compound indexes (multiple fields) are allowed since they provide
            # different functionality
            if len(index_config.fields) == 1 and ttl_field in index_config.fields:
                raise ValueError(
                    f"Cannot have single-field index on TTL field '{ttl_field}' "
                    f"(index name: '{index_config.name}'). "
                    f"TTL already creates an index on this field."
                )

        return self

    @model_validator(mode="after")
    def _validate_index_name_uniqueness(self) -> "CollectionSchema":
        """Ensure index names are unique within collection."""
        index_names = [idx.name for idx in self.indexes]
        duplicates = [name for name in set(index_names) if index_names.count(name) > 1]

        if duplicates:
            duplicated = ", ".join(duplicates)
            raise ValueError(f"Duplicate index names in collection: {duplicated}")

        return self


class MongoDBCollectionsSchema(BaseModel):
    """Full collections schema loaded from mongodb-collections.yaml."""

    model_config = ConfigDict(extra="forbid")

    collections: dict[str, CollectionSchema] = Field(default_factory=dict, min_length=1)


class VenueProfileConfig(BaseModel):
    """Venue profile loaded from config/venues/{venue}/venue_profile.yaml."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    source: str = Field(min_length=1)
    venue: str = Field(min_length=1)
    venue_label: str = Field(min_length=1)
    description: str | None = None
    supported_years: list[int] = Field(default_factory=list)
    api_by_year: dict[str, str] = Field(default_factory=dict)
    venue_ids_by_year_track: dict[str, dict[str, list[str] | str]] = Field(
        default_factory=dict
    )
    defaults: dict[str, Any] = Field(default_factory=dict)


class FieldMappingRuleConfig(BaseModel):
    """Single field mapping rule configuration."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    transformer: str | None = None
    default: Any = None


class FieldMappingConfig(BaseModel):
    """Field mapping rules loaded from config/field_mappings/{profile}.yaml."""

    model_config = ConfigDict(extra="allow")

    version: str | None = None
    source: str | None = None
    venue: str | None = None
    profile_schema_id: str | None = None

    def get_rules(self) -> dict[str, FieldMappingRuleConfig]:
        """Get all field mapping rules (excluding metadata fields)."""
        metadata_fields = {"version", "source", "venue", "profile_schema_id"}
        rules: dict[str, FieldMappingRuleConfig] = {}

        # Use model_dump to get all fields including extra ones
        all_fields = self.model_dump()

        for key, value in all_fields.items():
            if key in metadata_fields or key.startswith("_"):
                continue

            if isinstance(value, dict) and "path" in value:
                try:
                    rules[key] = FieldMappingRuleConfig.model_validate(value)
                except Exception:
                    rules[key] = FieldMappingRuleConfig(
                        path=str(value.get("path", "")),
                        transformer=value.get("transformer"),
                        default=value.get("default"),
                    )

        return rules


class HitlProfileConfig(BaseModel):
    """One CLI profile for HITL workspace and dataset resolution."""

    model_config = ConfigDict(extra="forbid")

    workspace_root: str = "data/pipeline/hitl"
    dataset_key: str


class HitlConfig(BaseModel):
    """HITL runtime namespace used by the standalone HITL CLI tool."""

    model_config = ConfigDict(extra="forbid")

    profiles: dict[str, HitlProfileConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _normalize_profile_names(self) -> "HitlConfig":
        normalized_profiles: dict[str, HitlProfileConfig] = {}
        for profile_name, profile_payload in self.profiles.items():
            normalized_name = str(profile_name).strip().lower()
            if not normalized_name:
                continue
            normalized_profiles[normalized_name] = profile_payload
        self.profiles = normalized_profiles
        return self


class RuntimeConfig(BaseModel):
    """Top-level immutable runtime configuration object."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    settings: RuntimeSettingsConfig
    mongodb: MongoDBConfig
    llm: LlmServiceConfig = Field(default_factory=LlmServiceConfig)
    storage: StorageConfig
    stages: StageConfigBundle
    apis: APIPoliciesConfig = Field(default_factory=APIPoliciesConfig)
    secrets: SecretsConfig = Field(default_factory=SecretsConfig)
    model_catalog: ModelCatalogConfig
    task_models: dict[str, TaskModelProfileConfig] = Field(default_factory=dict)
    venues: dict[str, VenueProfileConfig] = Field(default_factory=dict)
    field_mappings: dict[str, FieldMappingConfig] = Field(default_factory=dict)
    hitl: HitlConfig = Field(default_factory=HitlConfig)

    def resolve_api_policy(
        self,
        *,
        service_name: str,
        operation_name: str | None = None,
    ) -> APIResolvedPolicyConfig:
        """Resolve API policy with defaults -> service -> operation precedence."""

        normalized_service_name = service_name.strip().lower()
        if not normalized_service_name:
            raise ValueError("service_name must be non-empty.")

        resolved_payload = self.apis.defaults.model_dump()
        service_policy = self.apis.services.get(normalized_service_name)

        if service_policy is None:
            return APIResolvedPolicyConfig.model_validate(resolved_payload)

        service_overrides = service_policy.model_dump(
            exclude_none=True,
            exclude={"operations", "auth"},
        )
        resolved_payload = _deep_merge_dicts(resolved_payload, service_overrides)

        normalized_operation_name = (operation_name or "").strip().lower()
        if normalized_operation_name:
            operation_policy = service_policy.operations.get(normalized_operation_name)
            if operation_policy is not None:
                operation_overrides = operation_policy.model_dump(exclude_none=True)
                resolved_payload = _deep_merge_dicts(
                    resolved_payload,
                    operation_overrides,
                )

        return APIResolvedPolicyConfig.model_validate(resolved_payload)
