"""Module registry and factory mappings for the script orchestrator.

This registry maintains:
- MODULE_REGISTRY: factory functions that instantiate workflow implementations
- MODULE_BLOCK_MAP: mapping of modules to block classes they own and can write
"""

from collections.abc import Callable
from typing import Any

from skg_pipeline.app.workflows.stage1_primary.openreview_flow import (
    OpenReviewPrimaryWorkflow,
)
from skg_pipeline.app.workflows.stage2_secondary.arxiv_flow import (
    ArxivEnrichmentWorkflow,
)
from skg_pipeline.app.workflows.stage2_secondary.cso_flow import (
    CsoEnrichmentWorkflow,
)
from skg_pipeline.app.workflows.stage3_quality_gate.quality_flow import (
    QualityGateWorkflow,
)
from skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow import (
    PdfDownloadWorkflow,
)
from skg_pipeline.config.loader import resolve_gdrive_storage_config
from skg_pipeline.contracts.models.enums import ModuleEnum
from skg_pipeline.infrastructure.storage.adapters.gdrive import (
    GoogleDriveObjectStorageAdapter,
)
from skg_pipeline.infrastructure.storage.adapters.local import LocalObjectStorageAdapter


def _create_pdf_parsing_workflow(ctx):
    """Lazily import pdf_parsing workflow to keep registry import-safe."""
    try:
        from skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow import (
            PdfParsingWorkflow,
        )
    except ModuleNotFoundError as exc:  # pragma: no cover - temporary PARSE-02 shim
        raise RuntimeError(
            "Module 'pdf_parsing' is registered but workflow implementation is missing. "
            "Implement 'PdfParsingWorkflow' in "
            "'skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow'."
        ) from exc

    return PdfParsingWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
        raw_repo=ctx.raw_repo,
        shutdown=ctx.shutdown,
    )


def _create_affiliation_extraction_workflow(ctx):
    """Lazily import stage5 affiliation workflow and wire dependencies."""
    try:
        from skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow import (
            AffiliationExtractionWorkflow,
        )
    except ModuleNotFoundError as exc:  # pragma: no cover - temporary AFF-05 shim
        raise RuntimeError(
            "Module 'affiliation_extraction' is registered but workflow implementation is missing. "
            "Implement 'AffiliationExtractionWorkflow' in "
            "'skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow'."
        ) from exc

    if ctx.llm is None:
        raise RuntimeError(
            "Module 'affiliation_extraction' requires an initialized LLM adapter "
            "(runtime.llm.enabled=true)."
        )

    storage_cfg = ctx.runtime_config.storage
    if storage_cfg.backend == "gdrive":
        gdrive_cfg = resolve_gdrive_storage_config(
            storage_cfg,
            runtime_config=ctx.runtime_config,
        )
        storage = GoogleDriveObjectStorageAdapter(
            oauth_client_secret_path=gdrive_cfg.oauth_client_secret_path,
            folder_id=gdrive_cfg.folder_id,
            token_path=gdrive_cfg.token_path,
            allow_interactive_auth=gdrive_cfg.allow_interactive_auth,
        )
    else:
        storage = LocalObjectStorageAdapter(base_dir=storage_cfg.local.root_dir)

    return AffiliationExtractionWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
        raw_repo=ctx.raw_repo,
        llm=ctx.llm,
        storage=storage,
    )


def _create_affiliation_matching_workflow(ctx):
    """Lazily import stage5 affiliation matching workflow and wire dependencies."""
    try:
        from skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_matching_flow import (
            AffiliationMatchingWorkflow,
        )
    except ModuleNotFoundError as exc:  # pragma: no cover - temporary MATCH-06 shim
        raise RuntimeError(
            "Module 'affiliation_matching' is registered but workflow implementation is missing. "
            "Implement 'AffiliationMatchingWorkflow' in "
            "'skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_matching_flow'."
        ) from exc

    return AffiliationMatchingWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
    )


def _create_citation_extraction_workflow(ctx):
    """Lazily import stage5 citation extraction workflow and wire dependencies."""
    try:
        from skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow import (
            CitationExtractionWorkflow,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Module 'citation_extraction' is registered but workflow implementation is missing. "
            "Implement 'CitationExtractionWorkflow' in "
            "'skg_pipeline.app.workflows.stage5_semantic_extraction.citation_flow'."
        ) from exc

    if ctx.llm is None:
        raise RuntimeError(
            "Module 'citation_extraction' requires an initialized LLM adapter "
            "(runtime.llm.enabled=true)."
        )

    storage_cfg = ctx.runtime_config.storage
    if storage_cfg.backend == "gdrive":
        gdrive_cfg = resolve_gdrive_storage_config(
            storage_cfg,
            runtime_config=ctx.runtime_config,
        )
        storage = GoogleDriveObjectStorageAdapter(
            oauth_client_secret_path=gdrive_cfg.oauth_client_secret_path,
            folder_id=gdrive_cfg.folder_id,
            token_path=gdrive_cfg.token_path,
            allow_interactive_auth=gdrive_cfg.allow_interactive_auth,
        )
    else:
        storage = LocalObjectStorageAdapter(base_dir=storage_cfg.local.root_dir)

    return CitationExtractionWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
        raw_repo=ctx.raw_repo,
        llm=ctx.llm,
        storage=storage,
    )


def _create_citation_matching_workflow(ctx):
    """Lazily import stage5 citation matching workflow and wire dependencies."""
    try:
        from skg_pipeline.app.workflows.stage5_semantic_extraction.citation_matching_flow import (
            CitationMatchingWorkflow,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Module 'citation_matching' is registered but workflow implementation is missing. "
            "Implement 'CitationMatchingWorkflow' in "
            "'skg_pipeline.app.workflows.stage5_semantic_extraction.citation_matching_flow'."
        ) from exc

    return CitationMatchingWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
    )


def _create_ontology_extraction_workflow(ctx):
    """Lazily import stage5 ontology extraction workflow and wire dependencies."""
    try:
        from skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow import (
            OntologyExtractionWorkflow,
        )
    except ModuleNotFoundError as exc:  # pragma: no cover - temporary ONT-13 shim
        raise RuntimeError(
            "Module 'ontology_extraction' is registered but workflow implementation is missing. "
            "Implement 'OntologyExtractionWorkflow' in "
            "'skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow'."
        ) from exc

    if ctx.llm is None:
        raise RuntimeError(
            "Module 'ontology_extraction' requires an initialized LLM adapter "
            "(runtime.llm.enabled=true)."
        )

    storage_cfg = ctx.runtime_config.storage
    if storage_cfg.backend == "gdrive":
        gdrive_cfg = resolve_gdrive_storage_config(
            storage_cfg,
            runtime_config=ctx.runtime_config,
        )
        storage = GoogleDriveObjectStorageAdapter(
            oauth_client_secret_path=gdrive_cfg.oauth_client_secret_path,
            folder_id=gdrive_cfg.folder_id,
            token_path=gdrive_cfg.token_path,
            allow_interactive_auth=gdrive_cfg.allow_interactive_auth,
        )
    else:
        storage = LocalObjectStorageAdapter(base_dir=storage_cfg.local.root_dir)

    return OntologyExtractionWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
        raw_repo=ctx.raw_repo,
        llm=ctx.llm,
        storage=storage,
        shutdown=ctx.shutdown,
    )


def _create_rdf_converter_workflow(ctx):
    """Lazily import rdf_converter workflow and wire dependencies."""
    try:
        from skg_pipeline.app.workflows.stage6_graph_export.rdf_converter_flow import (
            RdfConverterWorkflow,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Module 'rdf_converter' is registered but workflow implementation is missing. "
            "Implement 'RdfConverterWorkflow' in "
            "'skg_pipeline.app.workflows.stage6_graph_export.rdf_converter_flow'."
        ) from exc

    return RdfConverterWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
    )


def _create_graphdb_loader_workflow(ctx):
    """Lazily import graphdb_loader workflow and wire dependencies."""
    try:
        from skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow import (
            GraphdbLoaderWorkflow,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Module 'graphdb_loader' is registered but workflow implementation is missing. "
            "Implement 'GraphdbLoaderWorkflow' in "
            "'skg_pipeline.app.workflows.stage6_graph_export.graphdb_loader_flow'."
        ) from exc

    return GraphdbLoaderWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
    )


# Factory functions that instantiate workflow implementations
# Maps ModuleEnum to a callable that returns a BaseWorkflow subclass instance
MODULE_REGISTRY: dict[ModuleEnum, Callable[..., Any]] = {
    ModuleEnum.OPENREVIEW_COLLECTION: lambda ctx: OpenReviewPrimaryWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
        raw_repo=ctx.raw_repo,
        secrets_resolver=ctx.secrets_resolver,
    ),
    ModuleEnum.ARXIV_ENRICHMENT: lambda ctx: ArxivEnrichmentWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
        raw_repo=ctx.raw_repo,
        shutdown=ctx.shutdown,
    ),
    ModuleEnum.CSO_ENRICHMENT: lambda ctx: CsoEnrichmentWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
        raw_repo=ctx.raw_repo,
    ),
    ModuleEnum.QUALITY_GATE: lambda ctx: QualityGateWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
    ),
    ModuleEnum.PDF_DOWNLOAD: lambda ctx: PdfDownloadWorkflow(
        runtime_config=ctx.runtime_config,
        paper_repo=ctx.paper_repo,
        raw_repo=ctx.raw_repo,
    ),
    ModuleEnum.PDF_PARSING: _create_pdf_parsing_workflow,
    ModuleEnum.AFFILIATION_EXTRACTION: _create_affiliation_extraction_workflow,
    ModuleEnum.AFFILIATION_MATCHING: _create_affiliation_matching_workflow,
    ModuleEnum.CITATION_EXTRACTION: _create_citation_extraction_workflow,
    ModuleEnum.CITATION_MATCHING: _create_citation_matching_workflow,
    ModuleEnum.ONTOLOGY_EXTRACTION: _create_ontology_extraction_workflow,
    ModuleEnum.RDF_CONVERTER: _create_rdf_converter_workflow,
    ModuleEnum.GRAPHDB_LOADER: _create_graphdb_loader_workflow,
}


# Maps each module to the block classes it owns and can write
# Modules may write to multiple block classes (e.g., if processing creates both records and relationships)
# This mapping is used by the orchestrator to validate and enforce schema boundaries
# Reprocess invariant: workflow re-entry query for each module must NOT depend on fields
# listed in that module's rollback ownership entries below.
MODULE_BLOCK_MAP: dict[ModuleEnum, list] = {
    # Stage 1 — Primary Collection
    ModuleEnum.OPENREVIEW_COLLECTION: [
        "core",
        "source.openreview",
        "source.raw_references.openreview_collection",
        "audit",
    ],
    # Stage 2 — Secondary Collection
    ModuleEnum.ARXIV_ENRICHMENT: [
        "source.arxiv",
        "source.arxiv_match_details",
        "source.raw_references.arxiv_enrichment",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ],
    ModuleEnum.CSO_ENRICHMENT: [
        "semantics.cso_topics",
        "semantics.raw_references.cso_enrichment",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ],
    # Stage 3 — Quality Gate
    ModuleEnum.QUALITY_GATE: [
        "governance.qc_issues",
        "governance.qc_checked_at",
        "dedup_key",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ],
    # Stage 4 — Artifact Processing
    ModuleEnum.PDF_DOWNLOAD: [
        "artifacts.pdf",
        "artifacts.raw_references.pdf_download",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ],
    ModuleEnum.PDF_PARSING: [
        "artifacts.markdown",
        "artifacts.raw_references.pdf_parsing",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ],
    # Stage 5 — Semantics Extraction
    ModuleEnum.AFFILIATION_EXTRACTION: [
        "affiliations.extraction_audit",
        "affiliations.extracted_affiliations",
        "affiliations.extracted_authors",
        "affiliations.extraction_completed_at",
        "affiliations.extraction_model",
        "affiliations.raw_references.affiliation_extraction",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ],
    ModuleEnum.AFFILIATION_MATCHING: [
        "affiliations.author_affiliation_links",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ],
    ModuleEnum.CITATION_EXTRACTION: [
        "citations.bibliography",
        "citations.raw_references",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
        # "governance.state",  # owned only when terminal in run plan
    ],
    ModuleEnum.CITATION_MATCHING: [
        "citations.resolved_citations",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ],
    ModuleEnum.ONTOLOGY_EXTRACTION: [
        "semantics.entities",
        "semantics.relationships",
        "semantics.extraction_completed_at",
        "semantics.extraction_model",
        "semantics.raw_references.ontology_extraction",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ],
    # Stage 6 — Graph Export
    ModuleEnum.RDF_CONVERTER: ["audit.last_updated_at", "audit.last_updated_by_run_id"],  # hybrid — audit timestamps alongside control-plane writes
    ModuleEnum.GRAPHDB_LOADER: [],  # no data-plane blocks — filesystem → GraphDB only
}

