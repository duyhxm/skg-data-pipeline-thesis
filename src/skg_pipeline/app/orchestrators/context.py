"""WorkflowContext: Orchestrator dependency injection container."""

from __future__ import annotations

from dataclasses import dataclass

from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.config.secrets_resolver import SecretsResolver
from skg_pipeline.infrastructure.base_clients.llm import LlmPort
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.pipeline_job_repository import (
    PipelineJobRepository,
)
from skg_pipeline.infrastructure.persistence.raw_response_repository import (
    RawResponseRepository,
)


@dataclass(frozen=True)
class WorkflowContext:
    """Orchestrator's dependency injection container.

    Holds all initialized infrastructure dependencies required by the pipeline engine
    and workflow modules. Frozen to ensure immutability — all operations are read-only.

    This dataclass is instantiated once by PipelineBootstrapper and passed to the
    PipelineEngine and all workflow modules. When a new shared service is added
    (e.g., storage_adapter, llm_client), it is added here — no other component
    signatures change.

    Fields:
        runtime_config: Validated runtime configuration (settings, MongoDB, storage, APIs).
        secrets_resolver: Secrets resolver for environment-based credential lookup.
        paper_repo: MongoDB repository for Paper documents.
        raw_repo: MongoDB repository for RawResponse documents.
        job_repo: MongoDB repository for PipelineJob documents.
        llm: LLM port for entity extraction and linking.
        shutdown: Shutdown coordinator for cooperative shutdown.
    """

    runtime_config: RuntimeConfig
    secrets_resolver: SecretsResolver
    paper_repo: PaperRepository
    raw_repo: RawResponseRepository
    job_repo: PipelineJobRepository
    llm: LlmPort | None = None
    shutdown: ShutdownCoordinator | None = None
