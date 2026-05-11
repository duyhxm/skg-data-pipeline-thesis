"""PipelineBootstrapper: Dependency injection and infrastructure setup.

Orchestrator bootstrapper that handles:
1. Loading and validating runtime configuration
2. Building and validating secrets resolver
3. Establishing MongoDB connectivity
4. Initializing repositories and creating indexes
5. Returning a fully initialized WorkflowContext
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

from skg_pipeline.app.orchestrators.context import WorkflowContext
from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.app.orchestrators.error_taxonomy import (
    FatalConfigError,
    FatalInfrastructureError,
)
from skg_pipeline.config import load_runtime_config
from skg_pipeline.config.secrets_resolver import build_secrets_resolver
from skg_pipeline.contracts.models.enums import ModuleEnum
from skg_pipeline.infrastructure.base_clients.llm import (
    LlmConfigError,
    LlmConnectionError,
    create_llm_adapter,
)
from skg_pipeline.infrastructure.persistence.mongo_client import MongoClientFactory
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.pipeline_job_repository import (
    PipelineJobRepository,
)
from skg_pipeline.infrastructure.persistence.raw_response_repository import (
    RawResponseRepository,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# I7: Rollback-Query Compatibility
# ---------------------------------------------------------------------------

# Registry for custom reprocess query fields.
# When a module needs a custom reprocess query filter (beyond the default
# job_id-based filter), register its query fields here.
# I7 invariant: query_fields ∩ MODULE_BLOCK_MAP[module] == ∅
MODULE_QUERY_FIELDS: dict[ModuleEnum, set[str]] = {}


def validate_i7_invariant(
    *,
    module_block_map: dict[ModuleEnum, list] | None = None,
    module_query_fields: dict[ModuleEnum, set[str]] | None = None,
) -> None:
    """Validate I7: Rollback-Query Compatibility for all registered modules.

    For each module in *module_block_map*, ensure its reprocess query filter
    fields (from *module_query_fields*) are disjoint from its rollback targets.
    This prevents self-invalidation deadlocks where rolling back a module unsets
    fields that its own reprocess query depends on.

    Currently, all modules use the default ``job_id``-based reprocess filter
    which is disjoint from all MODULE_BLOCK_MAP entries. I7 trivially passes
    for all currently registered modules.

    When a module registers custom reprocess query fields in
    ``MODULE_QUERY_FIELDS``, this validation will catch I7 violations at
    startup with a clear error message.

    Args:
        module_block_map: Override for MODULE_BLOCK_MAP (for testing).
            Defaults to importing the real registry.
        module_query_fields: Override for MODULE_QUERY_FIELDS (for testing).
            Defaults to the module-level ``MODULE_QUERY_FIELDS`` dict.

    Raises:
        FatalConfigError: If a module's reprocess query references its own
            rollback targets.
    """
    if module_block_map is None:
        from skg_pipeline.app.orchestrators.module_registry import (
            MODULE_BLOCK_MAP as _BLOCK_MAP,
        )

        module_block_map = _BLOCK_MAP
    if module_query_fields is None:
        module_query_fields = MODULE_QUERY_FIELDS

    # I7: query_fields ∩ rollback_targets == ∅
    for module, block_names in module_block_map.items():
        query_fields = module_query_fields.get(module, set())
        rollback_targets = set(block_names)

        intersection = query_fields & rollback_targets
        if intersection:
            raise FatalConfigError(
                error_code="I7_INVARIANT_VIOLATION",
                message=(
                    f"Module {module.value} violates I7 (Rollback-Query "
                    f"Compatibility): reprocess query references fields "
                    f"{intersection} which are in the module's own "
                    f"MODULE_BLOCK_MAP rollback set. Rollback would unset "
                    f"these fields, causing the re-entry query to return "
                    f"zero papers."
                ),
            )


class PipelineBootstrapper:
    """Bootstrapper for orchestrator dependencies.

    Singleton pattern with a static bootstrap() method that loads configuration,
    resolves secrets, connects to MongoDB, initializes repositories, and returns
    a fully populated WorkflowContext.
    """

    @staticmethod
    def bootstrap(
        config_path: Union[str, Path],
        shutdown: ShutdownCoordinator | None = None,
    ) -> WorkflowContext:
        """Bootstrap orchestrator dependencies from config.

        Orchestration sequence:
        1. Load RuntimeConfig from YAML files at config_path
        2. Build SecretsResolver for environment-based credential lookup
        3. Establish MongoDB connectivity and verify with ping
        4. Initialize repositories (PaperRepository, RawResponseRepository, PipelineJobRepository)
        5. Call setup_indexes() on each repository (idempotent)
        6. Return initialized WorkflowContext

        Args:
            config_path: Root directory or path to config YAML files (typically 'config')
            shutdown: Optional cooperative shutdown coordinator (CLI installs signal handlers).

        Returns:
            WorkflowContext: Fully initialized dependency injection container

        Raises:
            FatalConfigError: If configuration is invalid or incomplete
            FatalInfrastructureError: If MongoDB is unreachable or repositories
                cannot be initialized
        """
        # I7: Validate rollback-query compatibility (static code check)
        # Runs before infrastructure setup — fail-fast on invariant violation.
        logger.info("Validating I7 invariant (rollback-query compatibility)")
        try:
            validate_i7_invariant()
            logger.info("I7 invariant validation passed for all registered modules")
        except FatalConfigError:
            raise
        except Exception as e:
            raise FatalConfigError(
                error_code="I7_VALIDATION_FAILED",
                message=f"I7 validation failed unexpectedly: {e}",
            ) from e

        # Step 1: Load RuntimeConfig
        logger.info(f"Loading runtime configuration from {config_path}")
        try:
            runtime_config = load_runtime_config(config_path)
            logger.info(
                f"Runtime configuration loaded: environment={runtime_config.settings.environment}"
            )
        except Exception as e:
            raise FatalConfigError(
                error_code="CONFIG_LOAD_FAILED",
                message=f"Failed to load runtime configuration: {str(e)}",
            ) from e

        # Step 2: Build SecretsResolver
        logger.info("Building secrets resolver")
        try:
            secrets_resolver = build_secrets_resolver(runtime_config=runtime_config)
            logger.info("Secrets resolver built successfully")
        except Exception as e:
            raise FatalConfigError(
                error_code="SECRETS_BUILD_FAILED",
                message=f"Failed to build secrets resolver: {str(e)}",
            ) from e

        # Step 3: Build MongoClientFactory and establish connection
        logger.info("Establishing MongoDB connectivity")
        try:
            factory = MongoClientFactory(
                runtime_config=runtime_config,
                secrets_resolver=secrets_resolver,
            )
            db = factory.get_database()
            # Verify connectivity with ping
            db.command("ping")
            logger.info(
                f"MongoDB connected to database '{runtime_config.mongodb.database}'"
            )
        except Exception as e:
            raise FatalInfrastructureError(
                error_code="MONGODB_UNREACHABLE",
                message=f"MongoDB connectivity failed: {str(e)}",
            ) from e

        # Step 4: Initialize repositories
        logger.info("Initializing repositories")
        try:
            # Get collection names from runtime_config
            papers_collection_name = runtime_config.mongodb.papers_collection
            raw_responses_collection_name = (
                runtime_config.mongodb.raw_responses_collection
            )
            pipeline_jobs_collection_name = runtime_config.mongodb.pipeline_jobs_collection

            logger.debug(
                f"Using collection names: papers={papers_collection_name}, "
                f"raw_responses={raw_responses_collection_name}, "
                f"pipeline_jobs={pipeline_jobs_collection_name}"
            )

            # Instantiate repositories with collection handles
            paper_repo = PaperRepository(db[papers_collection_name])
            raw_repo = RawResponseRepository(db[raw_responses_collection_name])
            job_repo = PipelineJobRepository(db[pipeline_jobs_collection_name])

            logger.debug("Repositories instantiated")
        except Exception as e:
            raise FatalInfrastructureError(
                error_code="REPO_INIT_FAILED",
                message=f"Failed to initialize repositories: {str(e)}",
            ) from e

        # Step 5: Setup indexes (idempotent operation)
        logger.info("Setting up MongoDB indexes")
        try:
            paper_repo.setup_indexes()
            raw_repo.setup_indexes()
            job_repo.setup_indexes()
            logger.info("All repository indexes created/verified")
        except Exception as e:
            raise FatalInfrastructureError(
                error_code="INDEX_SETUP_FAILED",
                message=f"Failed to setup repository indexes: {str(e)}",
            ) from e

        # Step 6: Initialize optional LLM adapter
        if runtime_config.llm.enabled:
            logger.info("Initializing LLM adapter")
            try:
                llm_adapter = create_llm_adapter(runtime_config)
            except (LlmConfigError, LlmConnectionError) as e:
                raise FatalInfrastructureError(
                    error_code="LLM_INIT_FAILED",
                    message=f"Failed to initialize LLM adapter: {str(e)}",
                ) from e
        else:
            llm_adapter = None
            logger.info("LLM service disabled, skipping adapter initialization")

        # Step 7: Create and return WorkflowContext
        logger.info("Bootstrapper complete, returning WorkflowContext")
        context = WorkflowContext(
            runtime_config=runtime_config,
            secrets_resolver=secrets_resolver,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            job_repo=job_repo,
            llm=llm_adapter,
            shutdown=shutdown,
        )
        return context
