"""OpenReview Primary Collection Workflow.

Coordinates the retrieval, transformation, and persistence of OpenReview data.
Follows Clean Architecture: this layer acts as orchestration glue, delegating
parsing to the module layer and persistence mechanics to the repository layer.
"""

from typing import Any

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.config.secrets_resolver import SecretsResolver
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.raw_response_repository import (
    RawResponseRepository,
)
from skg_pipeline.modules.stage1_primary.openreview_collection import (
    worker as openreview_worker,
)
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType


from skg_pipeline.modules.stage1_primary.openreview_collection.config_manager import (
    OpenReviewConfigManager,
)

logger = get_logger(__name__)


class OpenReviewPrimaryWorkflow(BaseWorkflow):
    """Coordinates the retrieval, transformation, and persistence of OpenReview data.

    Roles:
    - Loads config from YAML (via ConfigManager)
    - Calls worker module to extract and map OpenReview data
    - Transforms PaperDocument objects into MongoDB-safe patch payloads
    - Persists patches and raw responses to MongoDB
    - Returns metrics to orchestrator

    Does NOT:
    - Parse OpenReview JSON (module's job)
    - Manage MongoDB $set queries (persistence layer's job)
    - Catch ConfigurationError or DB errors (orchestrator's job)
    """

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        paper_repo: PaperRepository,
        raw_repo: RawResponseRepository,
        secrets_resolver: SecretsResolver,
    ) -> None:
        """Initialize with dependency injection.

        Args:
            runtime_config: Configuration loaded from config/runtime/ YAML files
            paper_repo: MongoDB repository for papers
            raw_repo: MongoDB repository for raw API responses (DLQ)
            secrets_resolver: Secrets resolver for credential management (REQUIRED)

        Raises:
            ConfigurationError: If secrets_resolver is None or credentials missing
        """
        self.runtime_config = runtime_config
        self.config_manager = OpenReviewConfigManager(
            runtime_config, secrets_resolver=secrets_resolver
        )
        self.paper_repo = paper_repo
        self.raw_repo = raw_repo

    def _get_track_from_venue_id(self, venue_id: str, year: str, *, venue: str) -> str:
        """Infer track name from venue_id using venue_profile configuration.

        Maps venue_id (e.g., "NeurIPS.cc/2023/Conference") to its track
        (e.g., "conference" or "datasets_and_benchmarks") by searching
        venue_ids_by_year_track in the venue profile.

        Args:
            venue_id: The OpenReview venue ID string
            year: The year as string (e.g., "2023")

        Returns:
            Track name: "conference", "datasets_and_benchmarks", or "all" if not found
        """
        venue_profile = self.runtime_config.venues.get(venue)
        if not venue_profile or year not in venue_profile.venue_ids_by_year_track:
            return "all"

        tracks_by_year = venue_profile.venue_ids_by_year_track[year]
        for track_name, venue_ids in tracks_by_year.items():
            if isinstance(venue_ids, str):
                if venue_id == venue_ids:
                    return track_name
            else:
                if venue_id in venue_ids:
                    return track_name

        return "all"

    @staticmethod
    def _build_source_request(
        *,
        mode_value: str,
        venue: str,
        year: int,
        track: str,
    ) -> dict[str, str]:
        """Build OpenReview source request with explicit mode branching.

        OpenReview collection is source-driven and re-entry safe by default, so
        all supported modes currently use the same source request shape.
        """
        if mode_value in {"run", "continue", "reprocess"}:
            return {"venue": venue, "year": str(year), "track": track}
        return {"venue": venue, "year": str(year), "track": track}

    @staticmethod
    def _classify_openreview_error(
        exception: Exception,
        *,
        error_tier: str,
        attempt_count: int = 1,
        max_attempts: int = 3,
    ) -> FailureType:
        """Classify OpenReview collection errors as TRANSIENT or TERMINAL.

        Args:
            exception: The caught exception.
            error_tier: "per_paper" for mapper-level errors, "per_batch" for API/DB errors.
            attempt_count: How many times this paper/batch has been attempted across runs.
            max_attempts: TRANSIENT auto-upgrades to TERMINAL after this many attempts.

        Returns:
            FailureType.TRANSIENT or FailureType.TERMINAL.
        """
        exc_name = exception.__class__.__name__

        # Always TERMINAL (deterministic, will never succeed on retry)
        terminal_patterns = [
            "ValidationError",
            "ConfigurationError",
            "MissingRequiredSecretsError",
            "FatalConfigError",
            "AttributeError",
            "JsonPathParserError",
            "TypeError",
            "ValueError",
        ]
        for pattern in terminal_patterns:
            if pattern in exc_name:
                return FailureType.TERMINAL

        # Per-batch TRANSIENT (temporary network/infra issues)
        if error_tier == "per_batch":
            transient_batch = [
                "Timeout",
                "RequestException",
                "ConnectionFailure",
                "PyMongoError",
                "BulkWriteError",
                "NotPrimaryError",
                "ExecutionTimeout",
            ]
            for pattern in transient_batch:
                if pattern in exc_name:
                    if attempt_count >= max_attempts:
                        return FailureType.TERMINAL
                    return FailureType.TRANSIENT

        # Per-paper unknown exceptions are TERMINAL (deterministic data issue)
        if error_tier == "per_paper":
            return FailureType.TERMINAL

        # Fallback: unknown error after max attempts → TERMINAL
        if attempt_count >= max_attempts:
            return FailureType.TERMINAL
        return FailureType.TRANSIENT

    def execute(
        self,
        job_id: str | None,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        """Main entry point. Execute 3-phase workflow: config → batch processing → metrics.

        Supports multi-year collection via config["years"] or single-year via config["year"].

        Args:
            job_id: Job tracking ID (for job document)
            run_id: Run tracking ID (for audit trail)
            config: Configuration dict with keys:
                - "venue": str — Venue name (e.g., "neurips")
                - "year" or "years": int or list[int] — Year(s) to collect
                - "track": str (optional) — Track name (e.g., "all", "conference").
                  Defaults to "all".

        Returns:
            Dictionary with keys:
            - "processed_count": int (successfully upserted papers across all years)
            - "failed_count": int (papers that failed in module and went to DLQ)
            - "message": str (human-readable summary)

        Raises:
            ValueError: If job_id is not provided
            ValueError: If config missing "venue" or neither "year" nor "years"
            ConfigurationError: If venue/year/track not found, or SecretsResolver not provided
            MissingRequiredSecretsError: If OpenReview credentials missing (OPENREVIEW_USERNAME,
            OPENREVIEW_PASSWORD env vars)
            MongoDB exceptions: On write errors (propagates to orchestrator)
        """
        if not job_id:
            raise ValueError("job_id is required for openreview_collection workflow")
        mode = resolve_execution_mode(config)
        logger.info(
            "OpenReview collection workflow started.",
            extra=build_event_extra(
                event="stage1_openreview_collection_started",
                status="started",
                execution_mode=mode.value,
                mode_policy="source_driven_reentry_safe",
            ),
        )

        # Phase 0: Config Unpacking
        venue = config["venue"]
        track = config.get("track", "all")
        limit = config.get(
            "limit", None
        )  # Optional limit for testing (None = fetch all)
        if "years" in config:
            years = [int(y) for y in config["years"]]
        elif "year" in config:
            years = [int(config["year"])]
        else:
            from skg_pipeline.app.orchestrators.error_taxonomy import FatalConfigError

            raise FatalConfigError(
                error_code="CONFIG_INVALID",
                message="openreview_collection config must provide 'year' or 'years'.",
            )

        # Phase 2: Batch Processing Loop (accumulated across all years)
        processed_count = 0
        failed_count = 0

        try:
            with scoped_log_context(
                pipeline_run_id=run_id,
                job_id=job_id,
                stage="stage1_primary",
                module_name="openreview_collection",
                execution_mode=mode.value,
            ):
                for year in years:
                    with scoped_log_context(year=year, venue=venue, track=track):
                        logger.info(
                            "Resolving OpenReview config.",
                            extra=build_event_extra(
                                event="stage1_openreview_config_resolve_started",
                                status="started",
                            ),
                        )
                        source_request = self._build_source_request(
                            mode_value=mode.value,
                            venue=venue,
                            year=year,
                            track=track,
                        )
                        resolved_config = self.config_manager.resolve_config(source_request)
                        logger.info(
                            "OpenReview config resolved.",
                            extra=build_event_extra(
                                event="stage1_openreview_config_resolve_completed",
                                status="completed",
                                target_venue_count=len(resolved_config.target_venue_ids),
                            ),
                        )

                    for venue_id in resolved_config.target_venue_ids:
                        logger.info(
                            "Processing OpenReview venue.",
                            extra=build_event_extra(
                                event="stage1_openreview_venue_started",
                                status="started",
                                venue_id=venue_id,
                            ),
                        )

                        # Infer track from venue_id using venue profile configuration
                        # (e.g., "NeurIPS.cc/2023/Conference" → "conference")
                        inferred_track = self._get_track_from_venue_id(venue_id, str(year), venue=venue)

                        # Build venue context with correct keys for downstream mapping
                        venue_context = {
                            "name": venue,
                            "year": int(year),
                            "type": resolved_config.venue_type,
                            "track": inferred_track,
                        }

                        # Call worker generator
                        for batch_index, batch in enumerate(
                            openreview_worker.process_venue(
                                venue_id=venue_id,
                                api_version=resolved_config.api_version,
                                fetch_forum_notes=True,
                                mapping_rules=resolved_config.mapping_rules,
                                venue_context=venue_context,
                                job_id=job_id,
                                run_id=run_id,
                                api_username=resolved_config.api_username,
                                api_password=resolved_config.api_password,
                                runtime_config=self.runtime_config,
                                limit=limit,
                            ),
                            start=1,
                        ):
                            # Step 1: Insert raw responses first (DLQ + audit)
                            raw_responses = batch["raw_responses"]
                            domain_data = batch["domain_data"]
                            logger.info(
                                "Persisting OpenReview batch.",
                                extra=build_event_extra(
                                    event="stage1_openreview_batch_persist_started",
                                    status="started",
                                    venue_id=venue_id,
                                    batch_index=batch_index,
                                    raw_response_count=len(raw_responses),
                                    domain_data_count=len(domain_data),
                                ),
                            )
                            self.raw_repo.insert_responses(raw_responses)

                            # Step 2: Pack domain data (slice Stage 1 blocks only)
                            patches = self._pack_patches(domain_data)

                            # Step 2a: In continue mode, skip papers already completed
                            if patches and mode == ExecutionMode.CONTINUE:
                                paper_ids_to_check = [
                                    p["paper_id"] for p in patches
                                ]
                                cursor = self.paper_repo.find_projections(
                                    {
                                        "paper_id": {"$in": paper_ids_to_check},
                                        "governance.module_completion.openreview_collection": True,
                                    },
                                    fields=["paper_id"],
                                )
                                completed_ids = {
                                    doc["paper_id"] for doc in cursor
                                }
                                if completed_ids:
                                    for pid in completed_ids:
                                        logger.info(
                                            "OpenReview paper skipped (already completed).",
                                            extra=build_event_extra(
                                                event="stage1_openreview_paper_skipped",
                                                status="skipped",
                                                paper_id=pid,
                                                reason="already_completed",
                                            ),
                                        )
                                    patches = [
                                        p
                                        for p in patches
                                        if p["paper_id"] not in completed_ids
                                    ]

                            # Step 2b: Add PESSM control-plane fields to patches.
                            # Successfully mapped papers → module_completion = True.
                            # Failed papers (raw_responses with is_success=False)
                            # have no corresponding PaperDocument in domain_data,
                            # so module_failures CANNOT be written (no paper_id to
                            # address in MongoDB). They are already in the DLQ
                            # (raw_responses collection) for operator review.
                            if patches:
                                for patch in patches:
                                    patch["blocks"][
                                        "governance.module_completion.openreview_collection"
                                    ] = True
                                    logger.info(
                                        "Paper completed for OpenReview collection.",
                                        extra=build_event_extra(
                                            event="stage1_openreview_paper_completed",
                                            status="completed",
                                            paper_id=patch["paper_id"],
                                            module_completion=True,
                                        ),
                                    )

                            # Step 3: Write patches atomically
                            if patches:
                                self.paper_repo.bulk_patch_blocks(
                                    patches, upsert_core=True
                                )

                            # Step 4: Count papers (total mapped from API, including filtered ones)
                            processed_count += len(domain_data)

                            # Step 5: Count failures in raw responses
                            batch_failures = sum(
                                1 for r in raw_responses if not r.is_success
                            )
                            failed_count += batch_failures

                            # Log per-paper failures for observability
                            for raw_resp in raw_responses:
                                if not raw_resp.is_success:
                                    # Use the classification function to determine error type
                                    # Per-paper mapping failures are TERMINAL (deterministic data issues)
                                    error_type = self._classify_openreview_error(
                                        ValueError(
                                            raw_resp.error_details or "Unknown error"
                                        ),
                                        error_tier="per_paper",
                                        attempt_count=1,
                                        max_attempts=3,
                                    )
                                    # Infer error_code from error_details
                                    error_details = raw_resp.error_details or ""
                                    if "Pydantic Validation Error" in error_details:
                                        error_code = "MAPPING_VALIDATION_FAILED"
                                    elif "RawResponseDocument construction failed" in error_details:
                                        error_code = "MAPPING_RAW_DOC_INVALID"
                                    elif "Unexpected Error" in error_details:
                                        error_code = "MAPPING_UNEXPECTED_ERROR"
                                    else:
                                        error_code = "MAPPING_UNEXPECTED_ERROR"

                                    logger.info(
                                        "OpenReview paper failed during collection.",
                                        extra=build_event_extra(
                                            event="stage1_openreview_paper_failed",
                                            status="failed",
                                            paper_id=raw_resp.response_id,
                                            error_type=error_type.value,
                                            error_code=error_code,
                                            error_message=raw_resp.error_details
                                            or "Unknown error",
                                        ),
                                    )

                            logger.info(
                                "OpenReview batch persisted.",
                                extra=build_event_extra(
                                    event="stage1_openreview_batch_persist_completed",
                                    status="completed",
                                    venue_id=venue_id,
                                    batch_index=batch_index,
                                    processed_count=len(domain_data),
                                    failed_count=batch_failures,
                                ),
                            )

                        logger.info(
                            "OpenReview venue completed.",
                            extra=build_event_extra(
                                event="stage1_openreview_venue_completed",
                                status="completed",
                                venue_id=venue_id,
                            ),
                        )
        except Exception as exc:
            logger.error(
                "OpenReview collection workflow failed.",
                extra=build_event_extra(
                    event="stage1_openreview_collection_failed",
                    status="failed",
                    error_class=exc.__class__.__name__,
                    error_message=str(exc),
                ),
            )
            raise

        # Phase 3: Return Metrics
        year_count = len(years)
        message = (
            f"Completed {year_count} year(s), "
            f"{processed_count} papers upserted, {failed_count} failed"
        )
        logger.info(
            "OpenReview collection workflow completed.",
            extra=build_event_extra(
                event="stage1_openreview_collection_completed",
                status="completed",
                year_count=year_count,
                processed_count=processed_count,
                failed_count=failed_count,
                summary_message=message,
            ),
        )

        return {
            "processed_count": processed_count,
            "failed_count": failed_count,
            "message": message,
        }

    def _pack_patches(self, domain_data: list[Any]) -> list[dict[str, Any]]:
        """Transform PaperDocument list into MongoDB patch payloads.

        CRITICAL: Workflow is responsible for slicing out ONLY Stage 1 blocks:
        - "core": CoreMetadataBlock
        - "source.openreview": OpenReviewData from SourceDataBlock
        - "source.raw_references": FK map to RawResponseDocument IDs
        - "audit": AuditTrailBlock
        - "governance.state": Individual governance field write
            (NOT the full governance block — this avoids MongoDB $set key collision
            with PESSM control-plane fields like module_completion)

        This ensures downstream blocks (e.g., source.arxiv from Stage 2) are
        never accidentally overwritten.

        Args:
            domain_data: List of PaperDocument objects from batch

        Returns:
            List of patch dicts with structure:
            [
                {
                    "paper_id": str,
                    "blocks": {
                        "core": CoreMetadataBlock,
                        "source.openreview": OpenReviewData,
                        "audit": AuditTrailBlock,
                    }
                },
                ...
            ]
        """
        patches = []
        for paper in domain_data:
            patch = {
                "paper_id": paper.paper_id,
                "blocks": {
                    "core": paper.core,
                    "source.openreview": paper.source.openreview,
                    "source.raw_references": paper.source.raw_references,
                    "audit": paper.audit,
                    # Governance field written individually (not full block).
                    # Avoids MongoDB $set key collision with PESSM control-plane
                    # fields (module_completion.*, module_failures.*) that are
                    # added separately in the per-batch loop.
                    "governance.state": paper.governance.state.value,
                },
            }
            patches.append(patch)
        return patches
