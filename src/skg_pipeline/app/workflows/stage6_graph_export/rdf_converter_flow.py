"""Stage 6 RDF Converter workflow orchestration.

Produces a single ABox-only Turtle-Star file (.ttls) plus manifest.json.
No data-plane blocks are written to PaperDocument — only control-plane
fields (module_completion, module_failures) via bulk write after
successful serialization.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

import pymongo
from pydantic import BaseModel

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger, scoped_log_context
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository

logger = get_logger(__name__)


# Projection fields loaded from MongoDB per Design Spec §0.4
PROJECTION_FIELDS = [
    "paper_id",
    "governance.module_completion",
    "governance.module_failures",
    "core.title",
    "core.abstract",
    "core.publication_year",
    "core.venue",
    "core.authors",
    "core.primary_source",
    "core.keywords",
    "source.openreview",
    "source.arxiv",
    "affiliations.extracted_affiliations",
    "affiliations.author_affiliation_links",
    "semantics.cso_topics",
    "semantics.entities",
    "semantics.relationships",
    "citations.resolved_citations",
]


class RdfConverterWorkflow(BaseWorkflow):
    """Stage 6 RDF conversion: projection cursor -> mapper chain -> .ttls + manifest."""

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        paper_repo: PaperRepository,
    ) -> None:
        self.runtime_config = runtime_config
        self.paper_repo = paper_repo

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_config_defaults(
        defaults: Mapping[str, Any],
        overrides: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Deep-merge two configuration mappings with overrides taking precedence."""
        merged: dict[str, Any] = dict(defaults)
        for key, value in overrides.items():
            base_value = merged.get(key)
            if isinstance(base_value, Mapping) and isinstance(value, Mapping):
                merged[key] = RdfConverterWorkflow._merge_config_defaults(base_value, value)
                continue
            merged[key] = value
        return merged

    @staticmethod
    def _materialize_stage_defaults(stage_payload: Any) -> dict[str, Any]:
        """Convert a Pydantic stage config or plain Mapping to a flat dict."""
        if isinstance(stage_payload, BaseModel):
            return stage_payload.model_dump(exclude_none=True)
        model_dump = getattr(stage_payload, "model_dump", None)
        if callable(model_dump):
            dumped = model_dump(exclude_none=True)
            if isinstance(dumped, Mapping):
                return dict(dumped)
        if isinstance(stage_payload, Mapping):
            return dict(stage_payload)
        return {}

    # ------------------------------------------------------------------
    # Query filter
    # ------------------------------------------------------------------

    @staticmethod
    def _build_query_filter(
        *,
        job_id: str | None,
        execution_mode: ExecutionMode,
    ) -> dict[str, Any]:
        """Build a mode-aware MongoDB query filter for paper selection.

        ``run`` / ``continue`` modes exclude already-processed and TERMINAL-failed
        papers using control-plane predicates.

        ``reprocess`` mode returns all job papers (engine has already reset
        control-plane fields).

        Args:
            job_id: Job identifier to scope the query.
            execution_mode: The resolved execution mode.

        Returns:
            A MongoDB-compatible query filter dict.

        Raises:
            ValueError: If an unrecognized execution mode is provided.
        """
        base: dict[str, Any] = {}
        if job_id:
            base["audit.job_id"] = job_id

        if execution_mode in (ExecutionMode.RUN, ExecutionMode.CONTINUE):
            return {
                **base,
                "governance.module_completion.rdf_converter": {"$ne": True},
                "governance.module_failures.rdf_converter.error_type": {
                    "$ne": "TERMINAL",
                },
            }

        if execution_mode == ExecutionMode.REPROCESS:
            # Engine already reset control-plane for scoped papers
            return dict(base)

        raise ValueError(f"Unknown execution mode: {execution_mode}")

    # ------------------------------------------------------------------
    # Error classification
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_error(
        exc: Exception,
        *,
        paper_id: str,
        existing_failure: dict | None = None,
    ) -> tuple[str, str, int]:
        """Classify a per-paper exception.

        rdf_converter has only TERMINAL errors — no network calls, no
        retryable scenarios. Per-paper failures are deterministic.

        Args:
            exc: The exception to classify.
            paper_id: Paper identifier (for logging context).
            existing_failure: Always ``None`` for this module (no retry loop).
                Kept for interface compatibility.

        Returns:
            Tuple of (error_type, error_code, attempt_count).
        """
        current_attempt = (
            (existing_failure.get("attempt_count", 0) + 1)
            if existing_failure
            else 1
        )

        if isinstance(exc, (KeyError, TypeError, AttributeError)):
            return (FailureType.TERMINAL, "RCONV_DATA_CORRUPT", current_attempt)

        if isinstance(exc, MemoryError):
            return (FailureType.TERMINAL, "RCONV_OOM", current_attempt)

        return (FailureType.TERMINAL, "RCONV_INTERNAL", current_attempt)

    # ------------------------------------------------------------------
    # Control-plane helper
    # ------------------------------------------------------------------

    @staticmethod
    def _patch_control_plane(
        *,
        paper_repo: PaperRepository,
        job_id: str,
        run_id: str,
        paper_ids: list[str],
        patches: dict[str, Any],
    ) -> None:
        """Bulk-write control-plane + audit fields for a set of papers.

        ``audit.last_updated_at`` and ``audit.last_updated_by_run_id`` are
        automatically included alongside every control-plane write.

        Args:
            paper_repo: PaperRepository instance.
            job_id: Job identifier.
            run_id: Run identifier — used for audit traceability.
            paper_ids: List of paper IDs to patch.
            patches: Dict of field -> value patches (dot-notation keys supported).
        """
        if not paper_ids:
            return
        patches.setdefault("audit.last_updated_at", datetime.utcnow())
        patches.setdefault("audit.last_updated_by_run_id", run_id)
        # Build patches list in the format expected by PaperRepository.bulk_patch_blocks
        bulk_patches = [
            {"paper_id": pid, "blocks": dict(patches)}
            for pid in paper_ids
        ]
        paper_repo.bulk_patch_blocks(patches=bulk_patches)

    # ------------------------------------------------------------------
    # Mapper factory
    # ------------------------------------------------------------------

    def _create_mappers(self) -> list[Any]:
        """Create the ordered list of mapper instances."""
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.core_mapper import (
            CoreMapper,
        )
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.source_mapper import (
            SourceMapper,
        )
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.affiliations_mapper import (  # noqa: E501
            AffiliationsMapper,
        )
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.semantics_mapper import (  # noqa: E501
            SemanticsMapper,
        )
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.citations_mapper import (  # noqa: E501
            CitationsMapper,
        )

        return [
            CoreMapper(),
            SourceMapper(),
            AffiliationsMapper(),
            SemanticsMapper(),
            CitationsMapper(),
        ]

    # ------------------------------------------------------------------
    # Core execution
    # ------------------------------------------------------------------

    def execute(
        self,
        job_id: str | None,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        """Run the full RDF converter pipeline.

        Args:
            job_id: Job identifier for audit scoping.
            run_id: Unique identifier for this pipeline run instance.
            config: Per-module configuration overrides.

        Returns:
            Result dict with ``processed_count``, ``failed_count``,
            ``quads_total``, ``quoted_triples_total``,
            ``predicate_invalid_count``, ``output_path``, ``message``.
        """
        # -- 1. Resolve configuration ----------------------------------

        runtime_defaults = self._materialize_stage_defaults(
            self.runtime_config.stages.export.rdf_converter,
        )
        effective_config = self._merge_config_defaults(runtime_defaults, config or {})

        mode = resolve_execution_mode(effective_config)

        # Resolve venue from config (routed from pipeline-level config)
        venue = effective_config.get("venue", "neurips")

        batch_size = int(effective_config.get("batch_size", 200))
        output_cfg = effective_config.get("output", {}) or {}
        output_dir = str(output_cfg.get("output_dir", "data/pipeline"))
        job_id_str = str(job_id or "unknown")

        # -- 1b. Enabled short-circuit -----------------------------

        if not effective_config.get("enabled", False):
            logger.info(
                "rdf_converter skipped -- disabled by config.",
                extra=build_event_extra(
                    event="stage6_rdf_converter_workflow_skipped",
                    status="skipped",
                    reason="disabled_by_config",
                    execution_mode=mode.value,
                ),
            )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": "rdf_converter skipped -- disabled by config",
            }

        # -- 1c. Workflow started event ---------------------------

        module_context = {
            "pipeline_run_id": run_id,
            "stage": "graph_export",
            "module_name": "rdf_converter",
            "job_id": job_id_str,
        }

        with scoped_log_context(**module_context):
            logger.info(
                "RDF converter workflow started.",
                extra=build_event_extra(
                    event="stage6_rdf_converter_workflow_started",
                    status="started",
                    execution_mode=mode.value,
                    batch_size=batch_size,
                ),
            )

        # -- 2. Load paper projections --------------------------------

        query_filter = self._build_query_filter(job_id=job_id, execution_mode=mode)

        try:
            projections = list(
                self.paper_repo.find_projections(
                    query_filter=query_filter,
                    fields=PROJECTION_FIELDS,
                    batch_size=batch_size,
                )
            )
        except pymongo.errors.ConnectionFailure:
            logger.error(
                "MongoDB connection failure during projection load.",
                extra=build_event_extra(
                    event="stage6_rdf_converter_workflow_failed",
                    status="failed",
                    reason="mongo_connection_lost",
                ),
            )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": "MongoDB connection lost during projection load",
            }

        papers_total = len(projections)

        # -- 2b. Empty corpus ------------------------------------

        if papers_total == 0:
            return self._handle_empty_corpus(
                output_dir=output_dir,
                job_id_str=job_id_str,
                run_id=run_id,
                mode=mode,
                output_cfg=output_cfg,
            )

        # -- 3. Initialize infrastructure -----------------------------

        from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import (
            Namespaces,
        )
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.iri_factory import (
            IriFactory,
        )
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base import (
            MapperContext,
        )
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.worker import (
            RdfConverterWorker,
        )
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.serializer import (
            Serializer,
        )
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder import (
            open_store,
        )

        ns = Namespaces.from_config(output_cfg)
        base_iri = output_cfg.get("base_iri_resource", ns.skgr)
        iri_factory = IriFactory(base_iri=base_iri, namespaces=ns)

        mapper_context = MapperContext(
            config=effective_config,
            iri_factory=iri_factory,
            namespaces=ns,
            logger=logger,
            venue=venue,
        )

        mappers = self._create_mappers()
        worker = RdfConverterWorker(
            mappers=mappers,
            context=mapper_context,
            logger=logger,
        )

        serializer = Serializer(
            output_dir=output_dir,
            job_id=job_id_str,
            namespaces=ns,
        )

        # -- 4. Process papers ----------------------------------------

        success_paper_ids: list[str] = []
        failed_papers: list[dict[str, Any]] = []
        total_quads = 0
        total_quoted = 0
        total_predicate_invalid = 0
        store_backend = str(effective_config.get("store_backend", "disk"))

        # Try to access shutdown coordinator
        shutdown = getattr(self, "_shutdown", None)

        with open_store(backend=store_backend, job_id=job_id_str) as store:
            for paper_index, paper_proj in enumerate(projections):
                paper_id = paper_proj.get("paper_id", "unknown")

                # -- 4a. Check shutdown signal --------------------
                if (
                    shutdown is not None
                    and hasattr(shutdown, "is_shutdown_requested")
                    and shutdown.is_shutdown_requested()
                ):
                    logger.warning(
                        "Shutdown requested -- aborting RDF conversion batch.",
                        extra=build_event_extra(
                            event="stage6_rdf_converter_workflow_shutdown_interrupted",
                            status="interrupted",
                            paper_index=paper_index,
                            papers_total=papers_total,
                            processed_count=len(success_paper_ids),
                            failed_count=len(failed_papers),
                        ),
                    )
                    # Atomic batch abort: discard store, no serialize, no writes
                    return {
                        "processed_count": len(success_paper_ids),
                        "failed_count": len(failed_papers),
                        "quads_total": total_quads,
                        "quoted_triples_total": total_quoted,
                        "predicate_invalid_count": total_predicate_invalid,
                        "message": "shutdown interrupted -- batch aborted",
                    }

                # -- 4b. Process paper ---------------------------
                with scoped_log_context(paper_id=paper_id):
                    logger.debug(
                        "Processing paper %d/%d: %s",
                        paper_index + 1,
                        papers_total,
                        paper_id,
                        extra=build_event_extra(
                            event="stage6_rdf_converter_paper_started",
                            status="started",
                            paper_index=paper_index,
                            papers_total=papers_total,
                        ),
                    )

                    try:
                        worker_result = worker.process_paper(paper_proj, store)

                        if worker_result.success:
                            success_paper_ids.append(paper_id)
                            total_quads += worker_result.total_quads
                            total_quoted += worker_result.total_quoted
                            total_predicate_invalid += worker_result.predicate_invalid_count

                            logger.debug(
                                "Paper %s processed successfully.",
                                paper_id,
                                extra=build_event_extra(
                                    event="stage6_rdf_converter_paper_completed",
                                    status="completed",
                                    quads=worker_result.total_quads,
                                    quoted=worker_result.total_quoted,
                                    failed_mappers=worker_result.failed_mappers,
                                ),
                            )
                        else:
                            # Worker returned success=False (should not happen
                            # with current implementation, but handle defensively)
                            error_type, error_code, attempt_count = self._classify_error(
                                Exception(worker_result.error or "Unknown error"),
                                paper_id=paper_id,
                            )
                            failed_papers.append({
                                "paper_id": paper_id,
                                "error_type": error_type,
                                "error_code": error_code,
                                "message": worker_result.error or "Unknown error",
                                "attempt_count": attempt_count,
                            })
                            logger.warning(
                                "Paper %s failed: %s",
                                paper_id,
                                worker_result.error,
                                extra=build_event_extra(
                                    event="stage6_rdf_converter_paper_failed",
                                    status="failed",
                                    error_class=error_type,
                                    error_code=error_code,
                                ),
                            )

                    except Exception as exc:
                        # Worker crash = TERMINAL paper
                        error_type, error_code, attempt_count = self._classify_error(
                            exc,
                            paper_id=paper_id,
                        )
                        failed_papers.append({
                            "paper_id": paper_id,
                            "error_type": error_type,
                            "error_code": error_code,
                            "message": str(exc),
                            "attempt_count": attempt_count,
                        })
                        logger.warning(
                            "Paper %s crashed worker: %s",
                            paper_id,
                            str(exc),
                            extra=build_event_extra(
                                event="stage6_rdf_converter_paper_failed",
                                status="failed",
                                error_class=error_type,
                                error_code=error_code,
                                exception=str(exc),
                            ),
                        )
                        # Continue to next paper

            # -- 4c. Final shutdown check before serialization -----
            if (
                shutdown is not None
                and hasattr(shutdown, "is_shutdown_requested")
                and shutdown.is_shutdown_requested()
            ):
                logger.warning(
                    "Shutdown requested before serialization -- aborting.",
                    extra=build_event_extra(
                        event="stage6_rdf_converter_workflow_shutdown_interrupted",
                        status="interrupted",
                        papers_total=papers_total,
                        processed_count=len(success_paper_ids),
                        failed_count=len(failed_papers),
                    ),
                )
                return {
                    "processed_count": len(success_paper_ids),
                    "failed_count": len(failed_papers),
                    "quads_total": total_quads,
                    "quoted_triples_total": total_quoted,
                    "predicate_invalid_count": total_predicate_invalid,
                    "message": "shutdown interrupted before serialization",
                }

        # -- 5. Serialize store to .ttls -------------------------------

        try:
            ttls_path = serializer.write_ttls(store, run_id)
            logger.info(
                "Serialization completed.",
                extra=build_event_extra(
                    event="stage6_rdf_converter_serialization_completed",
                    status="completed",
                    output_path=str(ttls_path),
                ),
            )
        except OSError as exc:
            logger.error(
                "Serialization failed: %s",
                str(exc),
                extra=build_event_extra(
                    event="stage6_rdf_converter_workflow_failed",
                    status="failed",
                    error_class="OSError",
                    error_code="RCONV_DISK_IO",
                    exception=str(exc),
                ),
            )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": f"Serialization failed: {exc}",
            }

        # -- 6. Write control-plane -----------------------------------

        # Success papers: module_completion = True
        if success_paper_ids:
            try:
                self._patch_control_plane(
                    paper_repo=self.paper_repo,
                    job_id=job_id_str,
                    run_id=run_id,
                    paper_ids=success_paper_ids,
                    patches={"governance.module_completion.rdf_converter": True},
                )
            except pymongo.errors.PyMongoError as exc:
                logger.error(
                    "Control-plane write for success papers failed.",
                    extra=build_event_extra(
                        event="stage6_rdf_converter_control_plane_write_failed",
                        status="failed",
                        error_class=type(exc).__name__,
                        error_message=str(exc),
                        papers_affected=len(success_paper_ids),
                    ),
                )
                # .ttls is orphaned -- no module_completion written
                return {
                    "processed_count": 0,
                    "failed_count": 0,
                    "output_path": str(ttls_path),
                    "message": "control-plane write failed -- .ttls orphaned",
                }

        # Failed papers: module_completion = True + module_failures
        if failed_papers:
            failed_ids = [fp["paper_id"] for fp in failed_papers]
            failed_patches = {
                "governance.module_completion.rdf_converter": True,
                "governance.module_failures.rdf_converter": {
                    "error_type": failed_papers[0]["error_type"],
                    "error_code": failed_papers[0]["error_code"],
                    "message": failed_papers[0]["message"],
                    "failed_at": __import__("datetime").datetime.now(
                        __import__("datetime").timezone.utc
                    ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "attempt_count": failed_papers[0]["attempt_count"],
                },
            }
            try:
                self._patch_control_plane(
                    paper_repo=self.paper_repo,
                    job_id=job_id_str,
                    run_id=run_id,
                    paper_ids=failed_ids,
                    patches=failed_patches,
                )
            except pymongo.errors.PyMongoError as exc:
                logger.error(
                    "Control-plane write for failed papers failed.",
                    extra=build_event_extra(
                        event="stage6_rdf_converter_control_plane_write_failed",
                        status="failed",
                        error_class=type(exc).__name__,
                        error_message=str(exc),
                        papers_affected=len(failed_ids),
                    ),
                )

        # -- 7. Write manifest ----------------------------------------

        store_stats = serializer.compute_store_stats(store)
        manifest = serializer.build_manifest(
            run_id=run_id,
            execution_mode=mode.value,
            is_reprocess=(mode == ExecutionMode.REPROCESS),
            papers_total_in_filter=papers_total,
            papers_processed=len(success_paper_ids),
            papers_failed=len(failed_papers),
            store_stats=store_stats,
            predicate_invalid_count=total_predicate_invalid,
        )
        serializer.write_manifest(manifest, run_id)
        serializer.maybe_link_latest(run_id)

        # -- 8. Workflow completed event ------------------------------

        with scoped_log_context(**module_context):
            logger.info(
                "RDF converter workflow completed.",
                extra=build_event_extra(
                    event="stage6_rdf_converter_workflow_completed",
                    status="completed",
                    execution_mode=mode.value,
                    papers_total=papers_total,
                    processed_count=len(success_paper_ids),
                    failed_count=len(failed_papers),
                    quads_total=total_quads,
                    quoted_triples_total=total_quoted,
                    output_path=str(ttls_path),
                ),
            )

        return {
            "processed_count": len(success_paper_ids),
            "failed_count": len(failed_papers),
            "quads_total": total_quads,
            "quoted_triples_total": total_quoted,
            "predicate_invalid_count": total_predicate_invalid,
            "output_path": str(ttls_path),
            "message": "RDF conversion completed successfully",
        }

    def _handle_empty_corpus(
        self,
        output_dir: str,
        job_id_str: str,
        run_id: str,
        mode: ExecutionMode,
        output_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Handle empty corpus: write empty .ttls + manifest."""
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import (
            Namespaces,
        )
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.serializer import (
            Serializer,
        )
        from skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder import (
            open_store,
        )

        ns = Namespaces.from_config(output_cfg or {})
        serializer = Serializer(
            output_dir=output_dir,
            job_id=job_id_str,
            namespaces=ns,
        )

        with open_store(backend="memory") as empty_store:
            ttls_path = serializer.write_ttls(empty_store, run_id)
            manifest = serializer.build_manifest(
                run_id=run_id,
                execution_mode=mode.value,
                is_reprocess=(mode == ExecutionMode.REPROCESS),
                papers_total_in_filter=0,
                papers_processed=0,
                papers_failed=0,
                store_stats=serializer.compute_store_stats(empty_store),
                predicate_invalid_count=0,
            )
            serializer.write_manifest(manifest, run_id)
            serializer.maybe_link_latest(run_id)

        logger.info(
            "RDF converter workflow completed -- empty corpus.",
            extra=build_event_extra(
                event="stage6_rdf_converter_empty_corpus",
                status="completed",
                execution_mode=mode.value,
                papers_total=0,
            ),
        )

        return {
            "processed_count": 0,
            "failed_count": 0,
            "quads_total": 0,
            "quoted_triples_total": 0,
            "predicate_invalid_count": 0,
            "output_path": str(ttls_path),
            "message": "empty corpus -- no papers to convert",
        }
