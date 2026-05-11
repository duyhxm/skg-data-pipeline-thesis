"""Stage 6 GraphDB loader workflow orchestration.

Locates the ``.ttls`` artifact produced by ``rdf_converter`` → loads it into
GraphDB (together with TBox ontology and seed individuals) → bulk-writes
control-plane markers for all eligible papers.

Execution phases (see design spec §6.1):

    A — VALIDATE: materialise config, resolve execution mode, enabled short-circuit.
    B — PRE-FLIGHT: mode-aware MongoDB query, count eligible papers.
    C — FILE DISCOVERY: locate ``manifest.json`` + ``.ttls`` on the filesystem.
    D — GRAPHDB LOAD: initialise client, delegate to worker for full load sequence.
    E — CONTROL-PLANE WRITE: bulk-patch ``module_completion`` / ``module_failures``.
    F — RETURN: result dict with triple counts.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from typing import Any

import httpx
import pymongo
from pydantic import BaseModel

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.models import GraphdbLoaderModuleConfig, RuntimeConfig
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType
from skg_pipeline.infrastructure.graphdb import GraphDbClient
from skg_pipeline.infrastructure.graphdb.errors import (
    GraphDbConnectionError,
    GraphDbLoadError,
)
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger, scoped_log_context
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.modules.stage6_graph_export.graphdb_loader import (
    GraphdbLoaderError,
    GraphdbLoaderWorker,
    LoadResult,
    ManifestParseError,
    RdfOutputNotFoundError,
)

logger = get_logger(__name__)

# ── Projection fields (governance-only — no data-plane blocks) ────────
PROJECTION_FIELDS = [
    "paper_id",
    "governance.module_completion",
    "governance.module_failures",
]

# ── Chunk size for MongoDB bulk-write operations ──────────────────────
_CONTROL_PLANE_CHUNK_SIZE = 5000


# ═══════════════════════════════════════════════════════════════════════
# Helper
# ═══════════════════════════════════════════════════════════════════════

def _is_retryable_http_error(exc: GraphDbLoadError) -> bool:
    """Return ``True`` when the HTTP status indicates a transient server error.

    GraphDB HTTP 5xx (server overload, temporary unavailability) is
    retryable — the same input may succeed on a subsequent attempt.
    HTTP 4xx (invalid RDF, corrupt file) is **not** retryable.
    """
    if exc.http_status is None:
        return False
    return 500 <= exc.http_status < 600


# ═══════════════════════════════════════════════════════════════════════
# Workflow
# ═══════════════════════════════════════════════════════════════════════

class GraphdbLoaderWorkflow(BaseWorkflow):
    """Stage 6 GraphDB loader: locate ``.ttls`` artifact → load into GraphDB → update control-plane.

    This workflow has **zero per-paper processing**.  It:

    1. Verifies that eligible papers exist (``rdf_converter`` completed,
       ``graphdb_loader`` not yet done).
    2. Locates the ``.ttls`` artifact on the filesystem.
    3. Delegates to :class:`GraphdbLoaderWorker` for the GraphDB load sequence.
    4. Bulk-writes control-plane markers on success (or failure).

    **Error classification** (see §7.6):

    * FATAL (engine-level): GraphDB unreachable, file not found, manifest parse error.
      — propagates to the engine which marks the run ``FAILED``.
    * TRANSIENT: network timeout, HTTP 5xx from GraphDB.
      — ``module_completion`` remains ``False``; retried via ``continue``.
    * TERMINAL: HTTP 4xx, corrupt RDF, retry-exhausted.
      — ``module_completion`` set to ``True``; paper isolated from future retries.
    """

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        paper_repo: PaperRepository,
    ) -> None:
        self.runtime_config = runtime_config
        self.paper_repo = paper_repo

    # ──────────────────────────────────────────────────────────────────
    # Config helpers
    # ──────────────────────────────────────────────────────────────────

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
                merged[key] = GraphdbLoaderWorkflow._merge_config_defaults(
                    base_value,
                    value,
                )
                continue
            merged[key] = value
        return merged

    @staticmethod
    def _materialize_stage_defaults(stage_payload: Any) -> dict[str, Any]:
        """Convert a Pydantic stage config or plain Mapping to a flat dict.

        Returns an empty dict when *stage_payload* is ``None`` or not
        convertible.
        """
        if stage_payload is None:
            return {}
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

    # ──────────────────────────────────────────────────────────────────
    # Query filter  (§7.3)
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_query_filter(
        *,
        job_id: str | None,
        execution_mode: ExecutionMode,
    ) -> dict[str, Any]:
        """Build a mode-aware MongoDB query filter for paper selection.

        ``run`` / ``continue`` modes
            Exclude already-processed papers (``module_completion.$ne: True``)
            and papers that suffered a TERMINAL failure (``module_failures.$ne:
            TERMINAL``).  Only include papers where upstream ``rdf_converter``
            is complete.

        ``reprocess`` mode
            Return all job papers (engine has already reset control-plane
            fields).  The filter references only ``audit.job_id`` + the
            upstream ``module_completion.rdf_converter`` (owned by
            *rdf_converter*, not this module) — invariant I7 satisfied.

        Args:
            job_id: Job identifier to scope the query (always included when
                not ``None``).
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
                "governance.module_completion.rdf_converter": True,
                "governance.module_completion.graphdb_loader": {"$ne": True},
                "governance.module_failures.graphdb_loader.error_type": {
                    "$ne": "TERMINAL",
                },
            }

        if execution_mode == ExecutionMode.REPROCESS:
            # Engine already reset control-plane for scoped papers.
            # We still require rdf_converter completion as a data dependency.
            return {
                **base,
                "governance.module_completion.rdf_converter": True,
            }

        raise ValueError(f"Unknown execution mode: {execution_mode}")

    # ──────────────────────────────────────────────────────────────────
    # Error classification  (§5.4)
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _classify_error(
        exc: Exception,
        *,
        paper_id: str = "",
        existing_failure: dict | None = None,
        max_retries: int = 0,
    ) -> tuple[str, str, int]:
        """Classify a load exception into TRANSIENT or TERMINAL.

        .. note::

            FATAL errors (``GraphDbConnectionError``, ``FileNotFoundError``,
            ``RdfOutputNotFoundError``, ``ManifestParseError``) are handled
            **before** this function is reached — they propagate directly to
            the engine which marks the run ``FAILED``.  If any of these
            exceptions reach this function, a ``ValueError`` is raised as a
            defensive guard.

        Classification rules:

        * ``httpx.TimeoutException`` → ``TRANSIENT``, ``GDBL_LOAD_TIMEOUT``
        * ``GraphDbLoadError`` with HTTP 5xx → ``TRANSIENT``, ``GDBL_SERVER_ERROR``
        * All other errors → ``TERMINAL``, ``GDBL_LOAD_FAILED``

        The *attempt_count* is incremented from *existing_failure* when
        present (for interface compatibility with per-paper modules).

        When *max_retries* is ``> 0`` and a TRANSIENT error has accumulated
        *attempt_count* (including the current attempt) that exceeds
        *max_retries*, the error is automatically upgraded to TERMINAL with
        error code ``GDBL_RETRIES_EXHAUSTED``.

        Args:
            exc: The exception to classify.
            paper_id: Paper identifier (for logging context).  Not used in
                this module — kept for interface compatibility.
            existing_failure: Prior failure dict from the database.  Used to
                compute *attempt_count*.  ``None`` on first attempt.
            max_retries: Maximum number of TRANSIENT retry attempts allowed
                before auto-upgrading to TERMINAL.  ``0`` (default) means
                no auto-upgrade (orchestrator handles retry policy).

        Returns:
            Tuple of ``(error_type, error_code, attempt_count)``.

        Raises:
            ValueError: If a FATAL-grade exception reaches this function.
        """
        current_attempt = (
            (existing_failure.get("attempt_count", 0) + 1)
            if existing_failure
            else 1
        )

        # ── DEFENSIVE GUARD: FATAL errors must never reach here ──
        if isinstance(exc, (GraphDbConnectionError, FileNotFoundError)):
            raise ValueError(
                f"FATAL error {type(exc).__name__} reached _classify_error — "
                f"should have propagated to engine before this point"
            )

        # ── TRANSIENT — recoverable network/server errors ─────────
        if isinstance(exc, httpx.TimeoutException):
            error_type = FailureType.TRANSIENT
            error_code = "GDBL_LOAD_TIMEOUT"
        elif isinstance(exc, GraphDbLoadError) and _is_retryable_http_error(exc):
            error_type = FailureType.TRANSIENT
            error_code = "GDBL_SERVER_ERROR"
        else:
            error_type = FailureType.TERMINAL
            error_code = "GDBL_LOAD_FAILED"

        # ── AUTO-UPGRADE: TRANSIENT → TERMINAL when retries exhausted ──
        if (
            error_type == FailureType.TRANSIENT
            and max_retries > 0
            and current_attempt > max_retries
        ):
            error_type = FailureType.TERMINAL
            error_code = "GDBL_RETRIES_EXHAUSTED"

        return (error_type, error_code, current_attempt)

    # ──────────────────────────────────────────────────────────────────
    # Control-plane write helpers
    # ──────────────────────────────────────────────────────────────────

    def _bulk_write_success(
        self,
        paper_ids: Iterable[str],
        run_id: str,
        *,
        chunk_size: int = _CONTROL_PLANE_CHUNK_SIZE,
    ) -> None:
        """Bulk-write ``module_completion = True`` and ``$unset`` stale failures.

        Args:
            paper_ids: Iterable of paper ID strings.
            run_id: Current pipeline run ID for audit trail.
            chunk_size: Number of papers per MongoDB bulk write chunk.
        """
        now = datetime.now(UTC)

        for chunk in batched(paper_ids, chunk_size):
            # 1. Set module_completion + audit trail
            self.paper_repo.bulk_patch_blocks(
                patches=[
                    {
                        "paper_id": pid,
                        "blocks": {
                            "governance.module_completion.graphdb_loader": True,
                            "audit.last_updated_at": now,
                            "audit.last_updated_by_run_id": run_id,
                        },
                    }
                    for pid in chunk
                ],
            )

            # 2. Unset stale module_failures from prior failed runs
            self._bulk_unset_failures(chunk)

    def _bulk_write_transient(
        self,
        paper_ids: Iterable[str],
        run_id: str,
        error_code: str,
        exc: Exception,
        attempt_count: int,
        *,
        chunk_size: int = _CONTROL_PLANE_CHUNK_SIZE,
    ) -> None:
        """Bulk-write TRANSIENT failure markers.

        Only sets ``module_failures`` — does **not** set
        ``module_completion`` so papers remain eligible for retry
        on ``continue``.
        """
        now = datetime.now(UTC)

        for chunk in batched(paper_ids, chunk_size):
            self.paper_repo.bulk_patch_blocks(
                patches=[
                    {
                        "paper_id": pid,
                        "blocks": {
                            "governance.module_failures.graphdb_loader": {
                                "error_type": FailureType.TRANSIENT,
                                "error_code": error_code,
                                "message": f"{type(exc).__name__}: {exc}",
                                "failed_at": now,
                                "attempt_count": attempt_count,
                            },
                            "audit.last_updated_at": now,
                            "audit.last_updated_by_run_id": run_id,
                        },
                    }
                    for pid in chunk
                ],
            )

    def _bulk_write_terminal(
        self,
        paper_ids: Iterable[str],
        run_id: str,
        error_code: str,
        exc: Exception,
        attempt_count: int,
        *,
        chunk_size: int = _CONTROL_PLANE_CHUNK_SIZE,
    ) -> None:
        """Bulk-write TERMINAL failure markers.

        Sets BOTH ``module_completion = True`` AND ``module_failures``
        to unblock stage promotion while recording the permanent error.
        """
        now = datetime.now(UTC)

        for chunk in batched(paper_ids, chunk_size):
            self.paper_repo.bulk_patch_blocks(
                patches=[
                    {
                        "paper_id": pid,
                        "blocks": {
                            "governance.module_completion.graphdb_loader": True,
                            "governance.module_failures.graphdb_loader": {
                                "error_type": FailureType.TERMINAL,
                                "error_code": error_code,
                                "message": f"{type(exc).__name__}: {exc}",
                                "failed_at": now,
                                "attempt_count": attempt_count,
                            },
                            "audit.last_updated_at": now,
                            "audit.last_updated_by_run_id": run_id,
                        },
                    }
                    for pid in chunk
                ],
            )

    def _bulk_unset_failures(
        self,
        paper_ids: Iterable[str],
        *,
        chunk_size: int = _CONTROL_PLANE_CHUNK_SIZE,
    ) -> None:
        """``$unset`` stale ``module_failures.graphdb_loader`` for the given papers.

        Uses :meth:`PaperRepository.bulk_write` with ``UpdateOne``
        ``$unset`` operations.
        """
        from pymongo import UpdateOne

        for chunk in batched(paper_ids, chunk_size):
            operations = [
                UpdateOne(
                    {"paper_id": pid},
                    {"$unset": {"governance.module_failures.graphdb_loader": ""}},
                )
                for pid in chunk
            ]
            self.paper_repo.bulk_write(operations, ordered=False)

    # ──────────────────────────────────────────────────────────────────
    # File discovery  (§6.1 Phase C)
    # ──────────────────────────────────────────────────────────────────

    def _discover_rdf_output(
        self,
        job_id: str,
        run_id: str,
        effective_config: dict[str, Any],
    ) -> tuple[dict[str, Any], Path, Path]:
        """Locate the ``manifest.json`` and resolve the ``.ttls`` path.

        Tries paths in this order:

        1. ``rdf_run_id`` override from config (standalone reprocess).
        2. Current ``run_id`` directory (same-run dispatch).
        3. ``latest/`` symlink (best-effort, created by ``rdf_converter``).
        4. Full directory scan (most recent ``exported_at`` with matching
           ``job_id``).

        Args:
            job_id: Job identifier for path construction and cross-check.
            run_id: Current pipeline run ID.
            effective_config: Merged configuration dict with ``output`` key.

        Returns:
            Tuple of ``(manifest_data, manifest_path, ttls_path)``.

        Raises:
            ValueError: If ``job_id`` is ``None`` (guard).
            RdfOutputNotFoundError: If no manifest or ``.ttls`` file can
                be found.
            ManifestParseError: If the manifest JSON is unparseable.
        """
        output_cfg = effective_config.get("output", {}) or {}
        base_dir = str(output_cfg.get("base_dir", "data/pipeline"))

        graph_export_dir = (
            Path(base_dir) / str(job_id) / "graph_export"
        ).resolve()

        # ── Try candidate directories in priority order ────────────
        candidate_run_ids: list[str] = []

        # 1. Explicit rdf_run_id override (standalone reprocess)
        rdf_run_id_override = output_cfg.get("rdf_run_id")
        if rdf_run_id_override and str(rdf_run_id_override).strip():
            candidate_run_ids.append(str(rdf_run_id_override).strip())

        # 2. Current run_id (same pipeline run)
        candidate_run_ids.append(run_id)

        # 3. "latest" symlink
        candidate_run_ids.append("latest")

        # Try candidates 1-3
        for candidate in candidate_run_ids:
            manifest_path = graph_export_dir / candidate / "manifest.json"
            if manifest_path.is_file():
                manifest_data = self._parse_manifest(manifest_path, job_id)
                ttls_path = self._resolve_ttls_path(manifest_data, manifest_path)
                return manifest_data, manifest_path, ttls_path

        # 4. Full directory scan — select most recent
        manifest_data, manifest_path, ttls_path = self._scan_export_dirs(
            graph_export_dir,
            job_id,
        )
        return manifest_data, manifest_path, ttls_path

    def _parse_manifest(
        self,
        manifest_path: Path,
        expected_job_id: str,
    ) -> dict[str, Any]:
        """Parse a ``manifest.json`` file and verify ``job_id``.

        Args:
            manifest_path: Path to the manifest file.
            expected_job_id: Expected ``job_id`` for cross-check.

        Returns:
            Parsed manifest data dict.

        Raises:
            ManifestParseError: If the file cannot be parsed or ``job_id``
                does not match.
        """
        try:
            with open(manifest_path, encoding="utf-8") as f:
                manifest: dict[str, Any] = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            raise ManifestParseError(
                f"Failed to parse manifest at '{manifest_path}': {exc}"
            ) from exc

        # Cross-check job_id to prevent cross-job contamination
        manifest_job_id = manifest.get("job_id")
        if manifest_job_id is not None and str(manifest_job_id) != str(expected_job_id):
            logger.warning(
                "Manifest job_id mismatch: expected '%s', manifest has '%s'",
                expected_job_id,
                manifest_job_id,
                extra=build_event_extra(
                    event="stage6_graphdb_loader_manifest_job_id_mismatch",
                    status="warning",
                    expected_job_id=str(expected_job_id),
                    manifest_job_id=str(manifest_job_id),
                    manifest_path=str(manifest_path),
                ),
            )

        return manifest

    def _resolve_ttls_path(
        self,
        manifest: dict[str, Any],
        manifest_path: Path,
    ) -> Path:
        """Resolve the ``.ttls`` file path from manifest data.

        Args:
            manifest: Parsed manifest dict containing ``filename``.
            manifest_path: Path to the manifest file (used as parent for
                relative filename resolution).

        Returns:
            Resolved absolute path to the ``.ttls`` file.

        Raises:
            RdfOutputNotFoundError: If the ``.ttls`` file does not exist
                or is empty.
        """
        manifest_dir = manifest_path.parent
        filename = manifest.get("filename", "")
        if not filename:
            raise ManifestParseError(
                f"Manifest at '{manifest_path}' is missing 'filename' key"
            )

        ttls_path = (manifest_dir / filename).resolve()

        if not ttls_path.exists():
            raise RdfOutputNotFoundError(
                f"ABox .ttls file not found at resolved path '{ttls_path}' "
                f"(from manifest '{manifest_path}')"
            )

        if ttls_path.stat().st_size == 0:
            raise RdfOutputNotFoundError(
                f"ABox .ttls file at '{ttls_path}' is empty (0 bytes)"
            )

        return ttls_path

    def _scan_export_dirs(
        self,
        graph_export_dir: Path,
        expected_job_id: str,
    ) -> tuple[dict[str, Any], Path, Path]:
        """Scan ``graph_export/*/`` directories for valid manifests.

        Selects the directory with the most recent ``exported_at``
        timestamp whose ``job_id`` matches *expected_job_id*.

        Args:
            graph_export_dir: Parent directory containing run-ID-named
                subdirectories.
            expected_job_id: Expected ``job_id`` for cross-check.

        Returns:
            Tuple of ``(manifest_data, manifest_path, ttls_path)``.

        Raises:
            RdfOutputNotFoundError: If no valid manifest is found in any
                subdirectory.
        """
        if not graph_export_dir.is_dir():
            raise RdfOutputNotFoundError(
                f"Graph export directory not found at '{graph_export_dir}'"
            )

        candidates: list[tuple[dict[str, Any], Path]] = []

        for subdir in sorted(graph_export_dir.iterdir()):
            if not subdir.is_dir():
                continue
            manifest_path = subdir / "manifest.json"
            if not manifest_path.is_file():
                continue

            try:
                manifest = self._parse_manifest(manifest_path, expected_job_id)
            except (ManifestParseError, OSError):
                # Skip unparseable manifests during scan
                continue

            # Cross-check job_id
            manifest_job_id = manifest.get("job_id")
            if manifest_job_id is not None and str(manifest_job_id) != str(expected_job_id):
                continue

            candidates.append((manifest, manifest_path))

        if not candidates:
            raise RdfOutputNotFoundError(
                f"No valid manifest.json found in '{graph_export_dir}' "
                f"for job_id '{expected_job_id}'"
            )

        # Select the most recent by exported_at timestamp
        def _get_exported_at(
            pair: tuple[dict[str, Any], Path],
        ) -> str:
            return str(pair[0].get("exported_at", ""))

        candidates.sort(key=_get_exported_at, reverse=True)

        manifest_data, manifest_path = candidates[0]
        ttls_path = self._resolve_ttls_path(manifest_data, manifest_path)

        return manifest_data, manifest_path, ttls_path

    # ──────────────────────────────────────────────────────────────────
    # Core execution
    # ──────────────────────────────────────────────────────────────────

    def execute(
        self,
        job_id: str | None,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        """Run the full GraphDB loader pipeline.

        Args:
            job_id: Job identifier for audit scoping.  **Required** — raises
                ``ValueError`` if ``None``.
            run_id: Unique identifier for this pipeline run instance.
            config: Per-module configuration overrides supplied by the
                orchestrator.

        Returns:
            Result dict with keys:

            * ``processed_count`` — number of eligible papers (success).
            * ``failed_count`` — always ``0`` for this module (no per-paper
              failure granularity).
            * ``message`` — human-readable status.
            * ``tbox_triples`` — triples loaded from TBox files.
            * ``seed_triples`` — triples loaded from seed file.
            * ``abox_triples`` — triples from manifest ``store_stats.quads``.
            * ``total_triples_after`` — repository triple count after load.
        """
        # ══════════════════════════════════════════════════════════════
        # Phase A — VALIDATE
        # ══════════════════════════════════════════════════════════════

        runtime_defaults = self._materialize_stage_defaults(
            self.runtime_config.stages.export.graphdb_loader,
        )
        effective_config = self._merge_config_defaults(runtime_defaults, config or {})

        execution_mode = resolve_execution_mode(effective_config)
        batch_size = int(effective_config.get("batch_size", _CONTROL_PLANE_CHUNK_SIZE))

        # ── A3 — Enabled short-circuit ───────────────────────────────
        if not effective_config.get("enabled", False):
            logger.info(
                "GraphDB loader skipped — disabled by config.",
                extra=build_event_extra(
                    event="stage6_graphdb_loader_workflow_skipped",
                    status="skipped",
                    reason="disabled_by_config",
                    execution_mode=execution_mode.value,
                ),
            )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": "GraphDB loader skipped — disabled by config",
            }

        # ── Resolve connection config for logging ────────────────────
        graphdb_cfg = effective_config.get("graphdb", {}) or {}
        venue = str(effective_config.get("venue", "neurips"))
        template = str(graphdb_cfg.get("repository_id_template", "skg-{venue}"))
        repository_id = template.replace("{venue}", venue)
        endpoint_url = str(graphdb_cfg.get("endpoint_url", "http://localhost:7200"))

        module_context: dict[str, str | int] = {
            "pipeline_run_id": run_id,
            "stage": "graph_export",
            "module_name": "graphdb_loader",
        }
        if job_id is not None:
            module_context["job_id"] = str(job_id)

        with scoped_log_context(**module_context):
            logger.info(
                "GraphDB loader workflow started.",
                extra=build_event_extra(
                    event="stage6_graphdb_loader_workflow_started",
                    status="started",
                    execution_mode=execution_mode.value,
                    repository_id=repository_id,
                    endpoint_url=endpoint_url,
                ),
            )

        # ══════════════════════════════════════════════════════════════
        # Phase B — PRE-FLIGHT
        # ══════════════════════════════════════════════════════════════

        query_filter = self._build_query_filter(
            job_id=job_id,
            execution_mode=execution_mode,
        )
        eligible_count = self.paper_repo.count_documents(query_filter)

        # ── B3 — Empty corpus ─────────────────────────────────────────
        if eligible_count == 0:
            with scoped_log_context(**module_context):
                logger.info(
                    "GraphDB loader — no eligible papers found.",
                    extra=build_event_extra(
                        event="stage6_graphdb_loader_workflow_empty_corpus",
                        status="completed",
                        execution_mode=execution_mode.value,
                    ),
                )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": "No eligible papers found — SKIPPED",
            }

        # ══════════════════════════════════════════════════════════════
        # Phase C — FILE DISCOVERY
        # ══════════════════════════════════════════════════════════════

        # ── C1 — Guard: job_id required ──────────────────────────────
        if not job_id:
            raise ValueError(
                "graphdb_loader requires a valid job_id — "
                "cannot resolve rdf_converter output path without one"
            )

        job_id_str = str(job_id)

        try:
            manifest_data, manifest_path, ttls_path = self._discover_rdf_output(
                job_id=job_id_str,
                run_id=run_id,
                effective_config=effective_config,
            )
        except (RdfOutputNotFoundError, ManifestParseError) as exc:
            with scoped_log_context(**module_context):
                logger.error(
                    "RDF output discovery failed.",
                    extra=build_event_extra(
                        event="stage6_graphdb_loader_file_not_found",
                        status="failed",
                        error_class=type(exc).__name__,
                        error_message=str(exc),
                    ),
                )
            raise

        ttls_file_size = ttls_path.stat().st_size

        # ── C6 — Cross-check count discrepancy ───────────────────────
        manifest_papers = int(manifest_data.get("papers_processed", 0) or 0)
        if manifest_papers > 0 and eligible_count > 0:
            ratio = abs(eligible_count - manifest_papers) / max(eligible_count, manifest_papers)
            if ratio > 0.05:
                with scoped_log_context(**module_context):
                    logger.warning(
                        "Eligible paper count mismatch: "
                        "MongoDB has %d, manifest has %d (ratio=%.2f). "
                        "The operator may have pointed at a different rdf_converter output.",
                        eligible_count,
                        manifest_papers,
                        ratio,
                        extra=build_event_extra(
                            event="stage6_graphdb_loader_paper_count_mismatch",
                            status="warning",
                            mongo_count=eligible_count,
                            manifest_count=manifest_papers,
                            ratio=round(ratio, 4),
                            manifest_path=str(manifest_path),
                        ),
                    )

        with scoped_log_context(**module_context):
            logger.info(
                "RDF output discovered.",
                extra=build_event_extra(
                    event="stage6_graphdb_loader_file_discovered",
                    status="completed",
                    abox_path=str(ttls_path),
                    manifest_path=str(manifest_path),
                    file_size_bytes=ttls_file_size,
                    run_id=manifest_data.get("run_id", run_id),
                ),
            )

        # ══════════════════════════════════════════════════════════════
        # Phase D — GRAPHDB LOAD
        # ══════════════════════════════════════════════════════════════

        # Build the Pydantic config for the worker
        graphdb_loader_config = GraphdbLoaderModuleConfig(
            **{
                k: v
                for k, v in effective_config.items()
                if k in GraphdbLoaderModuleConfig.model_fields
            },
        )

        # ── Resolve per-venue ontology paths ──────────────────────────
        ontology_cfg = effective_config.get("ontology", {})
        ext_dict = ontology_cfg.get("extension_ttl_by_venue", {})
        ext_path = ext_dict.get(venue)
        if ext_path is None:
            raise ValueError(
                f"No extension TTL configured for venue '{venue}'. "
                f"Available venues: {list(ext_dict.keys())}"
            )
        graphdb_loader_config.ontology.extension_ttl = ext_path

        seed_cfg = ontology_cfg.get("seed", {})
        seed_dict = seed_cfg.get("seed_ttl_by_venue", {})
        seed_path = seed_dict.get(venue)
        if seed_path is None:
            raise ValueError(
                f"No seed TTL configured for venue '{venue}'. "
                f"Available venues: {list(seed_dict.keys())}"
            )
        graphdb_loader_config.ontology.seed.seed_ttl = seed_path

        # Resolve password from env var
        password: str | None = None
        password_env = graphdb_cfg.get("password_env")
        if password_env and isinstance(password_env, str):
            password = os.environ.get(password_env)

        # ── D1 — Initialise GraphDB client ───────────────────────────
        timeout = float(effective_config.get("timeout_seconds", 300))
        max_retries = int(effective_config.get("max_retries", 0))

        client = GraphDbClient(
            endpoint_url=endpoint_url,
            timeout=timeout,
            max_retries=max_retries,
            username=graphdb_cfg.get("username"),
            password=password,
        )

        # ── D2 — Shutdown check before GraphDB call ──────────────────
        shutdown = getattr(self, "_shutdown", None)
        if (
            shutdown is not None
            and hasattr(shutdown, "is_shutdown_requested")
            and shutdown.is_shutdown_requested()
        ):
            with scoped_log_context(**module_context):
                logger.info(
                    "Shutdown requested — aborting GraphDB loader before GraphDB call.",
                    extra=build_event_extra(
                        event="stage6_graphdb_loader_workflow_shutdown_interrupted",
                        status="interrupted",
                        signal_code=shutdown.reason,
                    ),
                )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": "shutdown interrupted before GraphDB call",
            }

        # ── D3-D4 — Delegate to worker ───────────────────────────────
        worker = GraphdbLoaderWorker(
            client=client,
            config=graphdb_loader_config,
            logger=logger,
            shutdown=shutdown if hasattr(shutdown, "is_shutdown_requested") else None,  # type: ignore[arg-type]
        )

        load_result: LoadResult | None = None
        load_error: Exception | None = None
        error_type: str | None = None
        error_code: str | None = None
        attempt_count: int = 1

        try:
            load_result = worker.load(
                repository_id=repository_id,
                abox_path=ttls_path,
                venue=venue,
            )

            with scoped_log_context(**module_context):
                logger.info(
                    "GraphDB repository verified — %d triples after load.",
                    load_result.total_triples_after,
                    extra=build_event_extra(
                        event="stage6_graphdb_loader_verification",
                        status="completed",
                        repository_id=repository_id,
                        total_triples=load_result.total_triples_after,
                    ),
                )

        except GraphdbLoaderError as exc:
            load_error = exc
            # The worker wraps GraphDB errors; unwrap to find the root cause.
            # Use the original exception for _classify_error where possible.
            cause = exc.__cause__ if exc.__cause__ is not None else exc

            if isinstance(cause, GraphDbConnectionError):
                # FATAL — propagate to engine
                with scoped_log_context(**module_context):
                    logger.error(
                        "GraphDB unreachable during load.",
                        extra=build_event_extra(
                            event="stage6_graphdb_loader_load_failed",
                            status="failed",
                            error_class=type(cause).__name__,
                            error_message=str(cause),
                        ),
                    )
                raise

            if isinstance(cause, FileNotFoundError):
                # FATAL — TBox/seed file not found (should have been
                # caught earlier but guard defensively)
                with scoped_log_context(**module_context):
                    logger.error(
                        "File not found during GraphDB load.",
                        extra=build_event_extra(
                            event="stage6_graphdb_loader_load_failed",
                            status="failed",
                            error_class=type(cause).__name__,
                            error_message=str(cause),
                        ),
                    )
                raise

            # TRANSIENT or TERMINAL — classify and handle
            # ``cause`` is ``BaseException`` via ``exc.__cause__`` but at this
            # point it is guaranteed to be ``Exception`` (checked above).
            error_type, error_code, attempt_count = self._classify_error(
                cause,  # type: ignore[arg-type]
                existing_failure=None,
                max_retries=max_retries,
            )

            with scoped_log_context(**module_context):
                logger.error(
                    "GraphDB load failed (%s): %s",
                    error_type,
                    str(cause),
                    extra=build_event_extra(
                        event="stage6_graphdb_loader_load_failed",
                        status="failed",
                        error_class=type(cause).__name__,
                        error_message=str(cause),
                        error_type=error_type,
                        error_code=error_code,
                        http_status=getattr(cause, "http_status", None),
                    ),
                )

        except (GraphDbConnectionError, FileNotFoundError) as exc:
            # FATAL — these should have been caught by the worker or
            # the block above; raise as defensive guard
            with scoped_log_context(**module_context):
                logger.error(
                    "FATAL error during GraphDB load phase.",
                    extra=build_event_extra(
                        event="stage6_graphdb_loader_load_failed",
                        status="failed",
                        error_class=type(exc).__name__,
                        error_message=str(exc),
                    ),
                )
            raise

        except Exception as exc:
            # Any other unexpected exception → TERMINAL
            load_error = exc
            error_type, error_code, attempt_count = self._classify_error(
                exc,
                existing_failure=None,
                max_retries=max_retries,
            )

            with scoped_log_context(**module_context):
                logger.error(
                    "Unexpected error during GraphDB load (%s): %s",
                    error_type,
                    str(exc),
                    extra=build_event_extra(
                        event="stage6_graphdb_loader_load_failed",
                        status="failed",
                        error_class=type(exc).__name__,
                        error_message=str(exc),
                        error_type=error_type,
                        error_code=error_code,
                    ),
                )

        # ══════════════════════════════════════════════════════════════
        # Phase E — CONTROL-PLANE WRITE
        # ══════════════════════════════════════════════════════════════

        # Fetch all eligible paper_ids using the same query filter
        eligible_paper_ids: list[str] = []

        try:
            projections = self.paper_repo.find_projections(
                query_filter=query_filter,
                fields=["paper_id"],
                batch_size=batch_size,
            )
            eligible_paper_ids = [
                str(p.get("paper_id", ""))
                for p in projections
                if p.get("paper_id")
            ]
        except pymongo.errors.PyMongoError as exc:
            with scoped_log_context(**module_context):
                logger.error(
                    "Failed to fetch eligible paper IDs for control-plane write.",
                    extra=build_event_extra(
                        event="stage6_graphdb_loader_control_plane_write_failed",
                        status="failed",
                        error_class=type(exc).__name__,
                        error_message=str(exc),
                    ),
                )
            # GraphDB data may be orphaned — propagate FATAL
            raise

        if not eligible_paper_ids:
            with scoped_log_context(**module_context):
                logger.warning(
                    "No eligible paper IDs found after pre-flight count of %d. "
                    "This may indicate a race condition or projection failure.",
                    eligible_count,
                    extra=build_event_extra(
                        event="stage6_graphdb_loader_control_plane_write_failed",
                        status="warning",
                        expected_count=eligible_count,
                    ),
                )
            # If load succeeded but no papers to write, still return OK
            # (workflow is essentially a no-op for this edge case)
            if load_result is not None:
                return {
                    "processed_count": 0,
                    "failed_count": 0,
                    "message": "Control-plane write skipped — no paper IDs found",
                    "tbox_triples": load_result.tbox_triples,
                    "seed_triples": load_result.seed_triples,
                    "abox_triples": manifest_data.get("store_stats", {}).get("quads", 0),
                    "total_triples_after": load_result.total_triples_after,
                }
            # If load failed, we already logged; return failed result below

        try:
            if load_error is None:
                # SUCCESS — module_completion = True, $unset failures
                self._bulk_write_success(eligible_paper_ids, run_id, chunk_size=batch_size)

                with scoped_log_context(**module_context):
                    logger.info(
                        "Control-plane written for %d papers (success).",
                        len(eligible_paper_ids),
                        extra=build_event_extra(
                            event="stage6_graphdb_loader_control_plane_written",
                            status="completed",
                            papers_succeeded=len(eligible_paper_ids),
                        ),
                    )

            elif error_type == FailureType.TRANSIENT:
                # TRANSIENT — module_failures only, no module_completion
                self._bulk_write_transient(
                    eligible_paper_ids,
                    run_id,
                    error_code=error_code or "GDBL_LOAD_TIMEOUT",
                    exc=load_error,
                    attempt_count=attempt_count,
                    chunk_size=batch_size,
                )

                with scoped_log_context(**module_context):
                    logger.info(
                        "Control-plane written for %d papers (TRANSIENT).",
                        len(eligible_paper_ids),
                        extra=build_event_extra(
                            event="stage6_graphdb_loader_control_plane_written",
                            status="completed",
                            papers_succeeded=0,
                            papers_failed=len(eligible_paper_ids),
                            error_type=error_type,
                            error_code=error_code,
                        ),
                    )

            else:
                # TERMINAL — module_completion = True + module_failures
                self._bulk_write_terminal(
                    eligible_paper_ids,
                    run_id,
                    error_code=error_code or "GDBL_LOAD_FAILED",
                    exc=load_error,
                    attempt_count=attempt_count,
                    chunk_size=batch_size,
                )

                with scoped_log_context(**module_context):
                    logger.info(
                        "Control-plane written for %d papers (TERMINAL).",
                        len(eligible_paper_ids),
                        extra=build_event_extra(
                            event="stage6_graphdb_loader_control_plane_written",
                            status="completed",
                            papers_succeeded=0,
                            papers_failed=len(eligible_paper_ids),
                            error_type=error_type,
                            error_code=error_code,
                        ),
                    )

        except pymongo.errors.PyMongoError as exc:
            with scoped_log_context(**module_context):
                logger.error(
                    "Control-plane write failed — GraphDB data may be orphaned.",
                    extra=build_event_extra(
                        event="stage6_graphdb_loader_control_plane_write_failed",
                        status="failed",
                        error_class=type(exc).__name__,
                        error_message=str(exc),
                        papers_affected=len(eligible_paper_ids),
                    ),
                )
            # FATAL — propagate to engine
            raise

        # ══════════════════════════════════════════════════════════════
        # Phase F — RETURN
        # ══════════════════════════════════════════════════════════════

        abox_triples = manifest_data.get("store_stats", {}).get("quads", 0)

        if load_error is None and load_result is not None:
            # SUCCESS
            message = (
                f"GraphDB loader completed: {len(eligible_paper_ids)} papers, "
                f"TBox={load_result.tbox_triples}, seed={load_result.seed_triples}, "
                f"ABox={abox_triples} triples"
            )

            with scoped_log_context(**module_context):
                logger.info(
                    message,
                    extra=build_event_extra(
                        event="stage6_graphdb_loader_workflow_completed",
                        status="completed",
                        execution_mode=execution_mode.value,
                        processed_count=len(eligible_paper_ids),
                        tbox_triples=load_result.tbox_triples,
                        seed_triples=load_result.seed_triples,
                        abox_triples=abox_triples,
                        total_triples_after=load_result.total_triples_after,
                    ),
                )

            return {
                "processed_count": len(eligible_paper_ids),
                "failed_count": 0,
                "message": message,
                "tbox_triples": load_result.tbox_triples,
                "seed_triples": load_result.seed_triples,
                "abox_triples": abox_triples,
                "total_triples_after": load_result.total_triples_after,
            }

        # FAILURE
        failed_message = (
            f"GraphDB loader failed ({error_type}/{error_code}): "
            f"{load_error}"
        )

        with scoped_log_context(**module_context):
            logger.error(
                failed_message,
                extra=build_event_extra(
                    event="stage6_graphdb_loader_workflow_failed",
                    status="failed",
                    execution_mode=execution_mode.value,
                    error_class=type(load_error).__name__ if load_error else "Unknown",
                    error_message=str(load_error) if load_error else "Unknown error",
                ),
            )

        return {
            "processed_count": 0,
            "failed_count": len(eligible_paper_ids),
            "message": failed_message,
            "tbox_triples": 0,
            "seed_triples": 0,
            "abox_triples": abox_triples,
            "total_triples_after": 0,
        }
