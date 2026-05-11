"""PDF parsing workflow orchestration glue for Stage 4."""

from __future__ import annotations

import hashlib
import multiprocessing
import subprocess
import threading
import time
from collections.abc import Mapping
from datetime import datetime, timezone

import psutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError, as_completed
from concurrent.futures.process import BrokenProcessPool
from itertools import islice
from typing import Any, Literal

from pydantic import BaseModel

from skg_pipeline.app.orchestrators.base_workflow import BaseWorkflow
from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.app.workflows.common.mode_query_policy import resolve_execution_mode
from skg_pipeline.config.loader import resolve_gdrive_storage_config
from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.contracts.models.raw_response_doc import RawResponseDocument
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.raw_response_repository import (
    RawResponseRepository,
)
from skg_pipeline.infrastructure.storage.adapters.gdrive import (
    GoogleDriveObjectStorageAdapter,
)
from skg_pipeline.infrastructure.storage.adapters.gdrive.gdrive_oauth_preflight import (
    ensure_gdrive_oauth_token_ready_for_process_pool,
)
from skg_pipeline.infrastructure.storage.adapters.local import LocalObjectStorageAdapter
from skg_pipeline.infrastructure.storage.ports.object_storage import ObjectStoragePort
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing import (
    DoclingPdfParserAdapter,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.worker import (
    PdfParsingWorker,
    _pdf_parsing_process_pool_cuda_pin_initializer,
    run_pdf_parsing_process_task,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.errors import (
    MarkdownStorageUploadError,
    PdfParseEmptyResultError,
    PdfParseEngineError,
    PdfStorageReadError,
)

logger = get_logger(__name__)


def _nvidia_smi_gpu_snapshot() -> dict[str, Any] | None:
    """End-of-run snapshot of GPU utilization via ``nvidia-smi`` (not time-averaged).

    Returns ``None`` when ``nvidia-smi`` is missing or the query fails (CPU-only hosts).
    """
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (FileNotFoundError, OSError):
        return None
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return None
    gpus: list[dict[str, Any]] = []
    utils: list[float] = []
    for raw_line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in raw_line.split(",")]
        if len(parts) < 4:
            continue
        try:
            util = float(parts[1]) if parts[1] else 0.0
        except ValueError:
            util = 0.0
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        gpus.append(
            {
                "index": idx,
                "utilization_gpu_pct": util,
                "memory_used_mb": float(parts[2]) if parts[2] else None,
                "memory_total_mb": float(parts[3]) if parts[3] else None,
            }
        )
        utils.append(util)
    if not gpus:
        return None
    return {
        "gpus": gpus,
        "util_mean_pct": round(sum(utils) / len(utils), 3),
        "sampling_basis": "end_of_run_snapshot",
    }


class _SystemCpuPeakTracker:
    """Sample system-wide CPU usage; track the peak seen during the workflow run.

    Uses ``psutil.cpu_percent(percpu=False)``: on Linux this is normalized so
    **100% means all logical CPUs were fully busy** (suitable for many-core
    Kaggle vCPU shapes). This is **not** the hottest single-core percentage.
    """

    def __init__(self, *, sample_interval_s: float = 0.35) -> None:
        self._sample_interval_s = max(0.05, float(sample_interval_s))
        self._stop = threading.Event()
        self._peak_pct: float = 0.0
        self._thread: threading.Thread | None = None
        self._error: str | None = None

    def start(self) -> None:
        def _run() -> None:
            try:
                psutil.cpu_percent(interval=None)
                while not self._stop.is_set():
                    pct = float(
                        psutil.cpu_percent(interval=self._sample_interval_s)
                    )
                    if self._stop.is_set():
                        break
                    self._peak_pct = max(self._peak_pct, pct)
            except Exception as exc:  # pragma: no cover - defensive
                self._error = f"{type(exc).__name__}: {exc}"

        self._thread = threading.Thread(
            target=_run,
            name="pdf_parsing_cpu_peak_sampler",
            daemon=True,
        )
        self._thread.start()

    def stop_and_collect(self) -> dict[str, Any] | None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._sample_interval_s + 3.0)
        if self._error is not None:
            return None
        try:
            tail = float(psutil.cpu_percent(interval=0.1))
            self._peak_pct = max(self._peak_pct, tail)
        except Exception:
            pass
        logical = psutil.cpu_count(logical=True)
        return {
            "cpu_peak_system_wide_pct": round(self._peak_pct, 3),
            "logical_cpu_count": int(logical) if logical is not None else 0,
            "sampling_basis": "peak_over_interval_samples_system_wide",
            "sample_interval_s": round(self._sample_interval_s, 3),
        }


def _ipc_timing_for_log(result: Mapping[str, Any]) -> dict[str, Any]:
    """Fields derived from process IPC ``phase_timing_ms`` (wall-clock queue wait)."""

    timing = result.get("phase_timing_ms")
    if not isinstance(timing, Mapping):
        return {}
    queue_wait = timing.get("queue_wait")
    if not isinstance(queue_wait, int):
        return {}
    return {
        "ipc_queue_wait_ms": queue_wait,
        "ipc_queue_wait_clock_basis": "wall_time_ns",
    }


class ProcessTimeoutError(RuntimeError):
    """Raised when a process-pool task exceeds workflow timeout."""


class ProcessPoolBrokenError(RuntimeError):
    """Raised when process pool becomes unavailable mid-run."""


class PdfParsingWorkflow(BaseWorkflow):
    """Coordinate projections, parsing worker execution, and persistence writes."""

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        paper_repo: PaperRepository,
        raw_repo: RawResponseRepository,
        storage: ObjectStoragePort | None = None,
        shutdown: ShutdownCoordinator | None = None,
    ) -> None:
        self.runtime_config = runtime_config
        self.paper_repo = paper_repo
        self.raw_repo = raw_repo
        self.storage = storage or self._build_storage_adapter()
        self.shutdown = shutdown

    def _shutdown_requested(self) -> bool:
        return self.shutdown is not None and self.shutdown.is_shutdown_requested()

    @staticmethod
    def _merge_config_defaults(
        defaults: Mapping[str, Any],
        overrides: Mapping[str, Any],
    ) -> dict[str, Any]:
        merged: dict[str, Any] = dict(defaults)
        for key, value in overrides.items():
            base_value = merged.get(key)
            if isinstance(base_value, Mapping) and isinstance(value, Mapping):
                merged[key] = PdfParsingWorkflow._merge_config_defaults(base_value, value)
                continue
            merged[key] = value
        return merged

    @staticmethod
    def _materialize_stage_defaults(stage_payload: Any) -> dict[str, Any]:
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

    @staticmethod
    def _build_query_filter(
        *,
        job_id: str | None,
        execution_mode: ExecutionMode,
    ) -> dict[str, Any]:
        """Build query filter per PESSM-00 §4.2 (PESSM-only, no legacy fallback).

        RUN / CONTINUE:
            Selects papers where ``module_completion`` is not True and no
            TERMINAL failure exists. ``$ne: True`` on an absent key evaluates
            to True (MongoDB treats missing fields as not-equal), so both
            unprocessed papers and TRANSIENT-failed papers are selected.

        REPROCESS:
            Uses only invariants — control-plane already reset by orchestrator.
        """
        base_invariants = {
            "audit.job_id": job_id,
            "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
            "artifacts.pdf": {"$exists": True},
        }
        if execution_mode == ExecutionMode.REPROCESS:
            return base_invariants

        return {
            **base_invariants,
            "governance.module_completion.pdf_parsing": {"$ne": True},
            "governance.module_failures.pdf_parsing.error_type": {"$ne": "TERMINAL"},
        }

    @staticmethod
    def _mode_policy_label(execution_mode: ExecutionMode) -> str:
        """Expose query policy branch for audit/debug logs.

        Returns:
            ``"reprocess_job_scope_only"`` for REPROCESS mode,
            ``"forward_pending_parsing"`` for RUN/CONTINUE (PESSM-only).
        """
        if execution_mode == ExecutionMode.REPROCESS:
            return "reprocess_job_scope_only"
        return "forward_pending_parsing"

    @staticmethod
    def _classify_error(exc: Exception) -> tuple[Literal["TRANSIENT", "TERMINAL"], str]:
        """Classify worker error as TRANSIENT or TERMINAL per design spec §10.

        Args:
            exc: The caught exception from worker or infrastructure.

        Returns:
            Tuple of (error_type, error_code).
        """
        exc_msg = str(exc).lower()

        # PdfStorageReadError: check for 404/not-found
        if isinstance(exc, PdfStorageReadError):
            if any(kw in exc_msg for kw in ["not found", "404", "no such file"]):
                return ("TERMINAL", "PDF_STORAGE_MISSING")
            return ("TRANSIENT", "PDF_STORAGE_READ")

        # PdfParseEngineError: check for resource contention
        if isinstance(exc, PdfParseEngineError):
            if any(kw in exc_msg for kw in ["cuda", "oom", "out of memory", "memory"]):
                return ("TRANSIENT", "PDF_PARSE_RESOURCE")
            return ("TERMINAL", "PDF_PARSE_ENGINE")

        # PdfParseEmptyResultError: always TERMINAL
        if isinstance(exc, PdfParseEmptyResultError):
            return ("TERMINAL", "PDF_PARSE_EMPTY")

        # MarkdownStorageUploadError: always TRANSIENT
        if isinstance(exc, MarkdownStorageUploadError):
            return ("TRANSIENT", "MD_STORAGE_UPLOAD")

        # ProcessTimeoutError: always TRANSIENT
        if isinstance(exc, ProcessTimeoutError):
            return ("TRANSIENT", "PROCESS_TIMEOUT")

        # Generic/unexpected: TRANSIENT (conservative — allow retry)
        return ("TRANSIENT", "PDF_PARSE_UNKNOWN")

    @staticmethod
    def _patch_control_plane(
        paper_id: str,
        status: Literal["success", "transient", "terminal"],
        error_details: dict | None = None,
    ) -> dict[str, Any]:
        """Build per-paper control-plane patch as flat dot-notation dict.

        CRITICAL: ALL keys MUST be flat dot-notation. NEVER use nested dicts.
        See design spec §8 for canonical patch shapes.

        Args:
            paper_id: Paper identifier (for logging, not in output).
            status: One of ``"success"``, ``"transient"``, ``"terminal"``.
            error_details: Required for ``"transient"`` and ``"terminal"``.

        Returns:
            Flat dict with dot-notation governance keys.
        """
        if status == "success":
            return {
                "governance.module_completion.pdf_parsing": True,
            }

        now = datetime.now(timezone.utc)
        details = error_details or {}
        error_type = details.get("error_type", "TRANSIENT")
        error_code = details.get("error_code", "UNKNOWN")

        base_failure = {
            "governance.module_failures.pdf_parsing.error_type": error_type,
            "governance.module_failures.pdf_parsing.error_code": error_code,
            "governance.module_failures.pdf_parsing.message": str(details.get("message", "")),
            "governance.module_failures.pdf_parsing.failed_at": now,
            "governance.module_failures.pdf_parsing.attempt_count": int(details.get("attempt_count", 1)),
        }

        if status == "transient":
            return {
                "governance.module_completion.pdf_parsing": False,
                **base_failure,
            }

        if status == "terminal":
            return {
                "governance.module_completion.pdf_parsing": True,
                **base_failure,
            }

        raise ValueError(f"Unknown status: {status}")

    @staticmethod
    def _projection_to_worker_payload(paper: Mapping[str, Any]) -> dict[str, Any]:
        core = paper.get("core") if isinstance(paper.get("core"), Mapping) else {}
        venue = core.get("venue") if isinstance(core.get("venue"), Mapping) else {}
        artifacts = (
            paper.get("artifacts") if isinstance(paper.get("artifacts"), Mapping) else {}
        )
        pdf = artifacts.get("pdf") if isinstance(artifacts.get("pdf"), Mapping) else {}
        metadata = pdf.get("metadata") if isinstance(pdf.get("metadata"), Mapping) else {}
        return {
            "paper_id": str(paper.get("paper_id") or ""),
            "primary_source": core.get("primary_source"),
            "venue_name": venue.get("name"),
            "venue_track": venue.get("track"),
            "publication_year": core.get("publication_year"),
            "split_mode": metadata.get("split_mode"),
        }

    @staticmethod
    def _response_id(*, job_id: str | None, paper_id: str) -> str:
        job_token = str(job_id or "unknown_job")
        # Deterministic short identifier for idempotent upsert keying (not for security use).
        paper_hash8 = hashlib.sha1(paper_id.encode("utf-8")).hexdigest()[:8]  # noqa: S324
        return f"pdf_parsing_{job_token}_{paper_hash8}"

    def _ipc_storage_spec(self) -> dict[str, Any]:
        """Picklable storage configuration for process-pool workers (adapter rebuilt in child)."""

        storage_cfg = self.runtime_config.storage
        if storage_cfg.backend == "gdrive":
            resolved = resolve_gdrive_storage_config(
                storage_cfg,
                runtime_config=self.runtime_config,
            )
            return {
                "backend": "gdrive",
                "oauth_client_secret_path": str(resolved.oauth_client_secret_path),
                "folder_id": str(resolved.folder_id),
                "token_path": str(resolved.token_path),
                "allow_interactive_auth": bool(resolved.allow_interactive_auth),
            }
        return {
            "backend": "local",
            "root_dir": str(storage_cfg.local.root_dir),
        }

    def _build_storage_adapter(self) -> ObjectStoragePort:
        if self.runtime_config.storage.backend == "gdrive":
            gdrive_cfg = resolve_gdrive_storage_config(
                self.runtime_config.storage,
                runtime_config=self.runtime_config,
            )
            return GoogleDriveObjectStorageAdapter(
                oauth_client_secret_path=gdrive_cfg.oauth_client_secret_path,
                folder_id=gdrive_cfg.folder_id,
                token_path=gdrive_cfg.token_path,
                allow_interactive_auth=gdrive_cfg.allow_interactive_auth,
            )
        return LocalObjectStorageAdapter(base_dir=self.runtime_config.storage.local.root_dir)

    @staticmethod
    def _iter_micro_batches(
        cursor: Any,
        *,
        batch_size: int,
    ) -> Any:
        iterator = iter(cursor)
        while True:
            batch = list(islice(iterator, batch_size))
            if not batch:
                break
            yield batch

    def execute(
        self,
        job_id: str | None,
        run_id: str,
        config: dict,
    ) -> dict[str, Any]:
        """Execute the PDF parsing workflow for the given job/run.

        Args:
            job_id: Job identifier for query filtering.
            run_id: Run identifier for provenance.
            config: Runtime configuration overrides.

        Returns:
            Dict with keys:
                processed_count: Number of papers successfully parsed.
                failed_count: Number of papers with failures (TRANSIENT + TERMINAL).
                message: Human-readable summary string.
                wall_seconds: Wall-clock seconds elapsed.
                goodput_ppm: Goodput (processed only) per minute.
                throughput_ppm: Throughput (processed + failed) per minute.
                failure_rate: Ratio of failed_count to attempted_finishes.
                interrupted: True if the run was interrupted by shutdown.
                shutdown_reason: Reason string if interrupted.
                cpu/cpu/gpu snapshot fields when available.
        """
        runtime_defaults = self._materialize_stage_defaults(
            self.runtime_config.stages.artifact.pdf_parsing
        )
        effective_config = self._merge_config_defaults(runtime_defaults, config or {})
        mode = resolve_execution_mode(effective_config)
        mode_policy = self._mode_policy_label(mode)

        # --- Enabled guard ---
        # Default True: PDF parsing is a core stage that runs unless explicitly disabled.
        # (Cf. CSO enrichment which defaults to False as an optional enrichment stage.)
        if not effective_config.get("enabled", True):
            logger.info(
                "pdf_parsing workflow skipped — module disabled by config.",
                extra=build_event_extra(
                    event="stage4_pdf_parsing_skipped",
                    status="skipped",
                    reason="disabled_by_config",
                    execution_mode=mode.value,
                ),
            )
            return {
                "processed_count": 0,
                "failed_count": 0,
                "message": "skipped: disabled by config",
            }

        query_filter = self._build_query_filter(job_id=job_id, execution_mode=mode)
        parser_engine = str(effective_config.get("parser_engine", "docling")).strip().lower()
        if parser_engine != "docling":
            raise ValueError("parser_engine currently supports only 'docling' in this phase.")

        run_wall_start = time.perf_counter()
        cpu_peak_tracker = _SystemCpuPeakTracker()
        cpu_peak_tracker.start()

        projection_fields = [
            "paper_id",
            "core.primary_source",
            "core.venue.name",
            "core.venue.track",
            "core.publication_year",
            "artifacts.pdf.metadata.split_mode",
            "governance.module_completion.pdf_parsing",
            "governance.module_failures.pdf_parsing",
            "governance.module_failures.quality_gate.error_type",
        ]
        projection_page_size = max(1, int(effective_config.get("batch_size", 100)))
        concurrency_batch_size = int(effective_config.get("concurrency_batch_size", 25))
        configured_workers = max(1, int(effective_config.get("workers", 1)))
        docling_mode = str(
            effective_config.get("docling_concurrency_mode", "safe_thread_local")
        ).strip().lower()
        docling_max_workers = max(1, int(effective_config.get("docling_max_workers", 4)))
        workers = configured_workers
        if parser_engine == "docling":
            if docling_mode == "serial_safe":
                workers = 1
            elif docling_mode == "safe_thread_local":
                # Keep thread mode as explicit fallback-only to avoid unstable
                # multi-thread Docling runs on this host profile.
                workers = 1
                logger.warning(
                    "pdf_parsing safe_thread_local mode is deprecated and fallback-only.",
                    extra=build_event_extra(
                        event="stage4_pdf_parsing_thread_mode_deprecated",
                        status="warning",
                        parser_engine=parser_engine,
                        configured_workers=configured_workers,
                        effective_workers=workers,
                        docling_concurrency_mode=docling_mode,
                        docling_max_workers=docling_max_workers,
                    ),
                )
            else:
                workers = min(configured_workers, docling_max_workers)
            if workers != configured_workers:
                logger.warning(
                    "pdf_parsing adjusted workers using docling concurrency policy.",
                    extra=build_event_extra(
                        event="stage4_pdf_parsing_concurrency_adjusted",
                        status="warning",
                        parser_engine=parser_engine,
                        configured_workers=configured_workers,
                        effective_workers=workers,
                        docling_concurrency_mode=docling_mode,
                        docling_max_workers=docling_max_workers,
                    ),
                )
        module_context = {
            "pipeline_run_id": run_id,
            "stage": "artifact_processing",
            "module_name": "pdf_parsing",
            "job_id": job_id,
        }
        with scoped_log_context(**module_context):
            logger.info(
                "pdf_parsing run started.",
                    extra=build_event_extra(
                        event="stage4_pdf_parsing_started",
                        status="started",
                        papers_total=None,
                        execution_mode=mode.value,
                        mode_policy=mode_policy,
                        batch_size=int(effective_config.get("batch_size", 100)),
                        workers=workers,
                        batch_index=0,
                        submitted_count=0,
                        completed_count=0,
                    ),
            )

        do_ocr = bool(effective_config.get("do_ocr", False))
        do_table_structure = bool(effective_config.get("do_table_structure", True))
        accelerator_device = str(
            effective_config.get("accelerator_device", "cpu")
        ).strip().lower()
        accelerator_num_threads_raw = effective_config.get("accelerator_num_threads")
        accelerator_num_threads = (
            int(accelerator_num_threads_raw)
            if accelerator_num_threads_raw is not None
            else None
        )
        _raw_cuda_pin = effective_config.get("process_cuda_device_ids")
        process_cuda_device_ids: list[int] | None = None
        if isinstance(_raw_cuda_pin, list) and _raw_cuda_pin:
            process_cuda_device_ids = [int(x) for x in _raw_cuda_pin]
        storage_path_template = str(effective_config.get("storage_path_template", ""))
        parse_parts = list(effective_config.get("parse_parts", ["p1", "rest"]))
        process_task_timeout_seconds = float(
            effective_config.get("process_task_timeout_seconds", 180.0)
        )
        shutdown_drain_timeout_seconds = float(
            effective_config.get("shutdown_drain_timeout_seconds", 300.0)
        )
        process_start_method = str(effective_config.get("process_start_method", "spawn")).strip()
        failure_rate_degrade_threshold = float(
            effective_config.get("failure_rate_degrade_threshold", 0.5)
        )
        allow_auto_degrade = bool(effective_config.get("allow_auto_degrade", True))
        use_process_pool = docling_mode == "process_pool_safe"
        if process_cuda_device_ids and not use_process_pool:
            logger.warning(
                "pdf_parsing process_cuda_device_ids ignored (requires process_pool_safe).",
                extra=build_event_extra(
                    event="stage4_pdf_parsing_cuda_pin_ignored",
                    status="warning",
                    process_cuda_device_ids=process_cuda_device_ids,
                    docling_concurrency_mode=docling_mode,
                ),
            )
            process_cuda_device_ids = None
        if process_cuda_device_ids and accelerator_device != "cuda":
            logger.warning(
                "pdf_parsing process_cuda_device_ids ignored (requires accelerator_device=cuda).",
                extra=build_event_extra(
                    event="stage4_pdf_parsing_cuda_pin_ignored",
                    status="warning",
                    process_cuda_device_ids=process_cuda_device_ids,
                    accelerator_device=accelerator_device,
                ),
            )
            process_cuda_device_ids = None
        logger.info(
            "pdf_parsing CUDA pin configuration resolved.",
            extra=build_event_extra(
                event="stage4_pdf_parsing_cuda_pin_resolved",
                status="started",
                process_cuda_device_ids=process_cuda_device_ids,
                use_process_pool=use_process_pool,
                accelerator_device=accelerator_device,
            ),
        )
        ipc_storage_spec: dict[str, Any] | None = None
        if use_process_pool:
            ipc_storage_spec = self._ipc_storage_spec()
            if ipc_storage_spec.get("backend") == "gdrive":
                ensure_gdrive_oauth_token_ready_for_process_pool(
                    token_path=str(ipc_storage_spec["token_path"]),
                    oauth_client_secret_path=str(
                        ipc_storage_spec["oauth_client_secret_path"]
                    ),
                    allow_interactive_auth=bool(
                        ipc_storage_spec.get("allow_interactive_auth", False)
                    ),
                )
        parser_local = threading.local()
        parser_init_lock = threading.Lock()
        parser_init_count = 0

        processed_count = 0
        failed_count = 0
        submitted_count = 0
        completed_count = 0
        papers_total = 0
        paper_index_by_id: dict[str, int] = {}
        degrade_activated = False

        def _get_thread_local_worker() -> PdfParsingWorker:
            nonlocal parser_init_count
            existing_worker = getattr(parser_local, "worker", None)
            if existing_worker is not None:
                return existing_worker
            parser = DoclingPdfParserAdapter(
                do_ocr=do_ocr,
                do_table_structure=do_table_structure,
                accelerator_device=accelerator_device,  # type: ignore[arg-type]
                accelerator_num_threads=accelerator_num_threads,
            )
            worker = PdfParsingWorker(
                parser=parser,
                storage=self.storage,
                storage_path_template=storage_path_template,
                parse_parts=parse_parts,
            )
            parser_local.worker = worker
            with parser_init_lock:
                parser_init_count += 1
                current_count = parser_init_count
            logger.info(
                "pdf_parsing parser initialized for worker thread.",
                extra=build_event_extra(
                    event="stage4_pdf_parsing_parser_initialized",
                    status="started",
                    parser_engine=parser_engine,
                    parser_init_count=current_count,
                    thread_name=threading.current_thread().name,
                ),
            )
            return worker

        def _process_single_paper(paper: Mapping[str, Any]) -> dict[str, Any]:
            projection = self._projection_to_worker_payload(paper)
            projection["database_name"] = self.runtime_config.mongodb.database
            return _process_single_projection(projection)

        def _process_single_projection(projection: Mapping[str, Any]) -> dict[str, Any]:
            paper_id = str(projection.get("paper_id") or "")
            response_id = self._response_id(job_id=job_id, paper_id=paper_id)
            worker = _get_thread_local_worker()

            is_success = False
            artifact_payload: dict[str, Any] | None = None
            raw_payload: dict[str, Any] | None = None
            error_details: str | None = None

            try:
                artifact_ref, raw_payload = worker.process_paper(projection)
                artifact_payload = artifact_ref.model_dump(mode="json")
                is_success = True
            except Exception as exc:
                error_details = f"{type(exc).__name__}: {exc}"

            return {
                "paper_id": paper_id,
                "projection": projection,
                "response_id": response_id,
                "is_success": is_success,
                "artifact_payload": artifact_payload,
                "raw_payload": raw_payload,
                "error_details": error_details,
            }

        def _process_result(
            *,
            result: dict[str, Any],
            batch_index: int,
            raw_response_buffer: list[RawResponseDocument],
            patch_payload_buffer: list[dict[str, Any]],
        ) -> None:
            nonlocal processed_count, failed_count, completed_count
            paper_id = str(result["paper_id"])
            projection = result["projection"]
            response_id = str(result["response_id"])
            is_success = bool(result["is_success"])
            artifact_payload = result["artifact_payload"]
            raw_payload = result["raw_payload"]
            error_details = result["error_details"]
            completed_count += 1
            paper_index = paper_index_by_id.get(paper_id, completed_count)

            governance_patch: dict[str, Any] | None = None

            with scoped_log_context(**module_context, paper_id=paper_id):
                if is_success:
                    processed_count += 1
                    governance_patch = PdfParsingWorkflow._patch_control_plane(
                        paper_id=paper_id,
                        status="success",
                    )
                    logger.info(
                        "pdf_parsing completed paper %s/%s (paper_id=%s).",
                        paper_index,
                        papers_total,
                        paper_id,
                        extra=build_event_extra(
                            event="stage4_pdf_parsing_paper_completed",
                            status="completed",
                            paper_index=paper_index,
                            papers_total=papers_total,
                            effective_parts=(raw_payload or {}).get("effective_parts"),
                            total_parse_duration_ms=(raw_payload or {}).get(
                                "total_parse_duration_ms"
                            ),
                            workers=workers,
                            batch_index=batch_index,
                            submitted_count=submitted_count,
                            completed_count=completed_count,
                            **_ipc_timing_for_log(result),
                        ),
                    )
                else:
                    error_class = "RuntimeError"
                    error_message = str(error_details or "")
                    if isinstance(error_details, str) and ":" in error_details:
                        error_class, error_message = error_details.split(":", maxsplit=1)
                        error_class = error_class.strip()
                        error_message = error_message.strip()

                    # Reconstruct exception for classification
                    exc_for_classify: BaseException
                    for exc_type in (
                        PdfStorageReadError,
                        PdfParseEngineError,
                        PdfParseEmptyResultError,
                        MarkdownStorageUploadError,
                        ProcessTimeoutError,
                    ):
                        if error_class == exc_type.__name__:
                            exc_for_classify = exc_type(error_message)
                            break
                    else:
                        exc_for_classify = Exception(error_message)

                    error_type, error_code = PdfParsingWorkflow._classify_error(
                        exc_for_classify
                    )

                    # Emit classification debug event for monitoring
                    logger.debug(
                        "pdf_parsing error classified for paper %s.",
                        paper_id,
                        extra=build_event_extra(
                            event="stage4_pdf_parsing_classification",
                            status="debug",
                            paper_id=paper_id,
                            error_class=error_class,
                            error_type=error_type,
                            error_code=error_code,
                        ),
                    )

                    failed_count += 1

                    governance_patch = PdfParsingWorkflow._patch_control_plane(
                        paper_id=paper_id,
                        status="terminal" if error_type == "TERMINAL" else "transient",
                        error_details={
                            "error_type": error_type,
                            "error_code": error_code,
                            "message": error_message,
                        },
                    )

                    logger.warning(
                        "pdf_parsing failed paper %s/%s (paper_id=%s).",
                        paper_index,
                        papers_total,
                        paper_id,
                        extra=build_event_extra(
                            event="stage4_pdf_parsing_paper_failed",
                            status="failed",
                            paper_index=paper_index,
                            papers_total=papers_total,
                            error_class=error_class,
                            error_message=error_message,
                            error_type=error_type,
                            error_code=error_code,
                            error_details=error_details,
                            workers=workers,
                            batch_index=batch_index,
                            submitted_count=submitted_count,
                            completed_count=completed_count,
                            **_ipc_timing_for_log(result),
                        ),
                    )
                    if use_process_pool:
                        logger.warning(
                            "pdf_parsing process task failed.",
                            extra=build_event_extra(
                                event="stage4_pdf_parsing_process_task_failed",
                                status="failed",
                                paper_id=paper_id,
                                paper_index=paper_index,
                                papers_total=papers_total,
                                error_class=error_class,
                                error_message=error_message,
                                error_type=error_type,
                                error_code=error_code,
                                error_details=error_details,
                                workers=workers,
                                batch_index=batch_index,
                                submitted_count=submitted_count,
                                completed_count=completed_count,
                                process_task_timeout_seconds=process_task_timeout_seconds,
                                **_ipc_timing_for_log(result),
                            ),
                        )

            raw_doc = RawResponseDocument(
                _id=response_id,
                job_id=str(job_id or ""),
                run_id=run_id,
                source_type="local_model",
                source_name=parser_engine,
                request_payload={
                    "parser_engine": parser_engine,
                    "do_ocr": do_ocr,
                    "do_table_structure": do_table_structure,
                    "parse_parts_requested": parse_parts,
                    "source_split_mode": projection.get("split_mode"),
                },
                response_payload=raw_payload,
                is_success=is_success,
                error_details=error_details,
            )
            raw_response_buffer.append(raw_doc)

            blocks: dict[str, Any] = {
                "artifacts.raw_references.pdf_parsing": response_id,
            }
            if artifact_payload is not None:
                blocks["artifacts.markdown"] = artifact_payload
            if governance_patch is not None:
                blocks.update(governance_patch)

            patch_payload_buffer.append({"paper_id": paper_id, "blocks": blocks})

        def _drain_serial_batch(
            projections: list[dict[str, Any]],
            *,
            batch_index: int,
            raw_response_buffer: list[RawResponseDocument],
            patch_payload_buffer: list[dict[str, Any]],
        ) -> None:
            nonlocal submitted_count
            for projection in projections:
                submitted_count += 1
                _process_result(
                    result=_process_single_projection(projection),
                    batch_index=batch_index,
                    raw_response_buffer=raw_response_buffer,
                    patch_payload_buffer=patch_payload_buffer,
                )

        last_batch_index = 0
        executor_context: ThreadPoolExecutor | ProcessPoolExecutor
        if use_process_pool:
            mp_ctx = multiprocessing.get_context(process_start_method)
            if process_cuda_device_ids:
                slot = mp_ctx.Value("i", 0)
                executor_context = ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=mp_ctx,
                    initializer=_pdf_parsing_process_pool_cuda_pin_initializer,
                    initargs=(tuple(process_cuda_device_ids), slot),
                )
            else:
                executor_context = ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=mp_ctx,
                )
        else:
            executor_context = ThreadPoolExecutor(max_workers=workers)
        with executor_context as executor:
            pipeline_interrupted = False
            last_seen_id: Any | None = None
            page_index = 0
            while True:
                if self._shutdown_requested():
                    pipeline_interrupted = True
                    break
                page = self.paper_repo.find_projection_page(
                    query_filter=query_filter,
                    fields=projection_fields,
                    page_size=projection_page_size,
                    last_seen_id=last_seen_id,
                )
                if not page:
                    break
                page_index += 1
                last_seen_id = page[-1].get("_id")
                for batch in self._iter_micro_batches(
                    page,
                    batch_size=concurrency_batch_size,
                ):
                    batch_index = last_batch_index + 1
                    last_batch_index = batch_index
                    futures = {}
                    projection_by_future: dict[Any, dict[str, Any]] = {}
                    submit_monotonic_by_future: dict[Any, float] = {}
                    serial_projections: list[dict[str, Any]] = []
                    batch_stop = False
                    for paper in batch:
                        if self._shutdown_requested():
                            batch_stop = True
                            break
                        papers_total += 1
                        projection = self._projection_to_worker_payload(paper)
                        projection["database_name"] = self.runtime_config.mongodb.database
                        paper_id = str(projection.get("paper_id") or "")
                        paper_index_by_id[paper_id] = papers_total
                        with scoped_log_context(**module_context, paper_id=paper_id):
                            logger.info(
                                "pdf_parsing processing paper %s/%s (paper_id=%s).",
                                papers_total,
                                papers_total,
                                paper_id,
                                extra=build_event_extra(
                                    event="stage4_pdf_parsing_paper_started",
                                    status="started",
                                    paper_index=papers_total,
                                    papers_total=papers_total,
                                    workers=workers,
                                    batch_index=batch_index,
                                    submitted_count=submitted_count + 1,
                                    completed_count=completed_count,
                                ),
                            )
                        if use_process_pool and not degrade_activated:
                            future = executor.submit(
                                run_pdf_parsing_process_task,
                                projection=projection,
                                job_id=job_id,
                                storage_spec=ipc_storage_spec,
                                storage_path_template=storage_path_template,
                                parse_parts=parse_parts,
                                do_ocr=do_ocr,
                                do_table_structure=do_table_structure,
                                accelerator_device=accelerator_device,
                                accelerator_num_threads=accelerator_num_threads,
                                submit_wall_time_ns=time.time_ns(),
                            )
                        elif use_process_pool:
                            serial_projections.append(projection)
                            continue
                        else:
                            future = executor.submit(_process_single_paper, paper)
                        futures[future] = paper_id
                        projection_by_future[future] = projection
                        submit_monotonic_by_future[future] = time.monotonic()
                        submitted_count += 1

                    raw_response_buffer: list[RawResponseDocument] = []
                    patch_payload_buffer: list[dict[str, Any]] = []
                    broken_pool = False
                    degrade_remaining_projections: list[dict[str, Any]] = []
                    pending_futures = set(futures.keys())
                    shutdown_drain_deadline: float | None = None
                    completion_poll_interval_seconds = 1.0
                    def _mark_pending_shutdown_drain_timeout_failures() -> None:
                        for pending_future in list(pending_futures):
                            projection = projection_by_future[pending_future]
                            paper_id = str(projection.get("paper_id") or "")
                            pending_future.cancel()
                            timeout_exc = ProcessTimeoutError(
                                f"task exceeded {shutdown_drain_timeout_seconds}s"
                            )
                            logger.warning(
                                (
                                    "pdf_parsing shutdown drain timeout waiting for committed "
                                    "process task."
                                ),
                                extra=build_event_extra(
                                    event="stage4_pdf_parsing_shutdown_drain_future_timeout",
                                    status="warning",
                                    paper_id=paper_id,
                                    shutdown_drain_timeout_seconds=shutdown_drain_timeout_seconds,
                                ),
                            )
                            _process_result(
                                result={
                                    "paper_id": paper_id,
                                    "projection": projection,
                                    "response_id": self._response_id(
                                        job_id=job_id,
                                        paper_id=paper_id,
                                    ),
                                    "is_success": False,
                                    "artifact_payload": None,
                                    "raw_payload": None,
                                    "error_details": (
                                        f"{type(timeout_exc).__name__}: {timeout_exc}"
                                    ),
                                },
                                batch_index=batch_index,
                                raw_response_buffer=raw_response_buffer,
                                patch_payload_buffer=patch_payload_buffer,
                            )
                            pending_futures.discard(pending_future)

                    while pending_futures:
                        if (
                            shutdown_drain_deadline is None
                            and self._shutdown_requested()
                        ):
                            shutdown_drain_deadline = (
                                time.monotonic() + shutdown_drain_timeout_seconds
                            )
                        timeout_seconds = completion_poll_interval_seconds
                        if shutdown_drain_deadline is not None:
                            remaining = shutdown_drain_deadline - time.monotonic()
                            if remaining <= 0:
                                _mark_pending_shutdown_drain_timeout_failures()
                                break
                            timeout_seconds = min(timeout_seconds, remaining)
                        now_monotonic = time.monotonic()
                        timed_out_futures = [
                            future
                            for future in list(pending_futures)
                            if (
                                not future.done()
                                and now_monotonic
                                - submit_monotonic_by_future.get(future, now_monotonic)
                                >= process_task_timeout_seconds
                            )
                        ]
                        for timed_out_future in timed_out_futures:
                            projection = projection_by_future[timed_out_future]
                            paper_id = str(projection.get("paper_id") or "")
                            timed_out_future.cancel()
                            timeout_exc = ProcessTimeoutError(
                                f"task exceeded {process_task_timeout_seconds}s"
                            )
                            _process_result(
                                result={
                                    "paper_id": paper_id,
                                    "projection": projection,
                                    "response_id": self._response_id(
                                        job_id=job_id,
                                        paper_id=paper_id,
                                    ),
                                    "is_success": False,
                                    "artifact_payload": None,
                                    "raw_payload": None,
                                    "error_details": (
                                        f"{type(timeout_exc).__name__}: {timeout_exc}"
                                    ),
                                },
                                batch_index=batch_index,
                                raw_response_buffer=raw_response_buffer,
                                patch_payload_buffer=patch_payload_buffer,
                            )
                            pending_futures.discard(timed_out_future)
                        if not pending_futures:
                            break
                        processed_any_future = False
                        try:
                            completed_futures = as_completed(
                                pending_futures,
                                timeout=timeout_seconds,
                            )
                            for future in completed_futures:
                                if future not in pending_futures:
                                    continue
                                processed_any_future = True
                                pending_futures.discard(future)
                                try:
                                    result = future.result()
                                except TimeoutError:
                                    projection = projection_by_future[future]
                                    paper_id = str(projection.get("paper_id") or "")
                                    timeout_exc = ProcessTimeoutError(
                                        f"task exceeded {process_task_timeout_seconds}s"
                                    )
                                    result = {
                                        "paper_id": paper_id,
                                        "projection": projection,
                                        "response_id": self._response_id(
                                            job_id=job_id,
                                            paper_id=paper_id,
                                        ),
                                        "is_success": False,
                                        "artifact_payload": None,
                                        "raw_payload": None,
                                        "error_details": (
                                            f"{type(timeout_exc).__name__}: {timeout_exc}"
                                        ),
                                    }
                                except KeyboardInterrupt as exc:
                                    if not self._shutdown_requested():
                                        raise
                                    pipeline_interrupted = True
                                    projection = projection_by_future[future]
                                    paper_id = str(projection.get("paper_id") or "")
                                    interruption_error = (
                                        f"{type(exc).__name__}: worker interrupted during shutdown"
                                    )
                                    logger.warning(
                                        "pdf_parsing worker interrupted during cooperative shutdown.",
                                        extra=build_event_extra(
                                            event="stage4_pdf_parsing_worker_interrupted_on_shutdown",
                                            status="warning",
                                            paper_id=paper_id,
                                            batch_index=batch_index,
                                            workers=workers,
                                            submitted_count=submitted_count,
                                            completed_count=completed_count,
                                        ),
                                    )
                                    result = {
                                        "paper_id": paper_id,
                                        "projection": projection,
                                        "response_id": self._response_id(
                                            job_id=job_id,
                                            paper_id=paper_id,
                                        ),
                                        "is_success": False,
                                        "artifact_payload": None,
                                        "raw_payload": None,
                                        "error_details": interruption_error,
                                    }
                                except BrokenProcessPool as exc:
                                    broken_pool = True
                                    broken_error = ProcessPoolBrokenError(str(exc))
                                    trigger_degrade = allow_auto_degrade and use_process_pool
                                    logger.error(
                                        "pdf_parsing process pool broken during batch execution.",
                                        extra=build_event_extra(
                                            event="stage4_pdf_parsing_process_pool_broken",
                                            status="failed",
                                            batch_index=batch_index,
                                            workers=workers,
                                            submitted_count=submitted_count,
                                            completed_count=completed_count,
                                            error_details=f"{type(broken_error).__name__}: {broken_error}",
                                            allow_auto_degrade=allow_auto_degrade,
                                            degrade_triggered=trigger_degrade,
                                        ),
                                    )
                                    projection = projection_by_future[future]
                                    if trigger_degrade:
                                        degrade_activated = True
                                        degrade_remaining_projections.append(projection)
                                    else:
                                        _process_result(
                                            result={
                                                "paper_id": str(projection.get("paper_id") or ""),
                                                "projection": projection,
                                                "response_id": self._response_id(
                                                    job_id=job_id,
                                                    paper_id=str(projection.get("paper_id") or ""),
                                                ),
                                                "is_success": False,
                                                "artifact_payload": None,
                                                "raw_payload": None,
                                                "error_details": (
                                                    f"{type(broken_error).__name__}: {broken_error}"
                                                ),
                                            },
                                            batch_index=batch_index,
                                            raw_response_buffer=raw_response_buffer,
                                            patch_payload_buffer=patch_payload_buffer,
                                        )
                                    break
                                _process_result(
                                    result=result,
                                    batch_index=batch_index,
                                    raw_response_buffer=raw_response_buffer,
                                    patch_payload_buffer=patch_payload_buffer,
                                )
                                if (
                                    use_process_pool
                                    and allow_auto_degrade
                                    and not degrade_activated
                                    and completed_count > 0
                                    and (failed_count / completed_count)
                                    >= failure_rate_degrade_threshold
                                ):
                                    degrade_activated = True
                                    break
                        except TimeoutError:
                            if shutdown_drain_deadline is None:
                                # Polling timeout before shutdown request: keep waiting.
                                continue
                            if time.monotonic() < shutdown_drain_deadline:
                                continue
                            _mark_pending_shutdown_drain_timeout_failures()
                            break
                        except KeyboardInterrupt:
                            if not self._shutdown_requested():
                                raise
                            pipeline_interrupted = True
                            if shutdown_drain_deadline is None:
                                shutdown_drain_deadline = (
                                    time.monotonic() + shutdown_drain_timeout_seconds
                                )
                            continue
                        if not processed_any_future:
                            if shutdown_drain_deadline is None:
                                # Defensive guard for mocked/non-standard iterables in tests.
                                break
                            if time.monotonic() >= shutdown_drain_deadline:
                                _mark_pending_shutdown_drain_timeout_failures()
                                break

                    if broken_pool:
                        for pending_future, pending_paper_id in futures.items():
                            if pending_future.done():
                                continue
                            pending_future.cancel()
                            projection = projection_by_future[pending_future]
                            if degrade_activated and allow_auto_degrade:
                                degrade_remaining_projections.append(projection)
                                continue
                            broken_error = ProcessPoolBrokenError(
                                "process pool became unavailable"
                            )
                            _process_result(
                                result={
                                    "paper_id": pending_paper_id,
                                    "projection": projection,
                                    "response_id": self._response_id(
                                        job_id=job_id,
                                        paper_id=pending_paper_id,
                                    ),
                                    "is_success": False,
                                    "artifact_payload": None,
                                    "raw_payload": None,
                                    "error_details": (
                                        f"{type(broken_error).__name__}: {broken_error}"
                                    ),
                                },
                                batch_index=batch_index,
                                raw_response_buffer=raw_response_buffer,
                                patch_payload_buffer=patch_payload_buffer,
                            )

                    if (
                        use_process_pool
                        and degrade_activated
                        and allow_auto_degrade
                        and not broken_pool
                    ):
                        logger.warning(
                            (
                                "pdf_parsing auto-degrade triggered and remaining "
                                "tasks switched to serial."
                            ),
                            extra=build_event_extra(
                                event="stage4_pdf_parsing_degrade_triggered",
                                status="warning",
                                degrade_reason="failure_ratio_threshold",
                                failure_rate_current=(failed_count / completed_count)
                                if completed_count
                                else None,
                                failure_rate_degrade_threshold=failure_rate_degrade_threshold,
                                allow_auto_degrade=allow_auto_degrade,
                                batch_index=batch_index,
                                workers=workers,
                                submitted_count=submitted_count,
                                completed_count=completed_count,
                                docling_concurrency_mode=docling_mode,
                                degrade_target_mode="serial_safe",
                            ),
                        )
                        for pending_future, projection in projection_by_future.items():
                            if pending_future.done():
                                continue
                            pending_future.cancel()
                            degrade_remaining_projections.append(projection)

                    if use_process_pool and degrade_activated and allow_auto_degrade:
                        if broken_pool:
                            logger.warning(
                                "pdf_parsing auto-degrade triggered by broken process pool.",
                                extra=build_event_extra(
                                    event="stage4_pdf_parsing_degrade_triggered",
                                    status="warning",
                                    degrade_reason="broken_process_pool",
                                    failure_rate_current=(failed_count / completed_count)
                                    if completed_count
                                    else None,
                                    failure_rate_degrade_threshold=(
                                        failure_rate_degrade_threshold
                                    ),
                                    allow_auto_degrade=allow_auto_degrade,
                                    batch_index=batch_index,
                                    workers=workers,
                                    submitted_count=submitted_count,
                                    completed_count=completed_count,
                                    docling_concurrency_mode=docling_mode,
                                    degrade_target_mode="serial_safe",
                                ),
                            )
                        if degrade_remaining_projections:
                            _drain_serial_batch(
                                degrade_remaining_projections,
                                batch_index=batch_index,
                                raw_response_buffer=raw_response_buffer,
                                patch_payload_buffer=patch_payload_buffer,
                            )
                        if serial_projections:
                            _drain_serial_batch(
                                serial_projections,
                                batch_index=batch_index,
                                raw_response_buffer=raw_response_buffer,
                                patch_payload_buffer=patch_payload_buffer,
                            )

                    if raw_response_buffer:
                        self.raw_repo.insert_responses(raw_response_buffer)
                    if patch_payload_buffer:
                        self.paper_repo.bulk_patch_blocks(patch_payload_buffer)

                    if batch_stop:
                        pipeline_interrupted = True
                        break
                if pipeline_interrupted:
                    break

        interrupted = pipeline_interrupted or self._shutdown_requested()
        status = "interrupted" if interrupted else "completed"

        wall_seconds = round(time.perf_counter() - run_wall_start, 3)
        denom_minutes = max(wall_seconds / 60.0, 1e-9)
        attempted_finishes = processed_count + failed_count
        goodput_ppm = round(processed_count / denom_minutes, 3)
        throughput_ppm = round(attempted_finishes / denom_minutes, 3)
        failure_rate = (
            round(failed_count / attempted_finishes, 6) if attempted_finishes > 0 else 0.0
        )
        cpu_snap = cpu_peak_tracker.stop_and_collect()
        gpu_snap = _nvidia_smi_gpu_snapshot()

        perf_tail_parts = [
            f"wall_s={wall_seconds}",
            f"goodput_ppm={goodput_ppm}",
            f"throughput_ppm={throughput_ppm}",
            f"failure_rate={failure_rate}",
        ]
        if cpu_snap is not None:
            perf_tail_parts.append(
                f"cpu_peak_system_wide_pct={cpu_snap['cpu_peak_system_wide_pct']}"
            )
        if gpu_snap is not None:
            perf_tail_parts.append(
                f"gpu_util_snapshot_mean_pct={gpu_snap['util_mean_pct']}"
            )
        perf_suffix = " ".join(perf_tail_parts)

        summary = (
            (
                f"Interrupted pdf_parsing after cooperative shutdown: "
                f"processed={processed_count}, failed={failed_count}; "
                f"{perf_suffix}"
            )
            if interrupted
            else (
                f"Completed pdf_parsing: processed={processed_count}, "
                f"failed={failed_count}; "
                f"{perf_suffix}"
            )
        )
        with scoped_log_context(**module_context):
            log_extra = build_event_extra(
                event=(
                    "stage4_pdf_parsing_interrupted"
                    if interrupted
                    else "stage4_pdf_parsing_completed"
                ),
                status=status,
                processed_count=processed_count,
                failed_count=failed_count,
                papers_total=papers_total,
                workers=workers,
                batch_index=last_batch_index,
                submitted_count=submitted_count,
                completed_count=completed_count,
                parser_init_count=parser_init_count,
                wall_seconds=wall_seconds,
                goodput_ppm=goodput_ppm,
                throughput_ppm=throughput_ppm,
                failure_rate=failure_rate,
                gpu_util_snapshot_mean_pct=(
                    gpu_snap["util_mean_pct"] if gpu_snap is not None else None
                ),
                gpu_snapshot=gpu_snap,
                cpu_peak_system_wide_pct=(
                    cpu_snap["cpu_peak_system_wide_pct"]
                    if cpu_snap is not None
                    else None
                ),
                logical_cpu_count=(
                    cpu_snap["logical_cpu_count"] if cpu_snap is not None else None
                ),
                cpu_util_sampling_basis=(
                    cpu_snap["sampling_basis"] if cpu_snap is not None else None
                ),
                cpu_snapshot=cpu_snap,
            )
            if interrupted:
                logger.warning(summary, extra=log_extra)
            else:
                logger.info(summary, extra=log_extra)
        out: dict[str, Any] = {
            "processed_count": processed_count,
            "failed_count": failed_count,
            "message": summary,
            "wall_seconds": wall_seconds,
            "goodput_ppm": goodput_ppm,
            "throughput_ppm": throughput_ppm,
            "failure_rate": failure_rate,
        }
        if cpu_snap is not None:
            out["cpu_peak_system_wide_pct"] = cpu_snap["cpu_peak_system_wide_pct"]
            out["logical_cpu_count"] = cpu_snap["logical_cpu_count"]
            out["cpu_snapshot"] = cpu_snap
        if gpu_snap is not None:
            out["gpu_snapshot"] = gpu_snap
        if interrupted:
            out["interrupted"] = True
            if self.shutdown is not None:
                out["shutdown_reason"] = self.shutdown.reason
        return out
