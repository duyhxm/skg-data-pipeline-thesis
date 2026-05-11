"""Worker logic for stage4 pdf_parsing module."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from skg_pipeline.contracts.models.paper_blocks.artifacts import ArtifactReference
from skg_pipeline.infrastructure.storage.adapters.gdrive import (
    GoogleDriveObjectStorageAdapter,
)
from skg_pipeline.infrastructure.storage.adapters.local import LocalObjectStorageAdapter
from skg_pipeline.infrastructure.storage.ports.object_storage import (
    ObjectStoragePort,
    StorageUploadError,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.errors import (
    MarkdownStorageUploadError,
    PdfParseEmptyResultError,
    PdfStorageReadError,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.parser_port import (
    PdfParserPort,
)

_PROCESS_LOCAL_PARSERS: dict[tuple[bool, bool, str, int | None], PdfParserPort] = {}
_PROCESS_LOCAL_WORKER: PdfParsingWorker | None = None
_PROCESS_LOCAL_WORKER_KEY: (
    tuple[str, str, tuple[str, ...], bool, bool, str, int | None] | None
) = None


def _docling_pdf_parser_adapter_cls() -> type:
    """Lazy-import Docling so spawn workers can set CUDA_VISIBLE_DEVICES first.

    Unit tests may monkeypatch ``DoclingPdfParserAdapter`` on this module before
    the first parser construction.
    """
    mod = sys.modules[__name__]
    existing = getattr(mod, "DoclingPdfParserAdapter", None)
    if existing is not None:
        return existing
    from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.docling_adapter import (
        DoclingPdfParserAdapter,
    )

    mod.DoclingPdfParserAdapter = DoclingPdfParserAdapter
    return DoclingPdfParserAdapter


def _pdf_parsing_process_pool_cuda_pin_initializer(
    device_ids: tuple[int, ...],
    slot: Any,
) -> None:
    """ProcessPool worker initializer: assign one physical GPU per worker (round-robin).

    Must run before any CUDA/torch import in the worker. ``slot`` is a shared
    ``multiprocessing.Value('i', 0)`` incremented under lock so each new worker
    gets the next id from ``device_ids``.
    """
    with slot.get_lock():
        idx = int(slot.value)
        slot.value = idx + 1
    phys = device_ids[idx % len(device_ids)]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(phys)


class PdfParsingWorker:
    """Convert stored PDF parts to markdown artifacts."""

    def __init__(
        self,
        *,
        parser: PdfParserPort,
        storage: ObjectStoragePort,
        storage_path_template: str,
        parse_parts: list[str],
    ) -> None:
        self._parser = parser
        self._storage = storage
        self._storage_path_template = storage_path_template
        self._parse_parts = [part.strip().lower() for part in parse_parts if part.strip()]

    def process_paper(self, projection: dict[str, Any]) -> tuple[ArtifactReference, dict]:
        """Process one paper projection and return markdown artifact + telemetry."""
        paper_id = str(projection.get("paper_id") or "")
        storage_prefix = self._build_storage_prefix(projection=projection)
        source_split_mode = projection.get("split_mode")
        effective_parts = self._determine_effective_parts(
            split_mode=source_split_mode,
            parse_parts=self._parse_parts,
        )

        parsed_part_locations: dict[str, str] = {}
        raw_parsed_parts: dict[str, dict[str, Any]] = {}
        total_parse_duration_ms = 0
        first_part: str | None = None
        first_part_uri: str | None = None
        first_part_size: int | None = None

        for part in effective_parts:
            pdf_key = f"{storage_prefix}/pdfs/{part}.pdf"
            markdown_key = f"{storage_prefix}/markdowns/{part}.md"
            try:
                pdf_bytes = self._storage.download(key=pdf_key)
            except Exception as exc:
                raise PdfStorageReadError(
                    f"Failed to download PDF part '{part}' from '{pdf_key}'."
                ) from exc

            parse_result = self._parser.parse(
                pdf_bytes=pdf_bytes,
                document_name=f"{paper_id}_{part}.pdf",
            )
            markdown_content = parse_result.markdown_content.strip()
            if not markdown_content:
                raise PdfParseEmptyResultError(
                    f"Parser returned empty markdown for paper '{paper_id}', part '{part}'."
                )

            markdown_bytes = markdown_content.encode("utf-8")
            try:
                markdown_uri = self._storage.upload(
                    key=markdown_key,
                    data=markdown_bytes,
                    metadata={"paper_id": paper_id, "part": part, "artifact_type": "markdown"},
                )
            except StorageUploadError as exc:
                raise MarkdownStorageUploadError(
                    f"Failed to upload markdown part '{part}' to '{markdown_key}'."
                ) from exc

            parsed_part_locations[part] = markdown_uri
            parse_duration_ms = self._resolve_parse_duration_ms(parse_result=parse_result)
            total_parse_duration_ms += parse_duration_ms
            raw_parsed_parts[part] = {
                "chars": len(markdown_content),
                "storage_key": markdown_key,
                "parse_duration_ms": parse_duration_ms,
            }
            if first_part is None:
                first_part = part
                first_part_uri = markdown_uri
                first_part_size = len(markdown_bytes)

        if first_part is None or first_part_uri is None or first_part_size is None:
            raise PdfParseEmptyResultError(
                f"No markdown output generated for paper '{paper_id}'."
            )

        artifact_reference = ArtifactReference(
            artifact_id=f"markdown_{paper_id}",
            artifact_type="markdown",
            storage_location=first_part_uri,
            file_name=f"{first_part}.md",
            file_size_bytes=first_part_size,
            created_at=datetime.now(UTC),
            metadata={
                "parse_engine": "docling",
                "parsed_parts": parsed_part_locations,
                "total_parse_duration_ms": total_parse_duration_ms,
                "source_split_mode": source_split_mode,
            },
        )
        raw_response_payload = {
            "effective_parts": effective_parts,
            "parsed_parts": raw_parsed_parts,
            "total_parse_duration_ms": total_parse_duration_ms,
        }
        return artifact_reference, raw_response_payload

    def _build_storage_prefix(self, *, projection: dict[str, Any]) -> str:
        placeholder_values = {
            "database_name": self._sanitize_path_token(projection.get("database_name")),
            "primary_source": self._sanitize_path_token(projection.get("primary_source")),
            "venue_name": self._sanitize_path_token(projection.get("venue_name")),
            "venue_track": self._sanitize_path_token(projection.get("venue_track")),
            "publication_year": self._sanitize_path_token(projection.get("publication_year")),
            "paper_id": self._sanitize_path_token(projection.get("paper_id")),
        }
        return self._storage_path_template.format(**placeholder_values)

    @staticmethod
    def _sanitize_path_token(value: Any) -> str:
        raw = str(value).strip().lower() if value is not None else ""
        if not raw:
            return "unknown"
        sanitized = re.sub(r"[^a-z0-9._-]+", "_", raw)
        sanitized = re.sub(r"_+", "_", sanitized).strip("_")
        return sanitized or "unknown"

    @staticmethod
    def _determine_effective_parts(split_mode: str | None, parse_parts: list[str]) -> list[str]:
        normalized_mode = split_mode.strip().lower() if isinstance(split_mode, str) else None
        if normalized_mode == "multi_page":
            return parse_parts
        if normalized_mode == "single_page":
            return ["p1"]
        return ["full"]

    @staticmethod
    def _resolve_parse_duration_ms(*, parse_result: Any) -> int:
        if isinstance(getattr(parse_result, "parse_duration_ms", None), int):
            return parse_result.parse_duration_ms
        metadata = getattr(parse_result, "metadata", {}) or {}
        metadata_duration = metadata.get("parse_duration_ms")
        if isinstance(metadata_duration, int):
            return metadata_duration
        return 0


def object_storage_from_ipc_spec(spec: Mapping[str, Any]) -> ObjectStoragePort:
    """Rebuild `ObjectStoragePort` in a worker process from a picklable spec (no live adapters)."""

    backend = spec.get("backend")
    if backend == "local":
        root_dir = spec.get("root_dir")
        if not isinstance(root_dir, str) or not root_dir.strip():
            raise ValueError("storage_spec for local backend requires non-empty string root_dir")
        return LocalObjectStorageAdapter(base_dir=root_dir)
    if backend == "gdrive":
        oauth_path = spec.get("oauth_client_secret_path")
        folder_id = spec.get("folder_id")
        token_path = spec.get("token_path")
        if not isinstance(oauth_path, str) or not str(oauth_path).strip():
            raise ValueError("storage_spec for gdrive requires oauth_client_secret_path")
        if not isinstance(folder_id, str) or not str(folder_id).strip():
            raise ValueError("storage_spec for gdrive requires folder_id")
        if not isinstance(token_path, str) or not str(token_path).strip():
            raise ValueError("storage_spec for gdrive requires token_path")
        allow_interactive = bool(spec.get("allow_interactive_auth", True))
        return GoogleDriveObjectStorageAdapter(
            oauth_client_secret_path=oauth_path,
            folder_id=folder_id,
            token_path=token_path,
            allow_interactive_auth=allow_interactive,
        )
    raise ValueError(f"Unsupported storage_spec backend: {backend!r}")


def _response_id(*, job_id: str | None, paper_id: str) -> str:
    job_token = str(job_id or "unknown_job")
    # Deterministic short identifier for idempotent upsert keying (not for security use).
    paper_hash8 = hashlib.sha1(paper_id.encode("utf-8")).hexdigest()[:8]  # noqa: S324
    return f"pdf_parsing_{job_token}_{paper_hash8}"


def _normalize_ipc_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _normalize_ipc_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_normalize_ipc_value(item) for item in value]
    return str(value)


def _get_or_create_process_local_parser(
    *,
    do_ocr: bool,
    do_table_structure: bool,
    accelerator_device: str = "cpu",
    accelerator_num_threads: int | None = None,
) -> PdfParserPort:
    """Return a process-local parser for the given Docling flags (separate instances per flag tuple)."""
    key = (do_ocr, do_table_structure, accelerator_device, accelerator_num_threads)
    parser = _PROCESS_LOCAL_PARSERS.get(key)
    if parser is None:
        cls = _docling_pdf_parser_adapter_cls()
        parser = cls(
            do_ocr=do_ocr,
            do_table_structure=do_table_structure,
            accelerator_device=accelerator_device,  # type: ignore[arg-type]
            accelerator_num_threads=accelerator_num_threads,
        )
        _PROCESS_LOCAL_PARSERS[key] = parser
    return parser


def _storage_spec_fingerprint(spec: Mapping[str, Any]) -> str:
    return json.dumps(dict(spec), sort_keys=True, separators=(",", ":"))


def _get_or_create_process_local_worker(
    *,
    storage_spec: Mapping[str, Any],
    storage_path_template: str,
    parse_parts: list[str],
    do_ocr: bool,
    do_table_structure: bool,
    accelerator_device: str = "cpu",
    accelerator_num_threads: int | None = None,
) -> PdfParsingWorker:
    global _PROCESS_LOCAL_WORKER, _PROCESS_LOCAL_WORKER_KEY
    spec_key = _storage_spec_fingerprint(storage_spec)
    worker_key = (
        spec_key,
        storage_path_template,
        tuple(parse_parts),
        do_ocr,
        do_table_structure,
        accelerator_device,
        accelerator_num_threads,
    )
    if _PROCESS_LOCAL_WORKER is None or _PROCESS_LOCAL_WORKER_KEY != worker_key:
        storage = object_storage_from_ipc_spec(storage_spec)
        parser = _get_or_create_process_local_parser(
            do_ocr=do_ocr,
            do_table_structure=do_table_structure,
            accelerator_device=accelerator_device,
            accelerator_num_threads=accelerator_num_threads,
        )
        _PROCESS_LOCAL_WORKER = PdfParsingWorker(
            parser=parser,
            storage=storage,
            storage_path_template=storage_path_template,
            parse_parts=parse_parts,
        )
        _PROCESS_LOCAL_WORKER_KEY = worker_key
    return _PROCESS_LOCAL_WORKER


def run_pdf_parsing_process_task(
    *,
    projection: dict[str, Any],
    job_id: str | None,
    storage_spec: Mapping[str, Any],
    storage_path_template: str,
    parse_parts: list[str],
    do_ocr: bool = False,
    do_table_structure: bool = True,
    accelerator_device: str = "cpu",
    accelerator_num_threads: int | None = None,
    submit_wall_time_ns: int | None = None,
) -> dict[str, Any]:
    """Process-safe module entrypoint for one-paper parse tasks.

    Queue-wait telemetry uses ``time.time_ns()`` (wall clock) on both the parent
    (at submit) and here at task start so deltas are valid across processes.
    ``perf_counter`` / ``perf_counter_ns`` must not be used for that delta.
    """
    worker_start_wall_time_ns = time.time_ns()
    queue_wait_ms = 0
    if isinstance(submit_wall_time_ns, int):
        queue_wait_ms = max(
            0, int((worker_start_wall_time_ns - submit_wall_time_ns) / 1_000_000)
        )
    paper_id = str((projection or {}).get("paper_id") or "")
    response_id = _response_id(job_id=job_id, paper_id=paper_id)
    worker = _get_or_create_process_local_worker(
        storage_spec=storage_spec,
        storage_path_template=storage_path_template,
        parse_parts=parse_parts,
        do_ocr=do_ocr,
        do_table_structure=do_table_structure,
        accelerator_device=accelerator_device,
        accelerator_num_threads=accelerator_num_threads,
    )

    is_success = False
    artifact_payload: dict[str, Any] | None = None
    raw_payload: dict[str, Any] | None = None
    error_details: str | None = None
    phase_download_ms = 0
    phase_upload_ms = 0
    phase_parse_ms = 0
    started_at = perf_counter()
    try:
        artifact_ref, raw_payload = worker.process_paper(projection=projection)
        artifact_payload = artifact_ref.model_dump(mode="json")
        phase_parse_ms = int((raw_payload or {}).get("total_parse_duration_ms") or 0)
        is_success = True
    except Exception as exc:
        error_details = f"{type(exc).__name__}: {exc}"

    total_ms = int((perf_counter() - started_at) * 1000)
    result_payload = {
        "paper_id": paper_id,
        "response_id": response_id,
        "projection": _normalize_ipc_value(projection),
        "is_success": is_success,
        "artifact_payload": _normalize_ipc_value(artifact_payload),
        "raw_payload": _normalize_ipc_value(raw_payload),
        "error_details": error_details,
        "phase_timing_ms": {
            "download": phase_download_ms,
            "parse": phase_parse_ms,
            "upload": phase_upload_ms,
            "total": total_ms,
            "queue_wait": queue_wait_ms,
        },
        "worker_pid": os.getpid(),
    }
    return _normalize_ipc_value(result_payload)

