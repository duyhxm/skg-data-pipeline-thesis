from __future__ import annotations

import json
import pickle
from typing import Any

import pytest

from skg_pipeline.infrastructure.storage.ports.object_storage import StorageUploadError
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing import worker as worker_module
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.errors import (
    PdfParseEmptyResultError,
    PdfStorageReadError,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.parser_port import (
    PdfParseResult,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.worker import (
    PdfParsingWorker,
    _get_or_create_process_local_parser,
    _storage_spec_fingerprint,
    run_pdf_parsing_process_task,
)


class FakeStorage:
    def __init__(self) -> None:
        self.download_payloads: dict[str, bytes] = {}
        self.download_calls: list[str] = []
        self.uploads: list[dict[str, Any]] = []
        self.fail_download_key: str | None = None

    def upload(self, *, key: str, data: bytes, metadata: dict[str, Any] | None = None) -> str:
        self.uploads.append({"key": key, "data": data, "metadata": metadata or {}})
        return f"s3://bucket/{key}"

    def download(self, *, key: str) -> bytes:
        self.download_calls.append(key)
        if self.fail_download_key == key:
            raise RuntimeError("download failed")
        if key not in self.download_payloads:
            raise RuntimeError("not found")
        return self.download_payloads[key]

    def exists(self, *, key: str) -> bool:  # pragma: no cover - protocol compatibility
        return key in self.download_payloads


class FailingUploadStorage(FakeStorage):
    def upload(self, *, key: str, data: bytes, metadata: dict[str, Any] | None = None) -> str:
        raise StorageUploadError("upload failed")


class FakeParser:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def parse(self, *, pdf_bytes: bytes, document_name: str) -> PdfParseResult:
        self.calls.append(document_name)
        part_name = document_name.split("_")[-1].replace(".pdf", "")
        return PdfParseResult(
            markdown_content=f"# markdown for {part_name}",
            parse_duration_ms=12,
            metadata={"parse_duration_ms": 12},
        )


class EmptyMarkdownParser:
    def parse(self, *, pdf_bytes: bytes, document_name: str) -> PdfParseResult:
        return PdfParseResult(markdown_content="   ", parse_duration_ms=3)


def _projection(**overrides: Any) -> dict[str, Any]:
    base = {
        "paper_id": "PAPER-01",
        "database_name": "skg_pipeline",
        "primary_source": "OpenReview",
        "venue_name": "NeurIPS",
        "venue_track": "Main Track",
        "publication_year": 2025,
        "split_mode": "multi_page",
    }
    base.update(overrides)
    return base


def _prefix() -> str:
    return "skg_pipeline/openreview/neurips/main_track/2025/paper-01"


def _build_worker(
    *,
    parser: Any,
    storage: Any,
    parse_parts: list[str] | None = None,
) -> PdfParsingWorker:
    return PdfParsingWorker(
        parser=parser,
        storage=storage,
        storage_path_template=(
            "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}"
        ),
        parse_parts=parse_parts or ["p1", "rest"],
    )


def test_process_paper_multi_page_parses_p1_and_rest():
    storage = FakeStorage()
    storage.download_payloads[f"{_prefix()}/pdfs/p1.pdf"] = b"pdf-p1"
    storage.download_payloads[f"{_prefix()}/pdfs/rest.pdf"] = b"pdf-rest"
    parser = FakeParser()
    worker = _build_worker(parser=parser, storage=storage)

    artifact, raw_payload = worker.process_paper(_projection(split_mode="multi_page"))

    assert storage.download_calls == [
        f"{_prefix()}/pdfs/p1.pdf",
        f"{_prefix()}/pdfs/rest.pdf",
    ]
    uploaded_keys = [entry["key"] for entry in storage.uploads]
    assert uploaded_keys == [f"{_prefix()}/markdowns/p1.md", f"{_prefix()}/markdowns/rest.md"]
    assert raw_payload["effective_parts"] == ["p1", "rest"]
    assert artifact.metadata["parsed_parts"]["p1"].endswith("/markdowns/p1.md")
    assert artifact.metadata["parsed_parts"]["rest"].endswith("/markdowns/rest.md")


def test_process_paper_single_page_parses_only_p1():
    storage = FakeStorage()
    storage.download_payloads[f"{_prefix()}/pdfs/p1.pdf"] = b"pdf-p1"
    parser = FakeParser()
    worker = _build_worker(parser=parser, storage=storage, parse_parts=["p1", "rest"])

    artifact, raw_payload = worker.process_paper(_projection(split_mode="single_page"))

    assert storage.download_calls == [f"{_prefix()}/pdfs/p1.pdf"]
    assert raw_payload["effective_parts"] == ["p1"]
    assert list(artifact.metadata["parsed_parts"].keys()) == ["p1"]


@pytest.mark.parametrize("split_mode", ["disabled", "degraded", None])
def test_process_paper_fallback_to_full_for_disabled_degraded_or_none(split_mode: str | None):
    storage = FakeStorage()
    storage.download_payloads[f"{_prefix()}/pdfs/full.pdf"] = b"pdf-full"
    parser = FakeParser()
    worker = _build_worker(parser=parser, storage=storage)

    artifact, raw_payload = worker.process_paper(_projection(split_mode=split_mode))

    assert storage.download_calls == [f"{_prefix()}/pdfs/full.pdf"]
    assert raw_payload["effective_parts"] == ["full"]
    assert list(artifact.metadata["parsed_parts"].keys()) == ["full"]


def test_process_paper_raises_when_parser_returns_empty_markdown():
    storage = FakeStorage()
    storage.download_payloads[f"{_prefix()}/pdfs/p1.pdf"] = b"pdf-p1"
    worker = _build_worker(parser=EmptyMarkdownParser(), storage=storage, parse_parts=["p1"])

    with pytest.raises(PdfParseEmptyResultError):
        worker.process_paper(_projection(split_mode="single_page"))


def test_process_paper_wraps_storage_read_failures():
    storage = FakeStorage()
    target_key = f"{_prefix()}/pdfs/p1.pdf"
    storage.download_payloads[target_key] = b"pdf-p1"
    storage.fail_download_key = target_key
    worker = _build_worker(parser=FakeParser(), storage=storage, parse_parts=["p1"])

    with pytest.raises(PdfStorageReadError):
        worker.process_paper(_projection(split_mode="single_page"))


def test_process_paper_success_metadata_and_payload_shape():
    storage = FakeStorage()
    storage.download_payloads[f"{_prefix()}/pdfs/p1.pdf"] = b"pdf-p1"
    storage.download_payloads[f"{_prefix()}/pdfs/rest.pdf"] = b"pdf-rest"
    parser = FakeParser()
    worker = _build_worker(parser=parser, storage=storage, parse_parts=["p1", "rest"])

    artifact, raw_payload = worker.process_paper(_projection(split_mode="multi_page"))

    assert artifact.artifact_type == "markdown"
    assert artifact.metadata["parse_engine"] == "docling"
    assert artifact.metadata["source_split_mode"] == "multi_page"
    assert artifact.metadata["total_parse_duration_ms"] == 24
    assert set(artifact.metadata["parsed_parts"].keys()) == {"p1", "rest"}
    assert set(raw_payload.keys()) == {
        "effective_parts",
        "parsed_parts",
        "total_parse_duration_ms",
    }
    assert raw_payload["parsed_parts"]["p1"]["chars"] > 0
    assert raw_payload["parsed_parts"]["p1"]["storage_key"].endswith("/markdowns/p1.md")
    assert raw_payload["parsed_parts"]["rest"]["storage_key"].endswith("/markdowns/rest.md")


def test_process_paper_raw_response_payload_has_no_binary_bytes():
    storage = FakeStorage()
    storage.download_payloads[f"{_prefix()}/pdfs/p1.pdf"] = b"pdf-p1"
    storage.download_payloads[f"{_prefix()}/pdfs/rest.pdf"] = b"pdf-rest"
    worker = _build_worker(parser=FakeParser(), storage=storage, parse_parts=["p1", "rest"])

    _, raw_payload = worker.process_paper(_projection(split_mode="multi_page"))

    def _contains_binary(value: Any) -> bool:
        if isinstance(value, (bytes, bytearray)):
            return True
        if isinstance(value, dict):
            return any(_contains_binary(item) for item in value.values())
        if isinstance(value, list):
            return any(_contains_binary(item) for item in value)
        return False

    assert not _contains_binary(raw_payload)


@pytest.fixture
def reset_process_local_cache(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(worker_module, "_PROCESS_LOCAL_PARSERS", {})
    monkeypatch.setattr(worker_module, "_PROCESS_LOCAL_WORKER", None)
    monkeypatch.setattr(worker_module, "_PROCESS_LOCAL_WORKER_KEY", None)


def _local_ipc_spec() -> dict[str, str]:
    return {"backend": "local", "root_dir": "data/ignored-for-fake-storage"}


def test_storage_spec_fingerprint_is_deterministic_across_mapping_key_order():
    fp1 = _storage_spec_fingerprint({"backend": "local", "root_dir": "/tmp/x"})
    fp2 = _storage_spec_fingerprint({"root_dir": "/tmp/x", "backend": "local"})
    assert fp1 == fp2
    assert fp1 == '{"backend":"local","root_dir":"/tmp/x"}'


def test_get_or_create_process_local_parser_caches_per_flag_tuple(
    monkeypatch: pytest.MonkeyPatch, reset_process_local_cache: None
) -> None:
    constructed: list[tuple[bool, bool, str, int | None]] = []

    class StubParser:
        def __init__(
            self,
            *,
            do_ocr: bool = False,
            do_table_structure: bool = True,
            accelerator_device: str = "cpu",
            accelerator_num_threads: int | None = None,
        ) -> None:
            constructed.append(
                (do_ocr, do_table_structure, accelerator_device, accelerator_num_threads)
            )

        def parse(self, *, pdf_bytes: bytes, document_name: str) -> PdfParseResult:
            return PdfParseResult(markdown_content="x", parse_duration_ms=1)

    monkeypatch.setattr(
        worker_module, "DoclingPdfParserAdapter", StubParser, raising=False
    )

    p1 = _get_or_create_process_local_parser(do_ocr=False, do_table_structure=True)
    p2 = _get_or_create_process_local_parser(do_ocr=False, do_table_structure=True)
    p3 = _get_or_create_process_local_parser(do_ocr=True, do_table_structure=True)
    p4 = _get_or_create_process_local_parser(do_ocr=True, do_table_structure=False)

    assert p1 is p2
    assert p1 is not p3
    assert p3 is not p4
    assert constructed == [
        (False, True, "cpu", None),
        (True, True, "cpu", None),
        (True, False, "cpu", None),
    ]


def test_get_or_create_process_local_parser_caches_per_accelerator(
    monkeypatch: pytest.MonkeyPatch, reset_process_local_cache: None
) -> None:
    """Cache key must include accelerator_device + accelerator_num_threads."""

    constructed: list[tuple[str, int | None]] = []

    class StubParser:
        def __init__(
            self,
            *,
            do_ocr: bool = False,
            do_table_structure: bool = True,
            accelerator_device: str = "cpu",
            accelerator_num_threads: int | None = None,
        ) -> None:
            constructed.append((accelerator_device, accelerator_num_threads))

        def parse(self, *, pdf_bytes: bytes, document_name: str) -> PdfParseResult:
            return PdfParseResult(markdown_content="x", parse_duration_ms=1)

    monkeypatch.setattr(
        worker_module, "DoclingPdfParserAdapter", StubParser, raising=False
    )

    p_cpu = _get_or_create_process_local_parser(
        do_ocr=False, do_table_structure=True, accelerator_device="cpu"
    )
    p_cuda4 = _get_or_create_process_local_parser(
        do_ocr=False,
        do_table_structure=True,
        accelerator_device="cuda",
        accelerator_num_threads=4,
    )
    p_cuda4_again = _get_or_create_process_local_parser(
        do_ocr=False,
        do_table_structure=True,
        accelerator_device="cuda",
        accelerator_num_threads=4,
    )
    p_cuda8 = _get_or_create_process_local_parser(
        do_ocr=False,
        do_table_structure=True,
        accelerator_device="cuda",
        accelerator_num_threads=8,
    )

    assert p_cpu is not p_cuda4
    assert p_cuda4 is p_cuda4_again
    assert p_cuda4 is not p_cuda8
    assert constructed == [("cpu", None), ("cuda", 4), ("cuda", 8)]


def test_run_pdf_parsing_process_task_forwards_accelerator_to_parser_factory(
    monkeypatch: pytest.MonkeyPatch, reset_process_local_cache: None
) -> None:
    """Process task entrypoint must forward accelerator config to parser factory."""

    storage = FakeStorage()
    storage.download_payloads[f"{_prefix()}/pdfs/p1.pdf"] = b"pdf-p1"
    monkeypatch.setattr(worker_module, "object_storage_from_ipc_spec", lambda _spec: storage)

    captured_calls: list[dict[str, Any]] = []

    def _fake_get_parser(
        *,
        do_ocr: bool,
        do_table_structure: bool,
        accelerator_device: str = "cpu",
        accelerator_num_threads: int | None = None,
    ) -> FakeParser:
        captured_calls.append(
            {
                "do_ocr": do_ocr,
                "do_table_structure": do_table_structure,
                "accelerator_device": accelerator_device,
                "accelerator_num_threads": accelerator_num_threads,
            }
        )
        return FakeParser()

    monkeypatch.setattr(worker_module, "_get_or_create_process_local_parser", _fake_get_parser)

    run_pdf_parsing_process_task(
        projection=_projection(split_mode="single_page"),
        job_id="job-01",
        storage_spec=_local_ipc_spec(),
        storage_path_template=(
            "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}"
        ),
        parse_parts=["p1"],
        do_ocr=False,
        do_table_structure=True,
        accelerator_device="cuda",
        accelerator_num_threads=4,
    )

    assert captured_calls == [
        {
            "do_ocr": False,
            "do_table_structure": True,
            "accelerator_device": "cuda",
            "accelerator_num_threads": 4,
        }
    ]


def test_run_pdf_parsing_process_task_rebuilds_worker_when_parser_flags_change(
    monkeypatch: pytest.MonkeyPatch, reset_process_local_cache: None
) -> None:
    """Worker cache must not reuse a PdfParsingWorker built for a different (do_ocr, do_table_structure)."""
    storage = FakeStorage()
    storage.download_payloads[f"{_prefix()}/pdfs/p1.pdf"] = b"pdf-p1"
    monkeypatch.setattr(worker_module, "object_storage_from_ipc_spec", lambda _spec: storage)

    parsers: list[Any] = []

    def _fake_get_parser(
        *,
        do_ocr: bool,
        do_table_structure: bool,
        accelerator_device: str = "cpu",
        accelerator_num_threads: int | None = None,
    ) -> FakeParser:
        p = FakeParser()
        parsers.append((do_ocr, do_table_structure, p))
        return p

    monkeypatch.setattr(worker_module, "_get_or_create_process_local_parser", _fake_get_parser)

    base = {
        "job_id": "job-01",
        "storage_spec": _local_ipc_spec(),
        "storage_path_template": (
            "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}"
        ),
        "parse_parts": ["p1"],
    }
    run_pdf_parsing_process_task(
        projection=_projection(split_mode="single_page"), do_ocr=False, do_table_structure=True, **base
    )
    run_pdf_parsing_process_task(
        projection=_projection(split_mode="single_page"), do_ocr=True, do_table_structure=True, **base
    )

    assert len(parsers) == 2
    assert parsers[0][0] is False and parsers[1][0] is True
    assert parsers[0][2] is not parsers[1][2]


def test_run_pdf_parsing_process_task_returns_ipc_safe_payload(
    monkeypatch: pytest.MonkeyPatch, reset_process_local_cache: None
):
    storage = FakeStorage()
    storage.download_payloads[f"{_prefix()}/pdfs/p1.pdf"] = b"pdf-p1"
    storage.download_payloads[f"{_prefix()}/pdfs/rest.pdf"] = b"pdf-rest"

    fake_parser = FakeParser()
    monkeypatch.setattr(
        worker_module,
        "_get_or_create_process_local_parser",
        lambda *, do_ocr, do_table_structure, accelerator_device="cpu", accelerator_num_threads=None: fake_parser,
    )
    monkeypatch.setattr(worker_module, "object_storage_from_ipc_spec", lambda _spec: storage)

    result = run_pdf_parsing_process_task(
        projection=_projection(split_mode="multi_page"),
        job_id="job-01",
        storage_spec=_local_ipc_spec(),
        storage_path_template=(
            "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}"
        ),
        parse_parts=["p1", "rest"],
    )

    assert set(result.keys()) == {
        "paper_id",
        "response_id",
        "projection",
        "is_success",
        "artifact_payload",
        "raw_payload",
        "error_details",
        "phase_timing_ms",
        "worker_pid",
    }
    assert result["is_success"] is True
    assert result["artifact_payload"] is not None
    assert result["raw_payload"] is not None
    assert result["error_details"] is None
    assert isinstance(result["worker_pid"], int)
    assert set(result["phase_timing_ms"].keys()) == {
        "download",
        "parse",
        "upload",
        "total",
        "queue_wait",
    }
    assert all(isinstance(value, int) for value in result["phase_timing_ms"].values())
    pickle.dumps(result)
    json.dumps(result)


def test_run_pdf_parsing_process_task_queue_wait_uses_wall_clock(
    monkeypatch: pytest.MonkeyPatch, reset_process_local_cache: None
) -> None:
    """Queue wait must compare wall-clock instants, not perf_counter (undefined across processes)."""

    t_submit = 1_700_000_000_000_000_000
    t_worker_start = t_submit + 12_000_000  # +12 ms
    monkeypatch.setattr(worker_module.time, "time_ns", lambda: t_worker_start)

    storage = FakeStorage()
    storage.download_payloads[f"{_prefix()}/pdfs/p1.pdf"] = b"pdf-p1"
    monkeypatch.setattr(
        worker_module,
        "_get_or_create_process_local_parser",
        lambda *, do_ocr, do_table_structure, accelerator_device="cpu", accelerator_num_threads=None: FakeParser(),
    )
    monkeypatch.setattr(worker_module, "object_storage_from_ipc_spec", lambda _spec: storage)

    result = run_pdf_parsing_process_task(
        projection=_projection(split_mode="single_page"),
        job_id="job-01",
        storage_spec=_local_ipc_spec(),
        storage_path_template=(
            "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}"
        ),
        parse_parts=["p1"],
        submit_wall_time_ns=t_submit,
    )

    assert result["phase_timing_ms"]["queue_wait"] == 12


def test_run_pdf_parsing_process_task_reuses_process_local_parser_cache(
    monkeypatch: pytest.MonkeyPatch, reset_process_local_cache: None
):
    storage = FakeStorage()
    storage.download_payloads[f"{_prefix()}/pdfs/p1.pdf"] = b"pdf-p1"
    parser_init_calls = 0
    parser = FakeParser()

    def _fake_get_parser(
        *,
        do_ocr: bool,
        do_table_structure: bool,
        accelerator_device: str = "cpu",
        accelerator_num_threads: int | None = None,
    ) -> FakeParser:
        nonlocal parser_init_calls
        parser_init_calls += 1
        return parser

    monkeypatch.setattr(worker_module, "_get_or_create_process_local_parser", _fake_get_parser)
    monkeypatch.setattr(worker_module, "object_storage_from_ipc_spec", lambda _spec: storage)

    kwargs = {
        "job_id": "job-01",
        "storage_spec": _local_ipc_spec(),
        "storage_path_template": (
            "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}"
        ),
        "parse_parts": ["p1"],
    }
    run_pdf_parsing_process_task(projection=_projection(split_mode="single_page"), **kwargs)
    run_pdf_parsing_process_task(projection=_projection(split_mode="single_page"), **kwargs)

    assert parser_init_calls == 1


def test_run_pdf_parsing_process_task_failure_payload_is_ipc_safe(
    monkeypatch: pytest.MonkeyPatch, reset_process_local_cache: None
):
    storage = FakeStorage()
    parser = EmptyMarkdownParser()
    monkeypatch.setattr(
        worker_module,
        "_get_or_create_process_local_parser",
        lambda *, do_ocr, do_table_structure, accelerator_device="cpu", accelerator_num_threads=None: parser,
    )
    monkeypatch.setattr(worker_module, "object_storage_from_ipc_spec", lambda _spec: storage)

    result = run_pdf_parsing_process_task(
        projection=_projection(split_mode="single_page"),
        job_id="job-01",
        storage_spec=_local_ipc_spec(),
        storage_path_template=(
            "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}"
        ),
        parse_parts=["p1"],
    )

    assert result["is_success"] is False
    assert result["artifact_payload"] is None
    assert result["raw_payload"] is None
    assert isinstance(result["error_details"], str)
    pickle.dumps(result)
    json.dumps(result)

