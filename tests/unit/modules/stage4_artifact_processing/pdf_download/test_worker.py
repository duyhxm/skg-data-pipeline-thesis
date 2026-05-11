from __future__ import annotations

import logging
from io import BytesIO
from typing import Any

import pytest
from pypdf import PdfWriter

from skg_pipeline.modules.stage4_artifact_processing.pdf_download.errors import (
    PdfSourceUrlMissingError,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_download.worker import PDFDownloader


class FakeStorage:
    def __init__(self) -> None:
        self.uploads: list[dict[str, Any]] = []

    def upload(self, *, key: str, data: bytes, metadata: dict[str, Any] | None = None) -> str:
        self.uploads.append({"key": key, "data": data, "metadata": metadata or {}})
        return f"s3://bucket/{key}"

    def download(self, *, key: str) -> bytes:  # pragma: no cover - protocol compatibility
        raise NotImplementedError

    def exists(self, *, key: str) -> bool:  # pragma: no cover - protocol compatibility
        return False


class FakeClient:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.calls: list[str] = []
        self.last_response_payload = {
            "http_status_code": 200,
            "content_type": "application/pdf",
            "content_length": len(payload),
            "latency_ms": 10,
            "retry_count": 0,
            "url_host": "example.org",
            "url_path": "/paper.pdf",
        }

    def download_bytes(
        self,
        *,
        url: str,
        connect_timeout_seconds: float,
        read_timeout_seconds: float,
    ) -> bytes:
        self.calls.append(url)
        return self.payload


class FakeOpenReviewPdfClient:
    def __init__(self, payload: bytes, raises: Exception | None = None) -> None:
        self.payload = payload
        self.raises = raises
        self.calls: list[str] = []
        self.last_response_payload = {
            "acquisition_method": "openreview_sdk",
            "client_used": "v1",
            "latency_ms": 12,
            "pdf_size_bytes": len(payload),
            "retries_used": 0,
        }

    def get_pdf_bytes(self, *, openreview_id: str) -> bytes:
        self.calls.append(openreview_id)
        if self.raises is not None:
            raise self.raises
        return self.payload


def _make_pdf_bytes(page_count: int) -> bytes:
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=72, height=72)
    stream = BytesIO()
    writer.write(stream)
    return stream.getvalue()


def _projection(**kwargs: Any) -> dict[str, Any]:
    base = {
        "paper_id": "PAPER-01",
        "primary_source": "OpenReview",
        "venue_name": "NeurIPS",
        "venue_track": "Main Track",
        "publication_year": 2025,
        "openreview_id": "OR-123",
        "openreview_pdf_url": "https://openreview.net/pdf?id=abc",
        "arxiv_pdf_url": "https://arxiv.org/pdf/1234.5678.pdf",
    }
    base.update(kwargs)
    return base


def test_process_paper_prefers_sdk_when_openreview_id_and_client_present():
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=1))
    sdk_client = FakeOpenReviewPdfClient(_make_pdf_bytes(page_count=1))
    worker = PDFDownloader(
        client=client,
        storage=storage,
        openreview_pdf_client=sdk_client,
        split_pdf=False,
    )

    worker.process_paper(_projection(openreview_id="OR-999"))

    assert sdk_client.calls == ["OR-999"]
    assert client.calls == []


def test_process_paper_uses_arxiv_http_when_sdk_not_injected():
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=1))
    worker = PDFDownloader(client=client, storage=storage, split_pdf=False)

    worker.process_paper(_projection())

    assert client.calls == ["https://arxiv.org/pdf/1234.5678.pdf"]


def test_process_paper_uses_http_when_openreview_id_absent():
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=1))
    sdk_client = FakeOpenReviewPdfClient(_make_pdf_bytes(page_count=1))
    worker = PDFDownloader(
        client=client,
        storage=storage,
        openreview_pdf_client=sdk_client,
        split_pdf=False,
    )

    worker.process_paper(_projection(openreview_id=None))

    assert sdk_client.calls == []
    assert client.calls == ["https://arxiv.org/pdf/1234.5678.pdf"]


def test_process_paper_uses_http_when_sdk_client_is_none():
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=1))
    worker = PDFDownloader(
        client=client,
        storage=storage,
        openreview_pdf_client=None,
        split_pdf=False,
    )

    worker.process_paper(_projection(openreview_id="OR-HTTP"))

    assert client.calls == ["https://arxiv.org/pdf/1234.5678.pdf"]


def test_process_paper_raises_when_both_urls_missing():
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=1))
    worker = PDFDownloader(client=client, storage=storage)

    with pytest.raises(PdfSourceUrlMissingError):
        worker.process_paper(_projection(openreview_pdf_url=None, arxiv_pdf_url=None))


def test_process_paper_split_multi_page_uploads_full_p1_rest():
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=3))
    worker = PDFDownloader(client=client, storage=storage, split_pdf=True)

    artifact, raw_payload = worker.process_paper(_projection())

    uploaded_keys = [entry["key"] for entry in storage.uploads]
    assert any(key.endswith("/pdfs/full.pdf") for key in uploaded_keys)
    assert any(key.endswith("/pdfs/p1.pdf") for key in uploaded_keys)
    assert any(key.endswith("/pdfs/rest.pdf") for key in uploaded_keys)
    assert raw_payload["split_mode"] == "multi_page"
    assert artifact.storage_location.endswith("/pdfs/full.pdf")


def test_process_paper_split_single_page_uploads_full_and_p1_only():
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=1))
    worker = PDFDownloader(client=client, storage=storage, split_pdf=True)

    _, raw_payload = worker.process_paper(_projection())

    uploaded_keys = [entry["key"] for entry in storage.uploads]
    assert any(key.endswith("/pdfs/full.pdf") for key in uploaded_keys)
    assert any(key.endswith("/pdfs/p1.pdf") for key in uploaded_keys)
    assert not any(key.endswith("/pdfs/rest.pdf") for key in uploaded_keys)
    assert raw_payload["split_mode"] == "single_page"
    assert raw_payload["storage_key_rest"] is None


def test_process_paper_split_failure_degrades_to_full_upload_only(
    caplog: pytest.LogCaptureFixture,
):
    storage = FakeStorage()
    client = FakeClient(b"not-a-valid-pdf")
    worker = PDFDownloader(client=client, storage=storage, split_pdf=True)
    caplog.set_level(
        logging.INFO,
        logger="skg_pipeline.modules.stage4_artifact_processing.pdf_download.worker",
    )

    _, raw_payload = worker.process_paper(_projection())

    uploaded_keys = [entry["key"] for entry in storage.uploads]
    assert any(key.endswith("/pdfs/full.pdf") for key in uploaded_keys)
    assert not any(key.endswith("/pdfs/p1.pdf") for key in uploaded_keys)
    assert not any(key.endswith("/pdfs/rest.pdf") for key in uploaded_keys)
    assert raw_payload["split_mode"] == "degraded"
    events = [getattr(record, "event", None) for record in caplog.records]
    assert "stage4_pdf_download_source_selected" in events
    assert "stage4_pdf_download_fetch_completed" in events
    assert "stage4_pdf_download_split_degraded" in events


def test_process_paper_raw_payload_has_no_binary_bytes():
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=2))
    worker = PDFDownloader(client=client, storage=storage, split_pdf=True)

    _, raw_payload = worker.process_paper(_projection())

    assert all(not isinstance(value, (bytes, bytearray)) for value in raw_payload.values())


def test_process_paper_raw_payload_has_acquisition_method():
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=1))
    worker = PDFDownloader(client=client, storage=storage, split_pdf=False)

    _, raw_payload = worker.process_paper(_projection())

    assert raw_payload["acquisition_method"] == "http"


def test_process_paper_sdk_split_fail_arxiv_fallback(
    caplog: pytest.LogCaptureFixture,
):
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=2))
    sdk_client = FakeOpenReviewPdfClient(b"not-a-valid-pdf")
    worker = PDFDownloader(
        client=client,
        storage=storage,
        openreview_pdf_client=sdk_client,
        split_pdf=True,
    )
    caplog.set_level(
        logging.INFO,
        logger="skg_pipeline.modules.stage4_artifact_processing.pdf_download.worker",
    )

    _, raw_payload = worker.process_paper(_projection(openreview_id="OR-FAIL"))

    assert sdk_client.calls == ["OR-FAIL"]
    assert client.calls == ["https://arxiv.org/pdf/1234.5678.pdf"]
    assert raw_payload["split_mode"] == "multi_page"
    full_uploads = [entry for entry in storage.uploads if entry["key"].endswith("/pdfs/full.pdf")]
    assert len(full_uploads) == 2
    assert full_uploads[-1]["data"] == client.payload
    assert full_uploads[-1]["metadata"]["source_name"] == "arxiv"
    events = [getattr(record, "event", None) for record in caplog.records]
    assert "stage4_pdf_download_sdk_split_failed_arxiv_fallback" in events


def test_process_paper_sdk_ok_split_ok_no_fallback():
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=2))
    sdk_client = FakeOpenReviewPdfClient(_make_pdf_bytes(page_count=2))
    worker = PDFDownloader(
        client=client,
        storage=storage,
        openreview_pdf_client=sdk_client,
        split_pdf=True,
    )

    _, raw_payload = worker.process_paper(_projection(openreview_id="OR-SPLIT-OK"))

    assert sdk_client.calls == ["OR-SPLIT-OK"]
    assert client.calls == []
    assert raw_payload["split_mode"] == "multi_page"
    assert raw_payload["acquisition_method"] == "openreview_sdk"


def test_process_paper_sdk_split_fail_without_arxiv_degrades(
    caplog: pytest.LogCaptureFixture,
):
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=2))
    sdk_client = FakeOpenReviewPdfClient(b"not-a-valid-pdf")
    worker = PDFDownloader(
        client=client,
        storage=storage,
        openreview_pdf_client=sdk_client,
        split_pdf=True,
    )
    caplog.set_level(
        logging.INFO,
        logger="skg_pipeline.modules.stage4_artifact_processing.pdf_download.worker",
    )

    _, raw_payload = worker.process_paper(
        _projection(openreview_id="OR-NO-ARXIV", arxiv_pdf_url=None)
    )

    assert sdk_client.calls == ["OR-NO-ARXIV"]
    assert client.calls == []
    assert raw_payload["split_mode"] == "degraded"
    events = [getattr(record, "event", None) for record in caplog.records]
    assert "stage4_pdf_download_split_degraded" in events


def test_process_paper_raw_payload_has_acquisition_method_sdk():
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=1))
    sdk_client = FakeOpenReviewPdfClient(_make_pdf_bytes(page_count=1))
    worker = PDFDownloader(
        client=client,
        storage=storage,
        openreview_pdf_client=sdk_client,
        split_pdf=False,
    )

    _, raw_payload = worker.process_paper(_projection(openreview_id="OR-SDK"))

    assert raw_payload["acquisition_method"] == "openreview_sdk"


def test_process_paper_raw_payload_has_acquisition_method_http():
    storage = FakeStorage()
    client = FakeClient(_make_pdf_bytes(page_count=1))
    worker = PDFDownloader(client=client, storage=storage, split_pdf=False)

    _, raw_payload = worker.process_paper(_projection(openreview_id=None))

    assert raw_payload["acquisition_method"] == "http"
