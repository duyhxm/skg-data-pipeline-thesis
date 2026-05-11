from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from requests.exceptions import RequestException, Timeout

from skg_pipeline.config.models import PdfDownloadRetryConfig
from skg_pipeline.modules.stage4_artifact_processing.pdf_download.client import PDFClient
from skg_pipeline.modules.stage4_artifact_processing.pdf_download.errors import (
    PdfDownloadHttpError,
    PdfDownloadTimeoutError,
)


def _response(*, status_code: int, content: bytes = b"%PDF", content_type: str = "application/pdf"):
    return SimpleNamespace(
        status_code=status_code,
        content=content,
        headers={"Content-Type": content_type, "Content-Length": str(len(content))},
    )


def test_download_retries_only_on_retryable_status_codes():
    session = MagicMock()
    session.get.side_effect = [_response(status_code=500), _response(status_code=200)]
    slept: list[float] = []
    client = PDFClient(
        retry_config=PdfDownloadRetryConfig(
            max_retries=2,
            initial_delay_seconds=0.1,
            backoff_factor=2.0,
            max_delay_seconds=1.0,
            retry_on_status_codes=[429, 500, 502, 503, 504],
        ),
        session=session,
        sleep_fn=slept.append,
    )

    payload = client.download_bytes(
        url="https://example.org/file.pdf",
        connect_timeout_seconds=1.0,
        read_timeout_seconds=2.0,
    )

    assert payload == b"%PDF"
    assert session.get.call_count == 2
    assert slept == [0.1]
    assert client.last_response_payload["retry_count"] == 1


@pytest.mark.parametrize("status_code", [403, 404])
def test_download_does_not_retry_on_403_or_404(status_code: int):
    session = MagicMock()
    session.get.side_effect = [_response(status_code=status_code)]
    slept: list[float] = []
    client = PDFClient(
        retry_config=PdfDownloadRetryConfig(max_retries=4),
        session=session,
        sleep_fn=slept.append,
    )

    with pytest.raises(PdfDownloadHttpError) as exc_info:
        client.download_bytes(
            url="https://example.org/missing.pdf",
            connect_timeout_seconds=1.0,
            read_timeout_seconds=2.0,
        )

    assert exc_info.value.status_code == status_code
    assert session.get.call_count == 1
    assert slept == []


def test_download_maps_timeout_to_domain_error():
    session = MagicMock()
    session.get.side_effect = Timeout("read timeout")
    slept: list[float] = []
    client = PDFClient(
        retry_config=PdfDownloadRetryConfig(max_retries=1, initial_delay_seconds=0.2),
        session=session,
        sleep_fn=slept.append,
    )

    with pytest.raises(PdfDownloadTimeoutError):
        client.download_bytes(
            url="https://example.org/slow.pdf",
            connect_timeout_seconds=1.0,
            read_timeout_seconds=2.0,
        )

    assert session.get.call_count == 2
    assert slept == [0.2]


def test_download_maps_transport_error_to_http_domain_error():
    session = MagicMock()
    session.get.side_effect = RequestException("connection reset")
    slept: list[float] = []
    client = PDFClient(
        retry_config=PdfDownloadRetryConfig(max_retries=1, initial_delay_seconds=0.2),
        session=session,
        sleep_fn=slept.append,
    )

    with pytest.raises(PdfDownloadHttpError) as exc_info:
        client.download_bytes(
            url="https://example.org/down.pdf",
            connect_timeout_seconds=1.0,
            read_timeout_seconds=2.0,
        )

    assert exc_info.value.status_code is None
    assert session.get.call_count == 2
    assert slept == [0.2]
