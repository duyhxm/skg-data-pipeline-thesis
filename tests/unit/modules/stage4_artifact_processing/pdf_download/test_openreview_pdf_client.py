from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.modules.stage4_artifact_processing.pdf_download.errors import (
    OpenReviewPdfFetchError,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_download.openreview_pdf_client import (
    OpenReviewAccountCredentials,
    OpenReviewPdfClient,
    OpenReviewPdfClientPool,
)


def _build_client(*, max_retries: int = 1) -> tuple[OpenReviewPdfClient, MagicMock, MagicMock]:
    client_v1 = MagicMock()
    client_v2 = MagicMock()
    with (
        patch(
            "skg_pipeline.modules.stage4_artifact_processing.pdf_download.openreview_pdf_client.openreview.Client",
            return_value=client_v1,
        ),
        patch(
            "skg_pipeline.modules.stage4_artifact_processing.pdf_download.openreview_pdf_client.openreview.api.OpenReviewClient",
            return_value=client_v2,
        ),
    ):
        client = OpenReviewPdfClient(
            username="user",
            password="pass",
            max_retries=max_retries,
            retry_backoff_seconds=0.5,
        )
    return client, client_v1, client_v2


def test_get_pdf_bytes_v1_success():
    client, client_v1, client_v2 = _build_client()
    client_v1.get_pdf.return_value = b"%PDF-v1"

    payload = client.get_pdf_bytes(openreview_id="OR-1")

    assert payload == b"%PDF-v1"
    client_v1.get_pdf.assert_called_once_with("OR-1")
    client_v2.get_pdf.assert_not_called()


def test_get_pdf_bytes_v1_fail_fallback_v2_success():
    client, client_v1, client_v2 = _build_client(max_retries=0)
    client_v1.get_pdf.side_effect = RuntimeError("v1 down")
    client_v2.get_pdf.return_value = b"%PDF-v2"

    payload = client.get_pdf_bytes(openreview_id="OR-2")

    assert payload == b"%PDF-v2"
    client_v1.get_pdf.assert_called_once_with("OR-2")
    client_v2.get_pdf.assert_called_once_with("OR-2")


def test_get_pdf_bytes_both_fail_raises_error():
    client, client_v1, client_v2 = _build_client(max_retries=0)
    client_v1.get_pdf.side_effect = RuntimeError("v1 down")
    client_v2.get_pdf.side_effect = RuntimeError("v2 down")

    with pytest.raises(OpenReviewPdfFetchError):
        client.get_pdf_bytes(openreview_id="OR-3")

    client_v1.get_pdf.assert_called_once_with("OR-3")
    client_v2.get_pdf.assert_called_once_with("OR-3")


def test_get_pdf_bytes_empty_payload_raises_error():
    client, client_v1, client_v2 = _build_client(max_retries=0)
    client_v1.get_pdf.side_effect = RuntimeError("v1 down")
    client_v2.get_pdf.return_value = b""

    with pytest.raises(OpenReviewPdfFetchError, match="failed for openreview_id"):
        client.get_pdf_bytes(openreview_id="OR-4")

    client_v1.get_pdf.assert_called_once_with("OR-4")
    client_v2.get_pdf.assert_called_once_with("OR-4")


def test_retry_on_v1_before_fallback():
    client, client_v1, client_v2 = _build_client(max_retries=2)
    client_v1.get_pdf.side_effect = [
        RuntimeError("v1 fail-1"),
        RuntimeError("v1 fail-2"),
        RuntimeError("v1 fail-3"),
    ]
    client_v2.get_pdf.return_value = b"%PDF-v2"

    with patch(
        "skg_pipeline.modules.stage4_artifact_processing.pdf_download.openreview_pdf_client.time.sleep"
    ) as sleep_mock:
        payload = client.get_pdf_bytes(openreview_id="OR-5")

    assert payload == b"%PDF-v2"
    assert client_v1.get_pdf.call_count == 3
    client_v2.get_pdf.assert_called_once_with("OR-5")
    assert sleep_mock.call_count == 2
    sleep_mock.assert_any_call(0.5)
    sleep_mock.assert_any_call(1.0)


def test_last_response_payload_on_v1_success():
    client, client_v1, client_v2 = _build_client(max_retries=1)
    client_v1.get_pdf.return_value = b"%PDF-v1-payload"

    client.get_pdf_bytes(openreview_id="OR-6")
    payload = client.last_response_payload

    assert payload["acquisition_method"] == "openreview_sdk"
    assert payload["client_used"] == "v1"
    assert payload["pdf_size_bytes"] == len(b"%PDF-v1-payload")
    assert payload["retries_used"] == 0
    assert isinstance(payload["latency_ms"], int)
    assert "pdf_bytes" not in payload
    client_v2.get_pdf.assert_not_called()


def test_last_response_payload_on_v2_fallback():
    client, client_v1, client_v2 = _build_client(max_retries=1)
    client_v1.get_pdf.side_effect = [RuntimeError("v1 fail-1"), RuntimeError("v1 fail-2")]
    client_v2.get_pdf.return_value = b"%PDF-v2-payload"

    with patch(
        "skg_pipeline.modules.stage4_artifact_processing.pdf_download.openreview_pdf_client.time.sleep"
    ):
        client.get_pdf_bytes(openreview_id="OR-7")
    payload = client.last_response_payload

    assert payload["acquisition_method"] == "openreview_sdk"
    assert payload["client_used"] == "v2"
    assert payload["pdf_size_bytes"] == len(b"%PDF-v2-payload")
    assert payload["retries_used"] == 1
    assert isinstance(payload["latency_ms"], int)


def test_thread_safety_no_shared_mutable_state():
    client_a, client_a_v1, _ = _build_client(max_retries=0)
    client_b, client_b_v1, _ = _build_client(max_retries=0)
    client_a_v1.get_pdf.return_value = b"%PDF-A"
    client_b_v1.get_pdf.return_value = b"%PDF-B"

    client_a.get_pdf_bytes(openreview_id="OR-A")
    client_b.get_pdf_bytes(openreview_id="OR-B")

    payload_a = client_a.last_response_payload
    payload_b = client_b.last_response_payload
    payload_a["client_used"] = "tampered"
    payload_a["pdf_size_bytes"] = -1

    # Returned payload is a copy (no external mutation leak).
    assert client_a.last_response_payload["client_used"] == "v1"
    assert client_a.last_response_payload["pdf_size_bytes"] == len(b"%PDF-A")
    # Separate instances keep independent internal state.
    assert payload_b["pdf_size_bytes"] == len(b"%PDF-B")
    assert client_b.last_response_payload["pdf_size_bytes"] == len(b"%PDF-B")


def test_client_pool_initializes_one_shared_client_per_account():
    account_a = OpenReviewAccountCredentials(username="user_a", password="pass_a", alias="acc_a")
    account_b = OpenReviewAccountCredentials(username="user_b", password="pass_b", alias="acc_b")
    created_clients: list[OpenReviewPdfClient] = []

    def _factory(**kwargs):
        client = MagicMock()
        client.get_pdf_bytes.return_value = b"%PDF"
        client.last_response_payload = {
            "acquisition_method": "openreview_sdk",
            "client_used": "v1",
            "latency_ms": 10,
            "pdf_size_bytes": 4,
            "retries_used": 0,
        }
        created_clients.append((kwargs, client))
        return client

    with patch(
        "skg_pipeline.modules.stage4_artifact_processing.pdf_download.openreview_pdf_client.OpenReviewPdfClient",
        side_effect=_factory,
    ):
        pool = OpenReviewPdfClientPool(
            accounts=[account_a, account_b],
            workers=4,
        )
        for account_idx in range(2):
            pool._client_for_account_idx(account_idx)  # type: ignore[attr-defined]

    assert len(created_clients) == 2
    assert created_clients[0][0]["username"] == "user_a"
    assert created_clients[1][0]["username"] == "user_b"
