"""Worker logic for stage4 pdf_download module."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from io import BytesIO
from typing import Any, Protocol
from urllib.parse import urlparse

from pypdf import PdfReader, PdfWriter

from skg_pipeline.contracts.models.paper_blocks.artifacts import ArtifactReference
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger
from skg_pipeline.infrastructure.storage.ports.object_storage import (
    ObjectStoragePort,
    StorageUploadError,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_download.client import PDFClient
from skg_pipeline.modules.stage4_artifact_processing.pdf_download.errors import (
    PdfSourceUrlMissingError,
    PdfSplitError,
    PdfStorageUploadError,
)
_DEFAULT_TEMPLATE = (
    "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}"
)
logger = get_logger(__name__)


class OpenReviewPdfClientPort(Protocol):
    """Behavior contract for SDK client wrappers used by the worker."""

    @property
    def last_response_payload(self) -> dict[str, Any]: ...

    def get_pdf_bytes(self, *, openreview_id: str) -> bytes: ...


class PDFDownloader:
    """Download, optionally split, and upload PDF artifacts."""

    def __init__(
        self,
        *,
        client: PDFClient,
        storage: ObjectStoragePort,
        openreview_pdf_client: OpenReviewPdfClientPort | None = None,
        split_pdf: bool = True,
        storage_path_template: str = _DEFAULT_TEMPLATE,
        connect_timeout_seconds: float = 3.0,
        read_timeout_seconds: float = 30.0,
    ) -> None:
        self._client = client
        self._storage = storage
        self._openreview_pdf_client = openreview_pdf_client
        self._split_pdf = split_pdf
        self._storage_path_template = storage_path_template
        self._connect_timeout_seconds = connect_timeout_seconds
        self._read_timeout_seconds = read_timeout_seconds

    def process_paper(self, projection: dict[str, Any]) -> tuple[ArtifactReference, dict]:
        """Process one projected paper and return artifact + telemetry payload."""
        paper_id = str(projection.get("paper_id") or "")
        full_pdf_bytes, source_name, source_url, acquisition_method = self._acquire_pdf_bytes(
            projection=projection
        )
        logger.info(
            "PDF source selected.",
            extra=build_event_extra(
                event="stage4_pdf_download_source_selected",
                status="started",
                paper_id=paper_id,
                source_name=source_name,
                acquisition_method=acquisition_method,
            ),
        )
        logger.info(
            "PDF bytes downloaded.",
            extra=build_event_extra(
                event="stage4_pdf_download_fetch_completed",
                status="completed",
                paper_id=paper_id,
                source_name=source_name,
                acquisition_method=acquisition_method,
                file_size_bytes=len(full_pdf_bytes),
            ),
        )

        storage_prefix = self._build_storage_prefix(projection=projection)
        storage_key_full = f"{storage_prefix}/pdfs/full.pdf"
        storage_key_p1: str | None = None
        storage_key_rest: str | None = None

        try:
            full_uri = self._storage.upload(
                key=storage_key_full,
                data=full_pdf_bytes,
                metadata={"paper_id": paper_id, "source_name": source_name, "part": "full"},
            )
        except StorageUploadError as exc:
            raise PdfStorageUploadError(str(exc)) from exc
        logger.info(
            "Full PDF uploaded.",
            extra=build_event_extra(
                event="stage4_pdf_download_upload_completed",
                status="completed",
                paper_id=paper_id,
                source_name=source_name,
                storage_key=storage_key_full,
            ),
        )

        split_mode = "disabled"
        p1_uri: str | None = None
        rest_uri: str | None = None
        if self._split_pdf:
            try:
                p1_bytes, rest_bytes = self._split_pdf_pages(full_pdf_bytes)
                split_source_name = source_name
                storage_key_p1 = f"{storage_prefix}/pdfs/p1.pdf"
                p1_uri = self._storage.upload(
                    key=storage_key_p1,
                    data=p1_bytes,
                    metadata={
                        "paper_id": paper_id,
                        "source_name": split_source_name,
                        "part": "p1",
                    },
                )
                if rest_bytes is not None:
                    storage_key_rest = f"{storage_prefix}/pdfs/rest.pdf"
                    rest_uri = self._storage.upload(
                        key=storage_key_rest,
                        data=rest_bytes,
                        metadata={
                            "paper_id": paper_id,
                            "source_name": split_source_name,
                            "part": "rest",
                        },
                    )
                    split_mode = "multi_page"
                else:
                    split_mode = "single_page"
                logger.info(
                    "PDF split artifacts uploaded.",
                    extra=build_event_extra(
                        event="stage4_pdf_download_split_completed",
                        status="completed",
                        paper_id=paper_id,
                        source_name=split_source_name,
                        split_mode=split_mode,
                    ),
                )
            except PdfSplitError:
                if acquisition_method == "openreview_sdk":
                    arxiv_url = projection.get("arxiv_pdf_url")
                    if isinstance(arxiv_url, str) and arxiv_url.strip():
                        logger.warning(
                            "SDK split failed; retrying with arXiv HTTP fallback.",
                            extra=build_event_extra(
                                event="stage4_pdf_download_sdk_split_failed_arxiv_fallback",
                                status="retrying",
                                paper_id=paper_id,
                                source_name=source_name,
                            ),
                        )
                        try:
                            fallback_full_pdf_bytes = self._client.download_bytes(
                                url=arxiv_url.strip(),
                                connect_timeout_seconds=self._connect_timeout_seconds,
                                read_timeout_seconds=self._read_timeout_seconds,
                            )
                            source_name = "arxiv"
                            source_url = arxiv_url.strip()
                            full_pdf_bytes = fallback_full_pdf_bytes
                            # Keep split parts and full artifact provenance consistent after fallback.
                            full_uri = self._storage.upload(
                                key=storage_key_full,
                                data=full_pdf_bytes,
                                metadata={
                                    "paper_id": paper_id,
                                    "source_name": source_name,
                                    "part": "full",
                                },
                            )
                            p1_bytes, rest_bytes = self._split_pdf_pages(full_pdf_bytes)
                            split_source_name = source_name
                            if rest_bytes is not None:
                                split_mode = "multi_page"
                            else:
                                split_mode = "single_page"
                            storage_key_p1 = f"{storage_prefix}/pdfs/p1.pdf"
                            p1_uri = self._storage.upload(
                                key=storage_key_p1,
                                data=p1_bytes,
                                metadata={
                                    "paper_id": paper_id,
                                    "source_name": split_source_name,
                                    "part": "p1",
                                },
                            )
                            if rest_bytes is not None:
                                storage_key_rest = f"{storage_prefix}/pdfs/rest.pdf"
                                rest_uri = self._storage.upload(
                                    key=storage_key_rest,
                                    data=rest_bytes,
                                    metadata={
                                        "paper_id": paper_id,
                                        "source_name": split_source_name,
                                        "part": "rest",
                                    },
                                )
                        except Exception:
                            split_mode = "degraded"
                            logger.warning(
                                "PDF split degraded to full-file only.",
                                extra=build_event_extra(
                                    event="stage4_pdf_download_split_degraded",
                                    status="warning",
                                    paper_id=paper_id,
                                    source_name=source_name,
                                ),
                            )
                    else:
                        split_mode = "degraded"
                        logger.warning(
                            "PDF split degraded to full-file only.",
                            extra=build_event_extra(
                                event="stage4_pdf_download_split_degraded",
                                status="warning",
                                paper_id=paper_id,
                                source_name=source_name,
                            ),
                        )
                else:
                    split_mode = "degraded"
                    logger.warning(
                        "PDF split degraded to full-file only.",
                        extra=build_event_extra(
                            event="stage4_pdf_download_split_degraded",
                            status="warning",
                            paper_id=paper_id,
                            source_name=source_name,
                        ),
                    )

        artifact_reference = ArtifactReference(
            artifact_id=f"pdf_{paper_id}",
            artifact_type="pdf",
            storage_location=full_uri,
            file_name="full.pdf",
            file_size_bytes=len(full_pdf_bytes),
            created_at=datetime.now(UTC),
            metadata={
                "source_name": source_name,
                "source_url_host": urlparse(source_url).netloc,
                "source_url_path": urlparse(source_url).path,
                "split_mode": split_mode,
                "split_parts": {
                    "full": full_uri,
                    "p1": p1_uri,
                    "rest": rest_uri,
                },
            },
        )

        transport_payload = self._client.last_response_payload
        if acquisition_method == "openreview_sdk" and self._openreview_pdf_client is not None:
            transport_payload = self._openreview_pdf_client.last_response_payload
        raw_response_payload: dict[str, Any] = {
            "acquisition_method": acquisition_method,
            "source_name": source_name,
            "url_host": transport_payload.get("url_host"),
            "url_path": transport_payload.get("url_path"),
            "http_status_code": transport_payload.get("http_status_code"),
            "content_type": transport_payload.get("content_type"),
            "content_length": transport_payload.get("content_length"),
            "latency_ms": transport_payload.get("latency_ms"),
            "retry_count": transport_payload.get("retry_count", 0),
            "split_mode": split_mode,
            "storage_key_full": storage_key_full,
            "storage_key_p1": storage_key_p1,
            "storage_key_rest": storage_key_rest,
            "account_alias": transport_payload.get("account_alias"),
            "worker_slot": transport_payload.get("worker_slot"),
            "account_index": transport_payload.get("account_index"),
        }

        return artifact_reference, raw_response_payload

    def _acquire_pdf_bytes(self, *, projection: dict[str, Any]) -> tuple[bytes, str, str, str]:
        openreview_id = projection.get("openreview_id")
        if (
            isinstance(openreview_id, str)
            and openreview_id.strip()
            and self._openreview_pdf_client is not None
        ):
            pdf_bytes = self._openreview_pdf_client.get_pdf_bytes(
                openreview_id=openreview_id.strip()
            )
            return pdf_bytes, "openreview", "", "openreview_sdk"
        arxiv_url = projection.get("arxiv_pdf_url")
        if isinstance(arxiv_url, str) and arxiv_url.strip():
            source_url = arxiv_url.strip()
            pdf_bytes = self._client.download_bytes(
                url=source_url,
                connect_timeout_seconds=self._connect_timeout_seconds,
                read_timeout_seconds=self._read_timeout_seconds,
            )
            return pdf_bytes, "arxiv", source_url, "http"
        openreview_url = projection.get("openreview_pdf_url")
        if isinstance(openreview_url, str) and openreview_url.strip():
            source_url = openreview_url.strip()
            pdf_bytes = self._client.download_bytes(
                url=source_url,
                connect_timeout_seconds=self._connect_timeout_seconds,
                read_timeout_seconds=self._read_timeout_seconds,
            )
            return pdf_bytes, "openreview", source_url, "http"

        paper_id = str(projection.get("paper_id") or "")
        raise PdfSourceUrlMissingError(paper_id=paper_id)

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

    def _split_pdf_pages(self, full_pdf_bytes: bytes) -> tuple[bytes, bytes | None]:
        try:
            reader = PdfReader(BytesIO(full_pdf_bytes))
            page_count = len(reader.pages)
            if page_count <= 0:
                raise PdfSplitError("PDF split failed because document has zero pages.")

            p1_writer = PdfWriter()
            p1_writer.add_page(reader.pages[0])
            p1_bytes = BytesIO()
            p1_writer.write(p1_bytes)

            if page_count == 1:
                return p1_bytes.getvalue(), None

            rest_writer = PdfWriter()
            for idx in range(1, page_count):
                rest_writer.add_page(reader.pages[idx])
            rest_bytes = BytesIO()
            rest_writer.write(rest_bytes)
            return p1_bytes.getvalue(), rest_bytes.getvalue()
        except PdfSplitError:
            raise
        except Exception as exc:  # pragma: no cover - library-level parsing failures
            raise PdfSplitError("PDF split parsing failed.") from exc

    @staticmethod
    def _sanitize_path_token(value: Any) -> str:
        raw = str(value).strip().lower() if value is not None else ""
        if not raw:
            return "unknown"
        sanitized = re.sub(r"[^a-z0-9._-]+", "_", raw)
        sanitized = re.sub(r"_+", "_", sanitized).strip("_")
        return sanitized or "unknown"
