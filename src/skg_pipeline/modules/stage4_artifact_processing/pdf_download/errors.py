"""Domain error taxonomy for stage4 pdf_download module."""

from __future__ import annotations


class PdfDownloadError(Exception):
    """Base class for all pdf_download domain errors."""


class PdfSourceUrlMissingError(PdfDownloadError):
    """Raised when neither OpenReview nor arXiv PDF URLs are available."""

    def __init__(self, paper_id: str) -> None:
        super().__init__(f"No PDF source URL available for paper_id='{paper_id}'.")
        self.paper_id = paper_id


class PdfDownloadHttpError(PdfDownloadError):
    """Raised when HTTP download fails with non-timeout transport error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class PdfDownloadTimeoutError(PdfDownloadError):
    """Raised when PDF download times out after retries."""


class OpenReviewPdfFetchError(PdfDownloadError):
    """Raised when openreview-py SDK get_pdf fails on both v1 and v2."""


class PdfAcquisitionError(PdfDownloadError):
    """Raised when all acquisition strategies (SDK + HTTP fallback) fail."""


class PdfContentValidationError(PdfDownloadError):
    """Raised when downloaded content is empty or invalid for PDF processing."""


class PdfSplitError(PdfDownloadError):
    """Raised when in-memory PDF split fails."""


class PdfStorageUploadError(PdfDownloadError):
    """Raised when object storage upload fails."""
