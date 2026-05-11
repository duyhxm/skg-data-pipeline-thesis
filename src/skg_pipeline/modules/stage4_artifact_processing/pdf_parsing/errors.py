"""Domain error taxonomy for stage4 pdf_parsing module."""

from __future__ import annotations


class PdfParsingError(Exception):
    """Base class for all pdf_parsing domain errors."""


class PdfArtifactMissingError(PdfParsingError):
    """Raised when required PDF artifact metadata is missing."""


class PdfStorageReadError(PdfParsingError):
    """Raised when object storage cannot provide PDF bytes."""


class PdfParseEngineError(PdfParsingError):
    """Raised when parser engine fails while converting PDF to markdown."""


class PdfParseEmptyResultError(PdfParsingError):
    """Raised when parser engine returns an empty markdown result."""


class MarkdownStorageUploadError(PdfParsingError):
    """Raised when markdown upload to object storage fails."""
