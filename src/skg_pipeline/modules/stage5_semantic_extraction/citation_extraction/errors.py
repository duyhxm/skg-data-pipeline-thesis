"""Module-specific exception hierarchy for citation extraction.

All exceptions carry an ``error_code`` (class-level default, overridable at the
instance constructor) that the workflow's ``_classify_error()`` uses as the
stable key in ``governance.module_failures``.

Exception classification (TRANSIENT vs TERMINAL) is handled by the workflow,
not by the exceptions themselves — see ``data-model.md`` §2.3 for the complete
``FailureType`` semantics and ``citation-extraction.md`` §7.6 for per-error
classification rules.
"""

from __future__ import annotations


class CitationExtractionError(Exception):
    """Base class for all citation_extraction errors.

    Each subclass carries a stable ``error_code`` for ``module_failures``
    control-plane writes. The workflow catches these and classifies the
    outcome as TRANSIENT or TERMINAL per ``FailureType`` semantics.

    Args:
        message: Human-readable error description.
        paper_id: The paper that caused this error, if per-paper.
        error_code: Override the default class-level error_code for
            fine-grained classification (e.g., ``StorageDownloadError``
            may use ``"STORAGE_FILE_NOT_FOUND"`` instead of
            ``"STORAGE_DOWNLOAD_FAILED"``).
    """

    error_code: str = "CITATION_EXTRACTION_ERROR"

    def __init__(
        self,
        message: str,
        *,
        paper_id: str = "",
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.paper_id = paper_id
        if error_code is not None:
            self.error_code = error_code
        self.message = message


class MissingMarkdownError(CitationExtractionError):
    """URI absent / null / empty / invalid.

    **Classification: ALWAYS TERMINAL** — no retry can fix missing data.
    The URI stored in ``artifacts.markdown.metadata.parsed_parts.rest`` is
    absent, null, empty, or malformed. The paper cannot be processed without
    manual intervention to repair the markdown artifact.
    """

    error_code: str = "MISSING_MARKDOWN"


class StorageDownloadError(CitationExtractionError):
    """``download_by_uri()`` failed.

    **Default classification**: TRANSIENT (network issue — retryable).
    Override via ``error_code`` parameter for TERMINAL cases:

    - ``"STORAGE_DOWNLOAD_FAILED"`` (default) — general network/storage error
      → TRANSIENT
    - ``"STORAGE_FILE_NOT_FOUND"`` — file deleted from GDrive (404)
      → **TERMINAL immediately**
    - ``"STORAGE_PERMISSION_DENIED"`` — GDrive 403
      → **TERMINAL immediately**

    The ``error_code`` parameter overrides the instance-level ``error_code``
    attribute. The workflow's ``_classify_error()`` reads ``exc.error_code``
    and branches accordingly.

    Args:
        uri: The object storage URI that failed to download.
        detail: Additional context about the failure (e.g., HTTP status).
        paper_id: The paper being processed when the error occurred.
        error_code: Override the default error code for TERMINAL cases.
    """

    error_code: str = "STORAGE_DOWNLOAD_FAILED"

    def __init__(
        self,
        uri: str,
        detail: str = "",
        paper_id: str = "",
        error_code: str | None = None,
    ) -> None:
        self.uri = uri
        self.detail = detail
        message = f"Storage download failed for URI: {uri}"
        if detail:
            message = f"{message} - {detail}"
        super().__init__(message, paper_id=paper_id, error_code=error_code)


class ExtractionFailedError(CitationExtractionError):
    """All chunks for a paper failed extraction/validation.

    **Classification: CONTEXT-DEPENDENT** — TRANSIENT if ``attempt_count`` <
    ``max_attempts``, TERMINAL if exhausted. The workflow re-classifies based
    on the cross-run auto-upgrade threshold.

    Args:
        message: Human-readable error description.
        failed_chunks: Number of chunks that failed extraction/validation.
        total_chunks: Total number of chunks for this paper.
        paper_id: The paper that caused this error.
    """

    error_code: str = "EXTRACTION_ALL_CHUNKS_FAILED"

    def __init__(
        self,
        message: str,
        *,
        failed_chunks: int,
        total_chunks: int,
        paper_id: str = "",
    ) -> None:
        super().__init__(message, paper_id=paper_id)
        self.failed_chunks = failed_chunks
        self.total_chunks = total_chunks


class PromptLoadingError(CitationExtractionError):
    """``extraction.prompt.md`` missing, unreadable, or ``_split_system_user()`` failed.

    **Classification: RUN-LEVEL FATAL** — NOT a per-paper error.
    Caught at workflow startup (before the paper loop). The workflow raises
    ``FatalConfigError`` wrapping this exception, causing the engine to mark
    the entire module run as FAILED without patching any papers. This is
    correct because a broken prompt affects ALL papers equally.
    """

    error_code: str = "PROMPT_LOAD_FAILED"
