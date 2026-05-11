"""Module-specific exception hierarchy for affiliation extraction.

All exceptions carry an ``error_code`` (class-level default, overridable at the
instance constructor) that the workflow's ``_classify_error()`` uses as the
stable key in ``governance.module_failures``.

Exception classification (TRANSIENT vs TERMINAL) is handled by the workflow,
not by the exceptions themselves — see design spec §7.7 for the complete mapping.
"""

from __future__ import annotations


class AffiliationExtractionError(Exception):
    """Base class for all affiliation-extraction module errors.

    Worker raises these; Workflow catches and classifies as TRANSIENT/TERMINAL.

    Args:
        message: Human-readable error description.
        paper_id: The paper that caused this error.
        error_code: Override the default class-level error_code for fine-grained
            classification (e.g., ``StorageDownloadError`` may use
            ``"STORAGE_FILE_NOT_FOUND"`` instead of ``"STORAGE_DOWNLOAD_FAILED"``).
    """

    error_code: str = "AFFILIATION_EXTRACTION_ERROR"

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


class MissingPage1MarkdownError(AffiliationExtractionError):
    """Page-1 markdown content is absent, empty, or corrupted.

    **Classification: ALWAYS TERMINAL** — data missing, no retry can fix.

    Covers: URI not in MongoDB, URI invalid, downloaded content empty/corrupted.

    Use ``error_code`` parameter for fine-grained codes:
    - ``"MISSING_MARKDOWN"`` (default) — URI absent or null
    - ``"STORAGE_URI_INVALID"`` — URI format invalid
    - ``"STORAGE_CONTENT_EMPTY"`` — downloaded 0 bytes
    - ``"STORAGE_CONTENT_CORRUPTED"`` — bytes not valid UTF-8
    """

    error_code: str = "MISSING_MARKDOWN"


class StorageDownloadError(AffiliationExtractionError):
    """Failed to download markdown content from object storage (GDrive/Local).

    **Default classification**: TRANSIENT (network issue — retry on ``continue``,
    auto-upgrades to TERMINAL at ``attempt_count >= max_attempts``).

    **Override via ``error_code`` parameter** (checked explicitly in
    ``_classify_error()``):
    - ``"STORAGE_DOWNLOAD_FAILED"`` (default) — general network/storage error
      → TRANSIENT
    - ``"STORAGE_FILE_NOT_FOUND"`` — file deleted from GDrive (404)
      → **TERMINAL immediately**
    - ``"STORAGE_PERMISSION_DENIED"`` — GDrive 403
      → **TERMINAL immediately**

    The ``error_code`` parameter overrides the instance-level ``error_code``
    attribute. ``_classify_error()`` reads ``exc.error_code`` and branches
    accordingly.
    """

    error_code: str = "STORAGE_DOWNLOAD_FAILED"

    def __init__(
        self,
        uri: str,
        detail: str = "",
        *,
        paper_id: str = "",
        error_code: str | None = None,
    ) -> None:
        self.uri = uri
        message = f"Storage download failed for URI: {uri}"
        if detail:
            message = f"{message} - {detail}"
        super().__init__(message, paper_id=paper_id, error_code=error_code)


class PromptRenderingError(AffiliationExtractionError):
    """Prompt template failed to render (file missing, placeholder unresolved).

    **Classification: TERMINAL** — configuration/implementation bug.
    """

    error_code: str = "PROMPT_RENDER_FAILED"


class AffiliationExtractionFailedError(AffiliationExtractionError):
    """Extraction pipeline failed — validation not passed even after retries.

    **Classification: CONTEXT-DEPENDENT** — TRANSIENT if retries remain,
    TERMINAL if exhausted. The Workflow re-classifies based on retry_count
    vs max_attempts (cross-run limit).
    """

    error_code: str = "EXTRACTION_FAILED"

    def __init__(
        self,
        message: str,
        *,
        retry_count: int = 0,
        validation_errors: list[dict] | None = None,
        paper_id: str = "",
    ) -> None:
        super().__init__(message, paper_id=paper_id)
        self.retry_count = retry_count
        self.validation_errors = validation_errors or []


class ContractMappingError(AffiliationExtractionError):
    """Failed to map validated LLM output to contract Pydantic models.

    **Classification: TERMINAL** — indicates a contract or mapping bug.
    """

    error_code: str = "CONTRACT_MAPPING_FAILED"


class NormalizationError(AffiliationExtractionError):
    """Country normalization encountered a non-fatal error (best-effort step).

    **Classification: TRANSIENT** (warning-level, non-blocking —
    ``ContinueOnError`` policy). Never auto-upgrades to TERMINAL.
    """

    error_code: str = "NORMALIZATION_FAILED"
