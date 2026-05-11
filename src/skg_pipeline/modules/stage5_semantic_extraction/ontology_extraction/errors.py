"""Module-specific exception hierarchy for ontology extraction.

All exceptions carry an ``error_code`` (class-level default, overridable at the
instance constructor) that the workflow's ``_classify_error()`` uses as the
stable key in ``governance.module_failures``.

Exception classification (TRANSIENT vs TERMINAL) is handled by the workflow,
not by the exceptions themselves — see design spec §7.7 for the complete mapping.

Follows the same pattern as ``affiliation_extraction/errors.py``:
class-level ``error_code`` defaults, ``message`` as first positional,
``paper_id`` and ``error_code`` as keyword-only overrides.
"""

from __future__ import annotations


class OntologyExtractionError(Exception):
    """Base class for all ontology-extraction module errors.

    Worker raises these; Workflow catches and classifies as TRANSIENT/TERMINAL.

    Args:
        message: Human-readable error description.
        paper_id: The paper that caused this error.
        error_code: Override the default class-level error_code for fine-grained
            classification (e.g., ``StructureValidationError`` may use
            ``"AUDIT_JSON_UNPARSEABLE"`` instead of ``"CORRECTED_KG_NOT_PARSEABLE"``).
    """

    error_code: str = "ONTOLOGY_EXTRACTION_ERROR"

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


class MissingContentError(OntologyExtractionError):
    """No content available for extraction (no abstract AND no p1 markdown).

    Classification: ALWAYS TERMINAL — data missing, no retry can fix.
    """

    error_code: str = "MISSING_CONTENT"


class StorageDownloadError(OntologyExtractionError):
    """Failed to download p1 markdown from object storage.

    Default classification: TRANSIENT (network issue — retry on ``continue``,
    auto-upgrades to TERMINAL at ``attempt_count >= max_attempts``).

    Override via ``error_code`` parameter:
    - ``"STORAGE_DOWNLOAD_FAILED"`` (default) → TRANSIENT
    - ``"STORAGE_FILE_NOT_FOUND"`` → TERMINAL immediately
    - ``"STORAGE_PERMISSION_DENIED"`` → TERMINAL immediately
    - ``"STORAGE_CONTENT_CORRUPTED"`` → TERMINAL immediately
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


class PromptRenderingError(OntologyExtractionError):
    """Failed to render prompt template (missing placeholder, file not found).

    Classification: TERMINAL — configuration/implementation bug.
    """

    error_code: str = "PROMPT_RENDER_FAILED"


class ContractMappingError(OntologyExtractionError):
    """Failed to map extracted data to Pydantic contract models.

    Classification: TERMINAL — indicates a contract or mapping bug.
    """

    error_code: str = "CONTRACT_MAPPING_FAILED"


class StructureValidationError(OntologyExtractionError):
    """corrected_kg has irrecoverable structural errors (L1/L2 check failure).

    Classification: CONTEXT-DEPENDENT — TRANSIENT if audit parse failure
    (retryable), TERMINAL if structural (non-retryable).
    The ``error_code`` parameter distinguishes:
    - ``"AUDIT_JSON_UNPARSEABLE"`` → TRANSIENT (retryable)
    - ``"EXTRACT_JSON_UNPARSEABLE"`` → TRANSIENT
    - ``"AUDIT_CORRECTED_KG_MISSING"`` → TERMINAL
    - ``"NO_LLM_RESPONSE"`` → TERMINAL
    """

    error_code: str = "CORRECTED_KG_NOT_PARSEABLE"


class OntologyExtractionFailedError(OntologyExtractionError):
    """Umbrella — extraction failed after all retries exhausted.

    Classification: CONTEXT-DEPENDENT — TRANSIENT if retries remain,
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
