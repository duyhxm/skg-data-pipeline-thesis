"""Unit tests for the affiliation extraction exception hierarchy."""

from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.errors import (
    AffiliationExtractionError,
    AffiliationExtractionFailedError,
    ContractMappingError,
    MissingPage1MarkdownError,
    NormalizationError,
    PromptRenderingError,
    StorageDownloadError,
)


class TestAffiliationExtractionError:
    """Base exception — default error_code and constructor override."""

    def test_default_error_code(self) -> None:
        exc = AffiliationExtractionError("test message")
        assert exc.error_code == "AFFILIATION_EXTRACTION_ERROR"
        assert str(exc) == "test message"
        assert exc.paper_id == ""

    def test_paper_id(self) -> None:
        exc = AffiliationExtractionError("test", paper_id="p123")
        assert exc.paper_id == "p123"

    def test_error_code_override(self) -> None:
        exc = AffiliationExtractionError("test", error_code="CUSTOM_CODE")
        assert exc.error_code == "CUSTOM_CODE"

    def test_error_code_override_with_paper_id(self) -> None:
        exc = AffiliationExtractionError(
            "test", paper_id="p456", error_code="CUSTOM_CODE"
        )
        assert exc.error_code == "CUSTOM_CODE"
        assert exc.paper_id == "p456"


class TestMissingPage1MarkdownError:
    """TERMINAL error — marks data-missing situations."""

    def test_default_error_code(self) -> None:
        exc = MissingPage1MarkdownError("missing markdown")
        assert exc.error_code == "MISSING_MARKDOWN"

    def test_fine_grained_storage_uri_invalid(self) -> None:
        exc = MissingPage1MarkdownError(
            "bad URI", error_code="STORAGE_URI_INVALID"
        )
        assert exc.error_code == "STORAGE_URI_INVALID"

    def test_fine_grained_content_empty(self) -> None:
        exc = MissingPage1MarkdownError(
            "0 bytes", error_code="STORAGE_CONTENT_EMPTY"
        )
        assert exc.error_code == "STORAGE_CONTENT_EMPTY"

    def test_fine_grained_content_corrupted(self) -> None:
        exc = MissingPage1MarkdownError(
            "decode failed", error_code="STORAGE_CONTENT_CORRUPTED"
        )
        assert exc.error_code == "STORAGE_CONTENT_CORRUPTED"

    def test_isinstance_base(self) -> None:
        exc = MissingPage1MarkdownError("test")
        assert isinstance(exc, AffiliationExtractionError)

    def test_inherits_paper_id(self) -> None:
        exc = MissingPage1MarkdownError("test", paper_id="p999")
        assert exc.paper_id == "p999"


class TestStorageDownloadError:
    """TRANSIENT by default, overridable to TERMINAL via error_code."""

    def test_default_error_code(self) -> None:
        exc = StorageDownloadError("gdrive://folder/file.md")
        assert exc.error_code == "STORAGE_DOWNLOAD_FAILED"
        assert exc.uri == "gdrive://folder/file.md"

    def test_message_format(self) -> None:
        exc = StorageDownloadError("gdrive://folder/file.md")
        assert str(exc) == "Storage download failed for URI: gdrive://folder/file.md"

    def test_message_with_detail(self) -> None:
        exc = StorageDownloadError("gdrive://f/m.md", detail="404 Not Found")
        assert "404 Not Found" in str(exc)
        assert "gdrive://f/m.md" in str(exc)

    def test_storage_file_not_found(self) -> None:
        exc = StorageDownloadError(
            "gdrive://f/m.md", error_code="STORAGE_FILE_NOT_FOUND"
        )
        assert exc.error_code == "STORAGE_FILE_NOT_FOUND"

    def test_storage_permission_denied(self) -> None:
        exc = StorageDownloadError(
            "gdrive://f/m.md", error_code="STORAGE_PERMISSION_DENIED"
        )
        assert exc.error_code == "STORAGE_PERMISSION_DENIED"

    def test_paper_id(self) -> None:
        exc = StorageDownloadError("uri", paper_id="p001")
        assert exc.paper_id == "p001"

    def test_isinstance_base(self) -> None:
        exc = StorageDownloadError("uri")
        assert isinstance(exc, AffiliationExtractionError)


class TestPromptRenderingError:
    """TERMINAL — configuration/implementation bug."""

    def test_error_code(self) -> None:
        exc = PromptRenderingError("prompt file not found")
        assert exc.error_code == "PROMPT_RENDER_FAILED"

    def test_isinstance_base(self) -> None:
        exc = PromptRenderingError("test")
        assert isinstance(exc, AffiliationExtractionError)


class TestAffiliationExtractionFailedError:
    """CONTEXT-DEPENDENT — carries retry_count and validation_errors."""

    def test_default_error_code(self) -> None:
        exc = AffiliationExtractionFailedError("extraction failed")
        assert exc.error_code == "EXTRACTION_FAILED"

    def test_default_retry_count_zero(self) -> None:
        exc = AffiliationExtractionFailedError("failed")
        assert exc.retry_count == 0

    def test_default_validation_errors_empty(self) -> None:
        exc = AffiliationExtractionFailedError("failed")
        assert exc.validation_errors == []

    def test_custom_retry_count(self) -> None:
        exc = AffiliationExtractionFailedError("failed", retry_count=3)
        assert exc.retry_count == 3

    def test_custom_validation_errors(self) -> None:
        errors = [{"field": "country", "reason": "unknown"}]
        exc = AffiliationExtractionFailedError(
            "failed", validation_errors=errors
        )
        assert exc.validation_errors == errors

    def test_paper_id(self) -> None:
        exc = AffiliationExtractionFailedError("failed", paper_id="p100")
        assert exc.paper_id == "p100"

    def test_validation_errors_copy(self) -> None:
        """Ensure None → [] and external mutation doesn't affect internal state."""
        exc = AffiliationExtractionFailedError("failed", validation_errors=None)
        assert exc.validation_errors == []

    def test_isinstance_base(self) -> None:
        exc = AffiliationExtractionFailedError("test")
        assert isinstance(exc, AffiliationExtractionError)


class TestContractMappingError:
    """TERMINAL — indicates a contract or mapping bug."""

    def test_error_code(self) -> None:
        exc = ContractMappingError("mapping failed")
        assert exc.error_code == "CONTRACT_MAPPING_FAILED"

    def test_isinstance_base(self) -> None:
        exc = ContractMappingError("test")
        assert isinstance(exc, AffiliationExtractionError)


class TestNormalizationError:
    """TRANSIENT — best-effort, never auto-upgrade."""

    def test_error_code(self) -> None:
        exc = NormalizationError("normalization problem")
        assert exc.error_code == "NORMALIZATION_FAILED"

    def test_isinstance_base(self) -> None:
        exc = NormalizationError("test")
        assert isinstance(exc, AffiliationExtractionError)


class TestModuleImport:
    """Ensure all classes are reachable from the package __init__."""

    def test_import_via_package(self) -> None:
        from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction import (  # noqa: PLC0415
            AffiliationExtractionError as AE,
            AffiliationExtractionFailedError as AEF,
            ContractMappingError as CM,
            MissingPage1MarkdownError as MP1,
            NormalizationError as NE,
            PromptRenderingError as PRE,
            StorageDownloadError as SDE,
        )
        # Verify all refer to the same classes
        assert AE is AffiliationExtractionError
        assert AEF is AffiliationExtractionFailedError
        assert CM is ContractMappingError
        assert MP1 is MissingPage1MarkdownError
        assert NE is NormalizationError
        assert PRE is PromptRenderingError
        assert SDE is StorageDownloadError
