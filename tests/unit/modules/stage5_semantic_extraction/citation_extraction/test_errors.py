"""Unit tests for the citation extraction exception hierarchy."""

from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.errors import (
    CitationExtractionError,
    ExtractionFailedError,
    MissingMarkdownError,
    PromptLoadingError,
    StorageDownloadError,
)


class TestCitationExtractionError:
    """Base exception — default error_code and constructor override."""

    def test_default_error_code(self) -> None:
        exc = CitationExtractionError("test message")
        assert exc.error_code == "CITATION_EXTRACTION_ERROR"
        assert str(exc) == "test message"
        assert exc.paper_id == ""

    def test_paper_id(self) -> None:
        exc = CitationExtractionError("test", paper_id="p123")
        assert exc.paper_id == "p123"

    def test_error_code_override(self) -> None:
        exc = CitationExtractionError("test", error_code="CUSTOM_CODE")
        assert exc.error_code == "CUSTOM_CODE"

    def test_error_code_override_with_paper_id(self) -> None:
        exc = CitationExtractionError(
            "test", paper_id="p456", error_code="CUSTOM_CODE"
        )
        assert exc.error_code == "CUSTOM_CODE"
        assert exc.paper_id == "p456"

    def test_message_stored(self) -> None:
        exc = CitationExtractionError("something went wrong")
        assert exc.message == "something went wrong"


class TestMissingMarkdownError:
    """TERMINAL error — marks missing/empty/invalid markdown URIs."""

    def test_default_error_code(self) -> None:
        exc = MissingMarkdownError("missing markdown URI")
        assert exc.error_code == "MISSING_MARKDOWN"

    def test_str_representation(self) -> None:
        exc = MissingMarkdownError("URI absent")
        assert str(exc) == "URI absent"

    def test_isinstance_base(self) -> None:
        exc = MissingMarkdownError("test")
        assert isinstance(exc, CitationExtractionError)

    def test_inherits_paper_id(self) -> None:
        exc = MissingMarkdownError("test", paper_id="p999")
        assert exc.paper_id == "p999"

    def test_inherits_message(self) -> None:
        exc = MissingMarkdownError("no markdown found")
        assert exc.message == "no markdown found"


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

    def test_empty_detail(self) -> None:
        exc = StorageDownloadError("gdrive://f/m.md", detail="")
        assert str(exc) == "Storage download failed for URI: gdrive://f/m.md"

    def test_storage_file_not_found_terminal(self) -> None:
        exc = StorageDownloadError(
            "gdrive://f/m.md", error_code="STORAGE_FILE_NOT_FOUND",
        )
        assert exc.error_code == "STORAGE_FILE_NOT_FOUND"

    def test_storage_permission_denied_terminal(self) -> None:
        exc = StorageDownloadError(
            "gdrive://f/m.md", error_code="STORAGE_PERMISSION_DENIED",
        )
        assert exc.error_code == "STORAGE_PERMISSION_DENIED"

    def test_paper_id(self) -> None:
        exc = StorageDownloadError("uri", paper_id="p001")
        assert exc.paper_id == "p001"

    def test_isinstance_base(self) -> None:
        exc = StorageDownloadError("uri")
        assert isinstance(exc, CitationExtractionError)

    def test_detail_stored(self) -> None:
        exc = StorageDownloadError("uri", detail="timeout")
        assert exc.detail == "timeout"


class TestExtractionFailedError:
    """CONTEXT-DEPENDENT — carries failed_chunks and total_chunks."""

    def test_default_error_code(self) -> None:
        exc = ExtractionFailedError("all chunks failed", failed_chunks=5, total_chunks=5)
        assert exc.error_code == "EXTRACTION_ALL_CHUNKS_FAILED"

    def test_stores_counts(self) -> None:
        exc = ExtractionFailedError("failed", failed_chunks=3, total_chunks=10)
        assert exc.failed_chunks == 3
        assert exc.total_chunks == 10

    def test_zero_failed_chunks(self) -> None:
        exc = ExtractionFailedError("test", failed_chunks=0, total_chunks=0)
        assert exc.failed_chunks == 0
        assert exc.total_chunks == 0

    def test_partial_failure_counts(self) -> None:
        exc = ExtractionFailedError("partial", failed_chunks=2, total_chunks=8)
        assert exc.failed_chunks == 2
        assert exc.total_chunks == 8

    def test_paper_id(self) -> None:
        exc = ExtractionFailedError(
            "failed", failed_chunks=1, total_chunks=3, paper_id="p100",
        )
        assert exc.paper_id == "p100"

    def test_isinstance_base(self) -> None:
        exc = ExtractionFailedError("test", failed_chunks=1, total_chunks=2)
        assert isinstance(exc, CitationExtractionError)

    def test_message_stored(self) -> None:
        exc = ExtractionFailedError(
            "all chunks failed", failed_chunks=5, total_chunks=5,
        )
        assert exc.message == "all chunks failed"


class TestPromptLoadingError:
    """RUN-LEVEL FATAL — not a per-paper error."""

    def test_error_code(self) -> None:
        exc = PromptLoadingError("prompt.md not found")
        assert exc.error_code == "PROMPT_LOAD_FAILED"

    def test_isinstance_base(self) -> None:
        exc = PromptLoadingError("test")
        assert isinstance(exc, CitationExtractionError)

    def test_message_stored(self) -> None:
        exc = PromptLoadingError("_split_system_user() failed")
        assert exc.message == "_split_system_user() failed"


class TestErrorCodeOverride:
    """Verify error_code override via constructor parameter."""

    def test_base_error_code_override(self) -> None:
        exc = CitationExtractionError("test", error_code="OVERRIDDEN")
        assert exc.error_code == "OVERRIDDEN"

    def test_missing_markdown_override(self) -> None:
        exc = MissingMarkdownError("test", error_code="STORAGE_URI_INVALID")
        assert exc.error_code == "STORAGE_URI_INVALID"

    def test_prompt_loading_override(self) -> None:
        exc = PromptLoadingError("test", error_code="OVERRIDDEN")
        assert exc.error_code == "OVERRIDDEN"

    def test_override_does_not_affect_class_level(self) -> None:
        exc = CitationExtractionError("test", error_code="INSTANCE_CODE")
        assert exc.error_code == "INSTANCE_CODE"
        # Class-level should remain unchanged
        assert CitationExtractionError.error_code == "CITATION_EXTRACTION_ERROR"


class TestModuleImport:
    """Ensure all classes are reachable from the package __init__."""

    def test_import_via_package(self) -> None:
        from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction import (  # noqa: PLC0415
            CitationExtractionError as CE,
            ExtractionFailedError as EF,
            MissingMarkdownError as MM,
            PromptLoadingError as PL,
            StorageDownloadError as SD,
        )
        assert CE is CitationExtractionError
        assert EF is ExtractionFailedError
        assert MM is MissingMarkdownError
        assert PL is PromptLoadingError
        assert SD is StorageDownloadError
