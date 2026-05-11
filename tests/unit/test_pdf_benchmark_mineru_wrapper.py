"""Unit and integration tests for MinerU wrapper adapter.

Part of Phase 5: MinerU Wrapper Tests & Validation
Coverage: Option parsing (40+ tests), process_pdf() success/error paths (10+ tests),
memory tracking, and temp directory cleanup.

Lifecycle: PERMANENT (test file for Phase 5 validation)
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from scripts.quality.experiments.pdf_benchmark.memory_tracker import MemoryTracker
from scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper import (
    MinerUConfigurationError,
    MinerUImageExtractionError,
    MinerUMarkdownExtractionError,
    MinerUParseError,
    MinerUWrapper,
)

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def temp_output_dir():
    """Create temporary output directory for tests."""
    with tempfile.TemporaryDirectory(prefix="mineru_test_") as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_memory_tracker():
    """Mock MemoryTracker for peak memory simulation."""
    mock_tracker = MagicMock(spec=MemoryTracker)
    mock_tracker.peak_ram_mb = 1024.5  # Simulated 1GB RAM
    mock_tracker.peak_vram_mb = 2048.0  # Simulated 2GB VRAM
    mock_tracker.__enter__ = Mock(return_value=mock_tracker)
    mock_tracker.__exit__ = Mock(return_value=None)
    return mock_tracker


@pytest.fixture
def sample_pdf_path(tmp_path):
    """Create a dummy PDF file for testing."""
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n")  # Minimal PDF header
    return Path(pdf_file)


@pytest.fixture
def mineru_wrapper(temp_output_dir):
    """Create MinerUWrapper instance with mocked client."""
    with patch(
        "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MinerUWrapper._initialize_engine"
    ):
        wrapper = MinerUWrapper(
            markdown_dir=temp_output_dir,
            device="cpu",
            wrapper_options={
                "backend": "pipeline",
                "parse_method": "auto",
                "language": "auto",
                "timeout_seconds": 30,
            },
        )
        wrapper.client = MagicMock()  # Mock the client
        return wrapper


# ============================================================================
# Unit Tests: Backend Option Parser (8 tests)
# ============================================================================


class TestBackendOption:
    """Test _parse_backend_option() method."""

    def test_valid_pipeline(self, mineru_wrapper):
        """Test pipeline backend is recognized."""
        assert mineru_wrapper._parse_backend_option("pipeline") == "pipeline"

    def test_valid_vlm_transformers(self, mineru_wrapper):
        """Test vlm-transformers backend is recognized."""
        assert (
            mineru_wrapper._parse_backend_option("vlm-transformers")
            == "vlm-transformers"
        )

    def test_valid_vlm_sglang_engine(self, mineru_wrapper):
        """Test vlm-sglang-engine backend is recognized."""
        assert (
            mineru_wrapper._parse_backend_option("vlm-sglang-engine")
            == "vlm-sglang-engine"
        )

    def test_valid_vlm_sglang_client(self, mineru_wrapper):
        """Test vlm-sglang-client backend is recognized."""
        assert (
            mineru_wrapper._parse_backend_option("vlm-sglang-client")
            == "vlm-sglang-client"
        )

    def test_none_uses_default(self, mineru_wrapper):
        """Test None backend uses default (pipeline)."""
        assert mineru_wrapper._parse_backend_option(None) == "pipeline"

    def test_invalid_backend_raises(self, mineru_wrapper):
        """Test invalid backend raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError) as exc_info:
            mineru_wrapper._parse_backend_option("invalid-backend")
        assert "Unknown backend" in str(exc_info.value)

    def test_non_string_raises(self, mineru_wrapper):
        """Test non-string backend raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_backend_option(123)

    def test_empty_string_raises(self, mineru_wrapper):
        """Test empty string backend raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_backend_option("")


# ============================================================================
# Unit Tests: Parse Method Option Parser (8 tests)
# ============================================================================


class TestParseMethodOption:
    """Test _parse_parse_method_option() method."""

    def test_valid_auto(self, mineru_wrapper):
        """Test auto parse method is recognized."""
        assert mineru_wrapper._parse_parse_method_option("auto") == "auto"

    def test_valid_ocr(self, mineru_wrapper):
        """Test ocr parse method is recognized."""
        assert mineru_wrapper._parse_parse_method_option("ocr") == "ocr"

    def test_valid_txt(self, mineru_wrapper):
        """Test txt parse method is recognized."""
        assert mineru_wrapper._parse_parse_method_option("txt") == "txt"

    def test_none_uses_default(self, mineru_wrapper):
        """Test None parse method uses default (auto)."""
        assert mineru_wrapper._parse_parse_method_option(None) == "auto"

    def test_invalid_raises(self, mineru_wrapper):
        """Test invalid parse method raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_parse_method_option("invalid")

    def test_case_sensitive(self, mineru_wrapper):
        """Test parse method is case-sensitive."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_parse_method_option("Auto")

    def test_non_string_raises(self, mineru_wrapper):
        """Test non-string parse method raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_parse_method_option(456)

    def test_empty_string_raises(self, mineru_wrapper):
        """Test empty string parse method raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_parse_method_option("")


# ============================================================================
# Unit Tests: Language Option Parser (6 tests)
# ============================================================================


class TestLanguageOption:
    """Test _parse_language_option() method."""

    def test_none_uses_default(self, mineru_wrapper):
        """Test None language uses default (auto)."""
        assert mineru_wrapper._parse_language_option(None) == "auto"

    def test_auto_accepted(self, mineru_wrapper):
        """Test auto language is accepted."""
        assert mineru_wrapper._parse_language_option("auto") == "auto"

    def test_english_code(self, mineru_wrapper):
        """Test English language code is accepted."""
        assert mineru_wrapper._parse_language_option("en") == "en"

    def test_chinese_code(self, mineru_wrapper):
        """Test Chinese language code is accepted."""
        assert mineru_wrapper._parse_language_option("ch") == "ch"

    def test_multi_char_code(self, mineru_wrapper):
        """Test multi-character language code is accepted."""
        assert mineru_wrapper._parse_language_option("ja") == "ja"

    def test_non_string_raises(self, mineru_wrapper):
        """Test non-string language raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_language_option(123)


# ============================================================================
# Unit Tests: Timeout Option Parser (8 tests)
# ============================================================================


class TestTimeoutOption:
    """Test _parse_timeout_option() method."""

    def test_none_uses_default(self, mineru_wrapper):
        """Test None timeout uses default (600s)."""
        assert mineru_wrapper._parse_timeout_option(None) == 600

    def test_positive_int(self, mineru_wrapper):
        """Test positive integer timeout is accepted."""
        assert mineru_wrapper._parse_timeout_option(300) == 300

    def test_string_to_int_conversion(self, mineru_wrapper):
        """Test string timeout is converted to int."""
        assert mineru_wrapper._parse_timeout_option("300") == 300

    def test_zero_raises(self, mineru_wrapper):
        """Test zero timeout raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_timeout_option(0)

    def test_negative_raises(self, mineru_wrapper):
        """Test negative timeout raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_timeout_option(-10)

    def test_non_numeric_string_raises(self, mineru_wrapper):
        """Test non-numeric string timeout raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_timeout_option("not_a_number")

    def test_float_rejected(self, mineru_wrapper):
        """Test float timeout is rejected (int only)."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_timeout_option(300.5)

    def test_large_timeout_accepted(self, mineru_wrapper):
        """Test large timeout is accepted."""
        assert mineru_wrapper._parse_timeout_option(3600) == 3600


# ============================================================================
# Unit Tests: Formula Option Parser (6 tests)
# ============================================================================


class TestFormulaOption:
    """Test _parse_formula_option() method."""

    def test_true(self, mineru_wrapper):
        """Test True formula option."""
        assert mineru_wrapper._parse_formula_option(True) is True

    def test_false(self, mineru_wrapper):
        """Test False formula option."""
        assert mineru_wrapper._parse_formula_option(False) is False

    def test_none_uses_default(self, mineru_wrapper):
        """Test None formula option uses default (True)."""
        assert mineru_wrapper._parse_formula_option(None) is True

    def test_string_true_rejected(self, mineru_wrapper):
        """Test strict type checking: 'true' string rejected."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_formula_option("true")

    def test_int_one_rejected(self, mineru_wrapper):
        """Test strict type checking: 1 is not converted to True."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_formula_option(1)

    def test_empty_list_rejected(self, mineru_wrapper):
        """Test strict type checking: falsy values rejected."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_formula_option([])


# ============================================================================
# Unit Tests: Table Option Parser (6 tests)
# ============================================================================


class TestTableOption:
    """Test _parse_table_option() method."""

    def test_true(self, mineru_wrapper):
        """Test True table option."""
        assert mineru_wrapper._parse_table_option(True) is True

    def test_false(self, mineru_wrapper):
        """Test False table option."""
        assert mineru_wrapper._parse_table_option(False) is False

    def test_none_uses_default(self, mineru_wrapper):
        """Test None table option uses default (True)."""
        assert mineru_wrapper._parse_table_option(None) is True

    def test_string_false_rejected(self, mineru_wrapper):
        """Test strict type checking: 'false' string rejected."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_table_option("false")

    def test_int_zero_rejected(self, mineru_wrapper):
        """Test strict type checking: 0 is not converted to False."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_table_option(0)

    def test_none_value_not_none(self, mineru_wrapper):
        """Test None uses default, not returned as None."""
        result = mineru_wrapper._parse_table_option(None)
        assert result is not None


# ============================================================================
# Unit Tests: Model Source Option Parser (6 tests)
# ============================================================================


class TestModelSourceOption:
    """Test _parse_model_source_option() method."""

    def test_valid_huggingface(self, mineru_wrapper):
        """Test huggingface model source is recognized."""
        assert mineru_wrapper._parse_model_source_option("huggingface") == "huggingface"

    def test_valid_modelscope(self, mineru_wrapper):
        """Test modelscope model source is recognized."""
        assert mineru_wrapper._parse_model_source_option("modelscope") == "modelscope"

    def test_valid_local(self, mineru_wrapper):
        """Test local model source is recognized."""
        assert mineru_wrapper._parse_model_source_option("local") == "local"

    def test_none_uses_default(self, mineru_wrapper):
        """Test None model source uses default (huggingface)."""
        assert mineru_wrapper._parse_model_source_option(None) == "huggingface"

    def test_invalid_raises(self, mineru_wrapper):
        """Test invalid model source raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_model_source_option("s3")

    def test_non_string_raises(self, mineru_wrapper):
        """Test non-string model source raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_model_source_option(789)


# ============================================================================
# Unit Tests: Device Option Parser (12 tests)
# ============================================================================


class TestDeviceOption:
    """Test _parse_device_option() method."""

    def test_valid_cpu(self, mineru_wrapper):
        """Test cpu device is recognized."""
        assert mineru_wrapper._parse_device_option("cpu") == "cpu"

    def test_valid_cuda(self, mineru_wrapper):
        """Test cuda device is recognized."""
        assert mineru_wrapper._parse_device_option("cuda") == "cuda"

    def test_valid_cuda_indexed_zero(self, mineru_wrapper):
        """Test cuda:0 device is recognized."""
        assert mineru_wrapper._parse_device_option("cuda:0") == "cuda:0"

    def test_valid_cuda_indexed_multi(self, mineru_wrapper):
        """Test cuda:1 device is recognized."""
        assert mineru_wrapper._parse_device_option("cuda:1") == "cuda:1"

    def test_valid_cuda_high_index(self, mineru_wrapper):
        """Test cuda:7 device is recognized."""
        assert mineru_wrapper._parse_device_option("cuda:7") == "cuda:7"

    def test_valid_mps(self, mineru_wrapper):
        """Test mps device is recognized."""
        assert mineru_wrapper._parse_device_option("mps") == "mps"

    def test_valid_npu(self, mineru_wrapper):
        """Test npu device is recognized."""
        assert mineru_wrapper._parse_device_option("npu") == "npu"

    def test_valid_auto(self, mineru_wrapper):
        """Test auto device is recognized."""
        assert mineru_wrapper._parse_device_option("auto") == "auto"

    def test_none_uses_default(self, mineru_wrapper):
        """Test None device uses default (auto)."""
        assert mineru_wrapper._parse_device_option(None) == "auto"

    def test_invalid_gpu_format_raises(self, mineru_wrapper):
        """Test invalid gpu:0 format raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_device_option("gpu:0")

    def test_invalid_cuda_missing_index_raises(self, mineru_wrapper):
        """Test invalid cuda: format raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_device_option("cuda:")

    def test_non_string_raises(self, mineru_wrapper):
        """Test non-string device raises MinerUConfigurationError."""
        with pytest.raises(MinerUConfigurationError):
            mineru_wrapper._parse_device_option(999)


# ============================================================================
# Integration Tests: Successful PDF Processing
# ============================================================================


class TestProcessPdfSuccess:
    """Integration tests for successful PDF processing."""

    @patch(
        "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MemoryTracker"
    )
    def test_process_pdf_success_with_markdown(
        self, mock_memory_class, mineru_wrapper, sample_pdf_path, temp_output_dir
    ):
        """Test successful PDF processing with markdown created."""
        mock_tracker = MagicMock()
        mock_tracker.peak_ram_mb = 1024.5
        mock_tracker.peak_vram_mb = 2048.0
        mock_memory_class.return_value.__enter__.return_value = mock_tracker

        def mock_parse_success(client, pdf_path, output_dir, timeout_seconds):
            # Simulate MinerU client creating markdown
            md_file = output_dir / f"{pdf_path.stem}.md"
            md_file.write_text("# Sample\n\nMarkdown content", encoding="utf-8")

        with patch.object(mineru_wrapper, "_parse_pdf", side_effect=mock_parse_success):
            result = mineru_wrapper.process_pdf(sample_pdf_path)

        assert result.status == "ok"
        assert result.path == sample_pdf_path
        assert result.markdown_path is not None
        assert result.markdown_path.exists()
        assert result.elapsed_seconds > 0
        assert result.peak_ram_mb == 1024.5
        assert result.peak_vram_mb == 2048.0
        assert result.error_message is None

    @patch(
        "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MemoryTracker"
    )
    def test_process_pdf_success_with_images(
        self, mock_memory_class, mineru_wrapper, sample_pdf_path, temp_output_dir
    ):
        """Test successful PDF processing with images extracted."""
        mock_tracker = MagicMock()
        mock_tracker.peak_ram_mb = 512.25
        mock_tracker.peak_vram_mb = 1024.75
        mock_memory_class.return_value.__enter__.return_value = mock_tracker

        def mock_parse_with_images(client, pdf_path, output_dir, timeout_seconds):
            md_file = output_dir / f"{pdf_path.stem}.md"
            md_file.write_text("# Content\n![](images/img1.png)", encoding="utf-8")
            images_dir = output_dir / "images"
            images_dir.mkdir()
            (images_dir / "img1.png").write_bytes(b"fake_png_data")

        with patch.object(
            mineru_wrapper, "_parse_pdf", side_effect=mock_parse_with_images
        ):
            result = mineru_wrapper.process_pdf(sample_pdf_path)

        assert result.status == "ok"
        assert result.markdown_path.exists()
        assert (temp_output_dir / "images" / "img1.png").exists()
        assert result.peak_ram_mb == 512.25
        assert result.peak_vram_mb == 1024.75

    @patch(
        "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MemoryTracker"
    )
    def test_process_pdf_success_without_images(
        self, mock_memory_class, mineru_wrapper, sample_pdf_path, temp_output_dir
    ):
        """Test successful PDF processing without images."""
        mock_tracker = MagicMock()
        mock_tracker.peak_ram_mb = 768.0
        mock_tracker.peak_vram_mb = None
        mock_memory_class.return_value.__enter__.return_value = mock_tracker

        def mock_parse_markdown_only(client, pdf_path, output_dir, timeout_seconds):
            md_file = output_dir / f"{pdf_path.stem}.md"
            md_file.write_text("# Markdown only", encoding="utf-8")

        with patch.object(
            mineru_wrapper, "_parse_pdf", side_effect=mock_parse_markdown_only
        ):
            result = mineru_wrapper.process_pdf(sample_pdf_path)

        assert result.status == "ok"
        assert result.markdown_path.exists()
        assert not (temp_output_dir / "images").exists()
        assert result.peak_vram_mb is None


# ============================================================================
# Integration Tests: Error Paths
# ============================================================================


class TestProcessPdfErrors:
    """Integration tests for PDF processing error paths."""

    def test_process_pdf_file_not_found(self, mineru_wrapper):
        """Test handling of missing PDF file."""
        result = mineru_wrapper.process_pdf(Path("/nonexistent/file.pdf"))

        assert result.status == "error"
        assert result.markdown_path is None
        assert "does not exist" in result.error_message

    @patch(
        "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MemoryTracker"
    )
    def test_process_pdf_parse_timeout(
        self, mock_memory_class, mineru_wrapper, sample_pdf_path
    ):
        """Test handling of parse timeout."""
        mock_tracker = MagicMock()
        mock_tracker.peak_ram_mb = 256.0
        mock_tracker.peak_vram_mb = 512.0
        mock_memory_class.return_value.__enter__.return_value = mock_tracker

        def mock_parse_timeout(client, pdf_path, output_dir, timeout_seconds):
            raise MinerUParseError("PDF parsing timeout (30s exceeded)")

        with patch.object(mineru_wrapper, "_parse_pdf", side_effect=mock_parse_timeout):
            result = mineru_wrapper.process_pdf(sample_pdf_path)

        assert result.status == "error"
        assert "timeout" in result.error_message.lower()
        assert result.markdown_path is None

    @patch(
        "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MemoryTracker"
    )
    def test_process_pdf_markdown_not_found(
        self, mock_memory_class, mineru_wrapper, sample_pdf_path
    ):
        """Test handling of missing markdown output."""
        mock_tracker = MagicMock()
        mock_tracker.peak_ram_mb = 384.0
        mock_tracker.peak_vram_mb = None
        mock_memory_class.return_value.__enter__.return_value = mock_tracker

        def mock_parse_no_output(client, pdf_path, output_dir, timeout_seconds):
            # Parse completes but doesn't create markdown
            pass

        def mock_extract_fail(temp_dir, pdf_stem, output_dir):
            raise MinerUMarkdownExtractionError("No markdown files found")

        with patch.object(
            mineru_wrapper, "_parse_pdf", side_effect=mock_parse_no_output
        ):
            with patch.object(
                mineru_wrapper,
                "_extract_markdown_output",
                side_effect=mock_extract_fail,
            ):
                result = mineru_wrapper.process_pdf(sample_pdf_path)

        assert result.status == "error"
        assert result.markdown_path is None

    @patch(
        "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MemoryTracker"
    )
    def test_process_pdf_image_extraction_nonfatal(
        self, mock_memory_class, mineru_wrapper, sample_pdf_path, temp_output_dir
    ):
        """Test that image extraction failure is non-fatal."""
        mock_tracker = MagicMock()
        mock_tracker.peak_ram_mb = 640.0
        mock_tracker.peak_vram_mb = 1280.0
        mock_memory_class.return_value.__enter__.return_value = mock_tracker

        def mock_parse_success(client, pdf_path, output_dir, timeout_seconds):
            md_file = output_dir / f"{pdf_path.stem}.md"
            md_file.write_text("# Content", encoding="utf-8")

        def mock_image_extraction_fail(temp_dir, output_dir):
            raise MinerUImageExtractionError("Image extraction failed")

        with patch.object(mineru_wrapper, "_parse_pdf", side_effect=mock_parse_success):
            with patch.object(
                mineru_wrapper,
                "_extract_images_output",
                side_effect=mock_image_extraction_fail,
            ):
                result = mineru_wrapper.process_pdf(sample_pdf_path)

        # Should succeed despite image extraction failure (non-fatal)
        assert result.status == "ok"
        assert result.markdown_path is not None
        assert result.markdown_path.exists()


# ============================================================================
# Integration Tests: Memory Tracking
# ============================================================================


class TestMemoryTrackingAndCleanup:
    """Tests for memory tracking and cleanup operations."""

    @patch(
        "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MemoryTracker"
    )
    def test_memory_tracking_populated(
        self, mock_memory_class, mineru_wrapper, sample_pdf_path
    ):
        """Verify peak memory values in TaskResult."""
        mock_tracker = MagicMock()
        mock_tracker.peak_ram_mb = 2048.5
        mock_tracker.peak_vram_mb = 4096.75
        mock_memory_class.return_value.__enter__.return_value = mock_tracker

        def mock_parse(client, pdf_path, output_dir, timeout_seconds):
            md_file = output_dir / f"{pdf_path.stem}.md"
            md_file.write_text("# Test", encoding="utf-8")

        with patch.object(mineru_wrapper, "_parse_pdf", side_effect=mock_parse):
            result = mineru_wrapper.process_pdf(sample_pdf_path)

        assert result.peak_ram_mb == 2048.5
        assert result.peak_vram_mb == 4096.75

    @patch(
        "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MemoryTracker"
    )
    def test_memory_tracking_with_none_vram(
        self, mock_memory_class, mineru_wrapper, sample_pdf_path
    ):
        """Test memory tracking with None VRAM (CPU-only)."""
        mock_tracker = MagicMock()
        mock_tracker.peak_ram_mb = 1536.0
        mock_tracker.peak_vram_mb = None
        mock_memory_class.return_value.__enter__.return_value = mock_tracker

        def mock_parse(client, pdf_path, output_dir, timeout_seconds):
            md_file = output_dir / f"{pdf_path.stem}.md"
            md_file.write_text("# Test", encoding="utf-8")

        with patch.object(mineru_wrapper, "_parse_pdf", side_effect=mock_parse):
            result = mineru_wrapper.process_pdf(sample_pdf_path)

        assert result.peak_ram_mb == 1536.0
        assert result.peak_vram_mb is None

    @patch(
        "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MemoryTracker"
    )
    def test_temp_directory_cleanup_called(
        self, mock_memory_class, mineru_wrapper, sample_pdf_path
    ):
        """Verify cleanup is called after processing."""
        mock_tracker = MagicMock()
        mock_tracker.peak_ram_mb = 100.0
        mock_tracker.peak_vram_mb = 200.0
        mock_memory_class.return_value.__enter__.return_value = mock_tracker

        def mock_parse(client, pdf_path, output_dir, timeout_seconds):
            md_file = output_dir / f"{pdf_path.stem}.md"
            md_file.write_text("# Test", encoding="utf-8")

        with patch.object(mineru_wrapper, "_parse_pdf", side_effect=mock_parse):
            with patch.object(mineru_wrapper, "_cleanup_temp_output") as mock_cleanup:
                mineru_wrapper.process_pdf(sample_pdf_path)
                # Verify cleanup was called with a Path argument
                assert mock_cleanup.called
                call_args = mock_cleanup.call_args
                assert isinstance(call_args[0][0], Path)


# ============================================================================
# Unit Tests: TaskResult Contract Validation
# ============================================================================


class TestTaskResultContract:
    """Tests for TaskResult data structure contract compliance."""

    @patch(
        "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MemoryTracker"
    )
    def test_result_all_fields_on_success(
        self, mock_memory_class, mineru_wrapper, sample_pdf_path
    ):
        """Verify all TaskResult fields are populated on success."""
        mock_tracker = MagicMock()
        mock_tracker.peak_ram_mb = 1000.0
        mock_tracker.peak_vram_mb = 2000.0
        mock_memory_class.return_value.__enter__.return_value = mock_tracker

        def mock_parse(client, pdf_path, output_dir, timeout_seconds):
            md_file = output_dir / f"{pdf_path.stem}.md"
            md_file.write_text("# Test", encoding="utf-8")

        with patch.object(mineru_wrapper, "_parse_pdf", side_effect=mock_parse):
            result = mineru_wrapper.process_pdf(sample_pdf_path)

        assert hasattr(result, "path")
        assert hasattr(result, "markdown_path")
        assert hasattr(result, "elapsed_seconds")
        assert hasattr(result, "peak_ram_mb")
        assert hasattr(result, "peak_vram_mb")
        assert hasattr(result, "status")
        assert hasattr(result, "error_message")

        assert result.path is not None
        assert result.status == "ok"
        assert result.error_message is None

    def test_result_all_fields_on_error(self, mineru_wrapper):
        """Verify TaskResult structure on error path."""
        result = mineru_wrapper.process_pdf(Path("/nonexistent/file.pdf"))

        assert result.path is not None
        assert result.markdown_path is None
        assert result.elapsed_seconds >= 0
        assert result.peak_ram_mb is None
        assert result.peak_vram_mb is None
        assert result.status == "error"
        assert result.error_message is not None

    @patch(
        "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MemoryTracker"
    )
    def test_result_is_frozen(self, mock_memory_class, mineru_wrapper, sample_pdf_path):
        """Verify TaskResult is immutable (frozen dataclass)."""
        mock_tracker = MagicMock()
        mock_tracker.peak_ram_mb = 1000.0
        mock_tracker.peak_vram_mb = None
        mock_memory_class.return_value.__enter__.return_value = mock_tracker

        def mock_parse(client, pdf_path, output_dir, timeout_seconds):
            md_file = output_dir / f"{pdf_path.stem}.md"
            md_file.write_text("# Test", encoding="utf-8")

        with patch.object(mineru_wrapper, "_parse_pdf", side_effect=mock_parse):
            result = mineru_wrapper.process_pdf(sample_pdf_path)

        # Try to modify frozen dataclass (should raise)
        with pytest.raises(AttributeError):
            result.status = "modified"


# ============================================================================
# Unit Tests: Model Name Property
# ============================================================================


class TestModelName:
    """Tests for model_name property."""

    def test_model_name_returns_mineru(self, mineru_wrapper):
        """Verify model_name always returns 'mineru'."""
        assert mineru_wrapper.model_name == "mineru"


# ============================================================================
# Unit Tests: Option Parser Integration
# ============================================================================


class TestOptionParserIntegration:
    """Tests for option parsing during wrapper initialization."""

    def test_initialization_with_all_valid_options(self, temp_output_dir):
        """Test wrapper initialization with all valid options."""
        with patch(
            "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MinerUWrapper._initialize_engine"
        ):
            wrapper = MinerUWrapper(
                markdown_dir=temp_output_dir,
                device="cuda:0",
                wrapper_options={
                    "backend": "vlm-transformers",
                    "parse_method": "ocr",
                    "language": "en",
                    "model_source": "modelscope",
                    "enable_formula": False,
                    "enable_table": False,
                    "timeout_seconds": 1200,
                },
            )

        assert wrapper.backend == "vlm-transformers"
        assert wrapper.parse_method == "ocr"
        assert wrapper.language == "en"
        assert wrapper.model_source == "modelscope"
        assert wrapper.enable_formula is False
        assert wrapper.enable_table is False
        assert wrapper.timeout_seconds == 1200

    def test_initialization_with_empty_options_uses_defaults(self, temp_output_dir):
        """Test wrapper initialization with empty options dict."""
        with patch(
            "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MinerUWrapper._initialize_engine"
        ):
            wrapper = MinerUWrapper(
                markdown_dir=temp_output_dir,
                device="cpu",
                wrapper_options={},
            )

        assert wrapper.backend == "pipeline"
        assert wrapper.parse_method == "auto"
        assert wrapper.language == "auto"
        assert wrapper.model_source == "huggingface"
        assert wrapper.enable_formula is True
        assert wrapper.enable_table is True
        assert wrapper.timeout_seconds == 600

    def test_initialization_with_none_options_uses_defaults(self, temp_output_dir):
        """Test wrapper initialization with None options."""
        with patch(
            "scripts.quality.experiments.pdf_benchmark.wrappers.mineru_wrapper.MinerUWrapper._initialize_engine"
        ):
            wrapper = MinerUWrapper(
                markdown_dir=temp_output_dir,
                device="cpu",
                wrapper_options=None,
            )

        assert wrapper.backend == "pipeline"
        assert wrapper.parse_method == "auto"
        assert wrapper.enable_formula is True
        assert wrapper.enable_table is True

    def test_initialization_with_invalid_backend_raises(self, temp_output_dir):
        """Test wrapper initialization fails with invalid backend."""
        with pytest.raises(MinerUConfigurationError):
            MinerUWrapper(
                markdown_dir=temp_output_dir,
                device="cpu",
                wrapper_options={"backend": "unknown"},
            )

    def test_initialization_with_invalid_parse_method_raises(self, temp_output_dir):
        """Test wrapper initialization fails with invalid parse method."""
        with pytest.raises(MinerUConfigurationError):
            MinerUWrapper(
                markdown_dir=temp_output_dir,
                device="cpu",
                wrapper_options={"parse_method": "unknown"},
            )
