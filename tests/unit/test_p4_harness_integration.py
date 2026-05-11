"""
Packet P4: Harness Integration — Unit Tests

Verifies:
- Harness validation (availability, structure)
- Strict mode enforcement
- Bench_data structure validation
"""

from unittest.mock import MagicMock, patch

import pytest

from scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness import (
    HarnessNotFoundError,
    HarnessValidationError,
    validate_bench_data_structure,
    validate_harness_installation,
)


class TestP4HarnessValidation:
    """Test harness installation validation."""

    @patch("subprocess.run")
    def test_harness_validation_success(self, mock_run):
        """Verify successful harness detection."""
        mock_run.return_value = MagicMock(returncode=0)
        assert validate_harness_installation() is True
        mock_run.assert_called_once()

    @patch("subprocess.run")
    def test_harness_validation_missing(self, mock_run):
        """Verify error when harness not installed."""
        mock_run.side_effect = FileNotFoundError()
        with pytest.raises(HarnessNotFoundError):
            validate_harness_installation()

    @patch("subprocess.run")
    def test_harness_validation_timeout(self, mock_run):
        """Verify error on timeout."""
        import subprocess
        mock_run.side_effect = subprocess.TimeoutExpired("cmd", 10)
        with pytest.raises(HarnessNotFoundError):
            validate_harness_installation()

    @patch("subprocess.run")
    def test_harness_validation_command_failure(self, mock_run):
        """Verify error on command failure."""
        mock_run.return_value = MagicMock(
            returncode=1,
            stderr="Command failed"
        )
        with pytest.raises(HarnessNotFoundError):
            validate_harness_installation()


class TestP4BenchDataValidation:
    """Test bench_data structure validation."""

    def test_validation_missing_directory(self, tmp_path):
        """Verify error when bench_data missing."""
        result = validate_bench_data_structure(tmp_path / "nonexistent")
        assert not result.is_valid
        assert any("does not exist" in err for err in result.errors)

    def test_validation_missing_pdfs_directory(self, tmp_path):
        """Verify error when pdfs/ missing."""
        bench_dir = tmp_path / "bench_data"
        bench_dir.mkdir()
        
        result = validate_bench_data_structure(bench_dir)
        assert not result.is_valid
        assert any("pdfs" in err for err in result.errors)

    def test_validation_missing_jsonl_files(self, tmp_path):
        """Verify error when no JSONL files."""
        bench_dir = tmp_path / "bench_data"
        bench_dir.mkdir()
        (bench_dir / "pdfs").mkdir()
        (bench_dir / "pdfs" / "test.pdf").write_bytes(b"test")
        
        result = validate_bench_data_structure(bench_dir)
        assert not result.is_valid
        assert any("JSONL" in err for err in result.errors)

    def test_validation_missing_markdown_output(self, tmp_path):
        """Verify error when no markdown outputs."""
        bench_dir = tmp_path / "bench_data"
        bench_dir.mkdir()
        (bench_dir / "pdfs").mkdir()
        (bench_dir / "pdfs" / "test.pdf").write_bytes(b"test")
        (bench_dir / "test.jsonl").write_text('{"pdf": "test.pdf"}\n')
        
        result = validate_bench_data_structure(bench_dir)
        assert not result.is_valid
        assert any("markdown" in err.lower() for err in result.errors)

    def test_validation_complete_structure(self, tmp_path):
        """Verify pass with complete structure."""
        bench_dir = tmp_path / "bench_data"
        bench_dir.mkdir()
        
        # Create pdfs
        pdfs_dir = bench_dir / "pdfs" / "test_split"
        pdfs_dir.mkdir(parents=True)
        (pdfs_dir / "test.pdf").write_bytes(b"test")
        
        # Create JSONL
        (bench_dir / "test_split.jsonl").write_text('{"pdf": "test.pdf"}\n')
        
        # Create candidate output
        (bench_dir / "candidate").mkdir()
        (bench_dir / "candidate" / "test_pg1_repeat1.md").write_text("output")
        
        result = validate_bench_data_structure(bench_dir)
        assert result.is_valid
        assert len(result.errors) == 0


class TestP4StrictMode:
    """Test strict mode behavior."""

    def test_strict_mode_raises_on_missing_harness(self, tmp_path):
        """Verify strict mode fails on missing harness."""
        with patch(
            "scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness.validate_harness_installation",
            side_effect=HarnessNotFoundError("Not found")
        ):
            from scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness import (
                run_olmocr_evaluation,
            )
            
            with pytest.raises(HarnessNotFoundError):
                run_olmocr_evaluation(
                    tmp_path / "bench_data",
                    run_id="test",
                    harness_mode="strict"
                )

    def test_strict_mode_raises_on_invalid_structure(self, tmp_path):
        """Verify strict mode fails on invalid bench_data."""
        from scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness import (
            run_olmocr_evaluation,
        )
        
        bench_dir = tmp_path / "bench_data"
        bench_dir.mkdir()
        
        # Incomplete structure
        with patch(
            "scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness.validate_harness_installation"
        ):
            with pytest.raises(HarnessValidationError):
                run_olmocr_evaluation(
                    bench_dir,
                    run_id="test",
                    harness_mode="strict"
                )

    def test_lenient_mode_returns_error_result(self, tmp_path):
        """Verify lenient mode returns error result instead of raising."""
        from scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness import (
            run_olmocr_evaluation,
        )
        
        bench_dir = tmp_path / "bench_data"
        bench_dir.mkdir()
        # Incomplete structure
        
        with patch(
            "scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness.validate_harness_installation"
        ):
            result = run_olmocr_evaluation(
                bench_dir,
                run_id="test",
                harness_mode="lenient"
            )
            
            assert not result.success
            assert result.errors is not None
            assert len(result.errors) > 0


class TestP4OutputParsing:
    """Test harness output parsing."""

    def test_parse_json_from_stdout(self):
        """Verify JSON parsing from harness output."""
        from scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness import (
            _parse_harness_output,
        )
        
        output = '{"candidates": {"marker": {"score": 0.75}}}'
        result = _parse_harness_output(output)
        
        assert isinstance(result, dict)
        assert "candidates" in result

    def test_parse_json_with_progress_output(self):
        """Verify parsing JSON from mixed output."""
        from scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness import (
            _parse_harness_output,
        )
        
        output = (
            "Progress: 1/100\n"
            "Progress: 2/100\n"
            '{"candidates": {"marker": {"score": 0.75}}}'
        )
        result = _parse_harness_output(output)
        
        assert "candidates" in result

    def test_parse_fails_on_invalid_json(self):
        """Verify error on invalid JSON."""
        from scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness import (
            _parse_harness_output,
        )
        
        output = "Invalid JSON output\nMore text"
        with pytest.raises(ValueError):
            _parse_harness_output(output)
