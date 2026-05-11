"""
Packet P3: Output Layout Normalization — Unit Tests

Verifies:
- MarkdownOutputContract naming convention validation
- Contract naming matches exact regex
- Wrapper output validation
"""

from pathlib import Path

import pytest

from scripts.quality.experiments.pdf_benchmark.types import MarkdownOutputContract
from scripts.quality.experiments.pdf_benchmark.wrappers.marker_stub_wrapper import (
    MarkerStubWrapper,
)


class TestP3MarkdownContract:
    """Test MarkdownOutputContract naming validation."""

    def test_contract_expected_filename(self):
        """Verify expected_filename() matches convention."""
        contract = MarkdownOutputContract(
            pdf_path="arxiv_2401_001.pdf",
            page_number=1,
            repeat_number=1,
        )
        assert contract.expected_filename() == "arxiv_2401_001_pg1_repeat1.md"

    def test_contract_expected_filename_multipage(self):
        """Verify correct naming for multiple pages."""
        contract = MarkdownOutputContract(
            pdf_path="table_test_005.pdf",
            page_number=3,
            repeat_number=2,
        )
        assert contract.expected_filename() == "table_test_005_pg3_repeat2.md"

    def test_contract_validate_file_correct_name(self):
        """Verify validate_file() accepts correct names."""
        contract = MarkdownOutputContract(
            pdf_path="arxiv_2401_001.pdf",
            page_number=1,
            repeat_number=1,
        )

        # Should accept correct names
        assert contract.validate_file(Path("arxiv_2401_001_pg1_repeat1.md"))
        assert contract.validate_file(Path("arxiv_2401_001_pg2_repeat1.md"))
        assert contract.validate_file(Path("arxiv_2401_001_pg1_repeat2.md"))

    def test_contract_validate_file_incorrect_names(self):
        """Verify validate_file() rejects incorrect names."""
        contract = MarkdownOutputContract(
            pdf_path="arxiv_2401_001.pdf",
            page_number=1,
            repeat_number=1,
        )

        # Should reject incorrect names
        assert not contract.validate_file(Path("arxiv_2401_001.md"))
        assert not contract.validate_file(Path("arxiv_2401_001_pg1.md"))
        assert not contract.validate_file(Path("arxiv_2401_001_1_1.md"))
        assert not contract.validate_file(Path("arxiv_2401_001_page1_repeat1.md"))

    def test_contract_expected_path(self, tmp_path):
        """Verify expected_path() returns correct full path."""
        contract = MarkdownOutputContract(
            pdf_path="arxiv_2401_001.pdf",
            page_number=1,
            repeat_number=1,
            parent_output_dir=tmp_path,
        )

        expected = contract.expected_path()
        assert expected.parent == tmp_path
        assert expected.name == "arxiv_2401_001_pg1_repeat1.md"

    def test_contract_raises_without_parent(self):
        """Verify expected_path() raises if parent_output_dir not set."""
        contract = MarkdownOutputContract(
            pdf_path="arxiv_2401_001.pdf",
            page_number=1,
            repeat_number=1,
            parent_output_dir=None,
        )

        with pytest.raises(ValueError, match="parent_output_dir must be set"):
            contract.expected_path()

    def test_contract_with_nested_pdf_path(self):
        """Verify contract handles split-nested PDF paths."""
        contract = MarkdownOutputContract(
            pdf_path="arxiv_math/arxiv_2401_001.pdf",
            page_number=1,
            repeat_number=1,
        )

        # Should extract basename (arxiv_2401_001)
        assert contract.expected_filename() == "arxiv_2401_001_pg1_repeat1.md"

    def test_contract_regex_matches_spec(self):
        """Verify contract naming matches official regex: {pdf_basename}_pg{page}_repeat{repeat}.md"""
        contract = MarkdownOutputContract(
            pdf_path="test_document.pdf",
            page_number=5,
            repeat_number=3,
        )

        filename = contract.expected_filename()
        # Regex: ^{pdf_basename}_pg\d+_repeat\d+\.md$
        import re

        pattern = r"^test_document_pg\d+_repeat\d+\.md$"
        assert re.match(pattern, filename)


class TestP3WrapperCompliance:
    """Test that model wrappers enforce naming contract."""

    def test_marker_stub_creates_contract_compliant_output(self, tmp_path):
        """Verify marker_stub creates files matching contract."""
        # Create a dummy PDF
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4\n")  # Minimal valid PDF magic

        output_dir = tmp_path / "output"
        wrapper = MarkerStubWrapper(output_dir)

        result = wrapper.process_pdf(pdf_path)

        # Verify output path matches contract naming
        assert result.markdown_path is not None
        assert result.markdown_path.exists()

        # Verify naming is correct
        contract = MarkdownOutputContract(
            pdf_path=str(pdf_path),
            page_number=1,
            repeat_number=1,
        )
        assert contract.validate_file(result.markdown_path)

    def test_marker_stub_output_content(self, tmp_path):
        """Verify marker_stub output has expected content."""
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4\n")

        output_dir = tmp_path / "output"
        wrapper = MarkerStubWrapper(output_dir)
        result = wrapper.process_pdf(pdf_path)

        assert result.status == "success"
        content = result.markdown_path.read_text()
        assert "page: 1" in content
        assert "repeat: 1" in content

    def test_marker_stub_handles_missing_pdf(self, tmp_path):
        """Verify marker_stub fails gracefully on missing PDF."""
        pdf_path = tmp_path / "nonexistent.pdf"

        output_dir = tmp_path / "output"
        wrapper = MarkerStubWrapper(output_dir)
        result = wrapper.process_pdf(pdf_path)

        assert result.status == "error"
        assert result.markdown_path is None
        assert "not found" in result.error_message.lower()


class TestP3Validation:
    """Test output validation functions."""

    def test_validate_markdown_output_complete(self, tmp_path):
        """Verify validation passes for complete output."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        # Create expected files
        pdf_path = "test.pdf"
        for page in [1, 2, 3]:
            contract = MarkdownOutputContract(
                pdf_path=pdf_path,
                page_number=page,
                repeat_number=1,
                parent_output_dir=output_dir,
            )
            contract.expected_path().write_text("content")

        # Validate
        wrapper = MarkerStubWrapper(output_dir)
        result = wrapper.validate_markdown_output(
            pdf_path=pdf_path,
            output_dir=output_dir,
            expected_page_count=3,
        )

        assert result.is_valid
        assert len(result.errors) == 0
        assert len(result.created_files) == 3

    def test_validate_markdown_output_missing_files(self, tmp_path):
        """Verify validation fails for missing files."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        # Create only page 1 and 3
        pdf_path = "test.pdf"
        for page in [1, 3]:
            contract = MarkdownOutputContract(
                pdf_path=pdf_path,
                page_number=page,
                repeat_number=1,
                parent_output_dir=output_dir,
            )
            contract.expected_path().write_text("content")

        # Validate expecting 3 pages
        wrapper = MarkerStubWrapper(output_dir)
        result = wrapper.validate_markdown_output(
            pdf_path=pdf_path,
            output_dir=output_dir,
            expected_page_count=3,
        )

        assert not result.is_valid
        assert len(result.errors) == 1  # Missing page 2
        assert "test_pg2" in result.errors[0]
        assert len(result.created_files) == 2  # Pages 1 and 3


class TestP3NamingRegex:
    """Test that regex from spec is enforced."""

    def test_regex_spec_compliance(self):
        """
        Verify contract names match official spec regex:
        {pdf_basename}_pg{page}_repeat{repeat}.md

        Pattern: ^{pdf_basename}_pg\\d+_repeat\\d+\\.md$
        """
        import re

        test_cases = [
            ("arxiv_2401_001_pg1_repeat1.md", "arxiv_2401_001", True),
            ("arxiv_2401_001_pg5_repeat3.md", "arxiv_2401_001", True),
            ("table_test_pg1_repeat1.md", "table_test", True),
            # Invalid cases
            ("arxiv_2401_001.md", "arxiv_2401_001", False),
            ("arxiv_2401_001_pg1.md", "arxiv_2401_001", False),
            ("arxiv_2401_001_page1_repeat1.md", "arxiv_2401_001", False),
        ]

        for filename, basename, should_match in test_cases:
            pattern = rf"^{re.escape(basename)}_pg\d+_repeat\d+\.md$"
            is_match = bool(re.match(pattern, filename))
            assert is_match == should_match, (
                f"Regex failed for {filename}: "
                f"pattern={pattern}, expected={should_match}, got={is_match}"
            )
