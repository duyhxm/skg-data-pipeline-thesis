"""Unit tests for ReferenceLocator."""

from __future__ import annotations

import pytest

from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.locator import (
    ReferenceLocator,
)


@pytest.fixture
def locator() -> ReferenceLocator:
    return ReferenceLocator()


class TestExtractReferenceBlock:
    def test_extracts_references_section(self, locator: ReferenceLocator) -> None:
        # Arrange
        markdown = (
            "# Introduction\n"
            "Some introductory text here.\n"
            "\n"
            "# References\n"
            "- [1] First paper about machine learning.\n"
            "- [2] Second paper about neural networks.\n"
        )

        # Act
        result = locator.extract_reference_block(markdown)

        # Assert
        assert result is not None
        assert "- [1] First paper about machine learning." in result
        assert "- [2] Second paper about neural networks." in result
        assert "Introduction" not in result

    def test_extracts_bibliography_section(self, locator: ReferenceLocator) -> None:
        # Arrange
        markdown = (
            "## Bibliography\n"
            "1. Author A. Title One. Journal of Things. 2023.\n"
            "2. Author B. Title Two. Conference on Stuff. 2024.\n"
        )

        # Act
        result = locator.extract_reference_block(markdown)

        # Assert
        assert result is not None
        assert "Author A. Title One." in result
        assert "Author B. Title Two." in result

    def test_stops_at_appendix(self, locator: ReferenceLocator) -> None:
        # Arrange
        markdown = (
            "# References\n"
            "- [1] A foundational paper.\n"
            "- [2] Another important work.\n"
            "\n"
            "# Appendix\n"
            "## Dataset Details\n"
            "The dataset was collected from various sources.\n"
        )

        # Act
        result = locator.extract_reference_block(markdown)

        # Assert
        assert result is not None
        assert "- [1] A foundational paper." in result
        assert "- [2] Another important work." in result
        assert "Dataset Details" not in result
        assert "collected from various sources" not in result

    def test_stops_at_top_level_header(self, locator: ReferenceLocator) -> None:
        # Arrange
        markdown = (
            "# References\n"
            "- [1] Reference one.\n"
            "- [2] Reference two.\n"
            "\n"
            "# Another Section\n"
            "This should not be in the references.\n"
        )

        # Act
        result = locator.extract_reference_block(markdown)

        # Assert
        assert result is not None
        assert "- [1] Reference one." in result
        assert "- [2] Reference two." in result
        assert "Another Section" not in result
        assert "should not be in the references" not in result

    def test_continues_through_sub_headers(self, locator: ReferenceLocator) -> None:
        # Arrange
        markdown = (
            "# References\n"
            "- [1] First paper.\n"
            "\n"
            "## Key References\n"
            "- [2] Second paper.\n"
            "\n"
            "### Additional Sources\n"
            "- [3] Third paper.\n"
        )

        # Act
        result = locator.extract_reference_block(markdown)

        # Assert
        assert result is not None
        assert "- [1] First paper." in result
        assert "## Key References" in result
        assert "- [2] Second paper." in result
        assert "### Additional Sources" in result
        assert "- [3] Third paper." in result

    def test_returns_none_when_no_references(self, locator: ReferenceLocator) -> None:
        # Arrange
        markdown = (
            "# Introduction\n"
            "This paper explores important topics.\n"
            "\n"
            "# Methodology\n"
            "We used the following approach.\n"
            "\n"
            "# Conclusion\n"
            "Our results show significant improvement.\n"
        )

        # Act
        result = locator.extract_reference_block(markdown)

        # Assert
        assert result is None

    def test_handles_case_insensitive_headers(self, locator: ReferenceLocator) -> None:
        # Arrange
        markdown_upper = (
            "# REFERENCES\n"
            "- [1] Citation in all-caps header.\n"
        )
        markdown_mixed = (
            "# bibliography\n"
            "- [1] Citation in lowercase bibliography.\n"
        )

        # Act
        result_upper = locator.extract_reference_block(markdown_upper)
        result_mixed = locator.extract_reference_block(markdown_mixed)

        # Assert
        assert result_upper is not None
        assert "- [1] Citation in all-caps header." in result_upper

        assert result_mixed is not None
        assert "- [1] Citation in lowercase bibliography." in result_mixed

    def test_handles_numbered_list(self, locator: ReferenceLocator) -> None:
        # Arrange
        markdown = (
            "# References\n"
            "1. First author. First title. 2020.\n"
            "2. Second author. Second title. 2021.\n"
            "3. Third author. Third title. 2022.\n"
        )

        # Act
        result = locator.extract_reference_block(markdown)

        # Assert
        assert result is not None
        assert "1. First author. First title. 2020." in result
        assert "2. Second author. Second title. 2021." in result
        assert "3. Third author. Third title. 2022." in result

    def test_empty_references_section(self, locator: ReferenceLocator) -> None:
        # Arrange
        markdown = (
            "# References\n"
            "\n"
            "# Appendix\n"
        )

        # Act
        result = locator.extract_reference_block(markdown)

        # Assert
        assert result is None

    def test_stops_at_horizontal_rule(self, locator: ReferenceLocator) -> None:
        # Arrange
        markdown = (
            "# References\n"
            "- [1] First paper.\n"
            "- [2] Second paper.\n"
            "---\n"
            "Some postscript note that should not be included.\n"
        )

        # Act
        result = locator.extract_reference_block(markdown)

        # Assert
        assert result is not None
        assert "- [1] First paper." in result
        assert "- [2] Second paper." in result
        assert "---" not in result
        assert "postscript" not in result


class TestBPlusStopStrategy:
    """Tests for the B+ multi-layer stop strategy."""

    def test_stops_at_double_hash_checklist(self) -> None:
        """## Checklist should stop extraction."""
        markdown = """## References
- [1] Author A. Title. Venue, 2020.
- [2] Author B. Title. Venue, 2021.

## Checklist
1. For all authors...
2. Did you include...
"""
        locator = ReferenceLocator()
        result = locator.extract_reference_block(markdown)
        assert result is not None
        assert "## Checklist" not in result
        assert "For all authors" not in result
        assert "[1] Author A" in result
        assert "[2] Author B" in result

    def test_stops_at_double_hash_acknowledgments(self) -> None:
        """## Acknowledgements should stop extraction."""
        markdown = """## References
- [1] Paper one.

## Acknowledgements
We thank...
"""
        result = ReferenceLocator().extract_reference_block(markdown)
        assert result is not None
        assert "We thank" not in result

    def test_stops_at_double_hash_appendix(self) -> None:
        """## Appendix should stop extraction."""
        markdown = """## References
- [1] Paper one.

## Appendix A: Proofs
Theorem 1...
"""
        result = ReferenceLocator().extract_reference_block(markdown)
        assert result is not None
        assert "Theorem 1" not in result

    def test_stops_at_double_hash_supplementary(self) -> None:
        """## Supplementary Material should stop."""
        markdown = """## References
- [1] Paper one.

## Supplementary Material
Additional data...
"""
        result = ReferenceLocator().extract_reference_block(markdown)
        assert result is not None
        assert "Additional data" not in result

    def test_continues_through_reference_subsection(self) -> None:
        """## Primary References or ## Bibliography should NOT stop."""
        markdown = """## References
- [1] Paper one.

## Primary References
- [2] Paper two.

## Bibliography (continued)
- [3] Paper three.
"""
        result = ReferenceLocator().extract_reference_block(markdown)
        assert result is not None
        assert "Primary References" in result
        assert "[2] Paper two" in result
        assert "[3] Paper three" in result

    def test_bullet_density_fallback_stops_at_paragraph(self) -> None:
        """3+ consecutive non-bullet lines should trigger bullet-density stop."""
        markdown = """## References
- [1] Author A. Title. Venue, 2020.
- [2] Author B. Title. Venue, 2021.
- [3] Author C. Title. Venue, 2022.

This is a paragraph of discussion text that appears after the references.
It continues for another line to make sure.
And a third line to trigger the fallback.
"""
        result = ReferenceLocator().extract_reference_block(markdown)
        assert result is not None
        assert "[1] Author A" in result
        assert "[2] Author B" in result
        assert "[3] Author C" in result
        assert "discussion text" not in result
        assert "third line to trigger" not in result

    def test_bullet_density_allows_single_wrap_line(self) -> None:
        """A single non-bullet line (text wrap) between bullets should be allowed."""
        markdown = """## References
- [1] Author A. A very long title that
    wraps to a second line. Venue, 2020.
- [2] Author B. Title. Venue, 2021.
"""
        result = ReferenceLocator().extract_reference_block(markdown)
        assert result is not None
        assert "wraps to a second line" in result
        assert "[2] Author B" in result

    def test_bullet_density_resets_on_blank_line(self) -> None:
        """Blank lines between non-bullets should reset the counter."""
        markdown = """## References
- [1] Author A. Title.

Author note: See also this.

Another note here.
"""
        result = ReferenceLocator().extract_reference_block(markdown)
        assert result is not None
        assert "[1] Author A" in result
        assert "Author note" in result
        assert "Another note" in result

    def test_bullet_density_handles_plain_dash_format(self) -> None:
        """Paper-1 style: - Author, ... format without [N] markers."""
        markdown = """## References
- Abbeel, P. and Ng, A. Y. Apprenticeship learning. ICML, 2004.
- Argall, B. D., Chernova, S. A survey of robot learning. RAS, 2009.
- Billard, A., Calinon, S. Survey: Robot programming. Handbook, 2008.
- de Haan, P., Jayaraman, D. Causal confusion in imitation learning. NeurIPS, 2019.
- Etesami, J. and Geiger, P. Causal transfer for imitation learning. AAAI, 2020.
"""
        result = ReferenceLocator().extract_reference_block(markdown)
        assert result is not None
        assert "Abbeel" in result
        assert "Argall" in result
        assert "Billard" in result
        assert "de Haan" in result
        assert "Etesami" in result


class TestChunkReferenceBlock:
    """Tests for chunk_reference_block() method."""

    @staticmethod
    def _make_refs(count: int, *, include_wrap: bool = False) -> str:
        """Build reference block with *count* bullet-style references."""
        lines: list[str] = []
        for i in range(1, count + 1):
            lines.append(f"- [{i}] Reference number {i}. Author A{i}. Title of paper {i}. 202{i % 10}.")
            if include_wrap and i % 2 == 0:
                lines.append(f"    Continued description for reference {i} wrapping to next line.")
        return "\n".join(lines)

    def test_chunk_25_refs_chunk10_returns_3_chunks(
        self, locator: ReferenceLocator,
    ) -> None:
        """25 references with chunk_size=10 should yield 3 chunks (10+10+5)."""
        # Arrange
        reference_text = self._make_refs(25)

        # Act
        chunks = locator.chunk_reference_block(reference_text, chunk_size=10)

        # Assert
        assert len(chunks) == 3
        # First chunk: refs 1-10
        assert "- [1] Reference number 1." in chunks[0]
        assert "- [10] Reference number 10." in chunks[0]
        assert "- [11] Reference number 11." not in chunks[0]
        # Second chunk: refs 11-20
        assert "- [11] Reference number 11." in chunks[1]
        assert "- [20] Reference number 20." in chunks[1]
        assert "- [21] Reference number 21." not in chunks[1]
        # Third chunk: refs 21-25
        assert "- [21] Reference number 21." in chunks[2]
        assert "- [25] Reference number 25." in chunks[2]

    def test_chunk_5_refs_chunk10_returns_1_chunk(
        self, locator: ReferenceLocator,
    ) -> None:
        """5 references with chunk_size=10 should yield 1 chunk."""
        # Arrange
        reference_text = self._make_refs(5)

        # Act
        chunks = locator.chunk_reference_block(reference_text, chunk_size=10)

        # Assert
        assert len(chunks) == 1
        assert "- [1] Reference number 1." in chunks[0]
        assert "- [5] Reference number 5." in chunks[0]

    def test_chunk_empty_text_returns_empty(
        self, locator: ReferenceLocator,
    ) -> None:
        """Empty or whitespace-only text should return empty list."""
        # Act & Assert
        assert locator.chunk_reference_block("") == []
        assert locator.chunk_reference_block("   \n  \n  ") == []

    def test_chunk_no_bullets_returns_empty(
        self, locator: ReferenceLocator,
    ) -> None:
        """Text without bullet-pattern lines should return empty list."""
        # Arrange
        reference_text = (
            "This is some plain text.\n"
            "It contains references but no bullet markers.\n"
            "Just plain author-year citations like Smith (2020).\n"
        )

        # Act
        chunks = locator.chunk_reference_block(reference_text)

        # Assert
        assert chunks == []
