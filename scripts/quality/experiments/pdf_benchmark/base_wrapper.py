"""
Purpose: Abstract model wrapper contract for PDF benchmark scaffolding.
Lifecycle: PERMANENT
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from .types import MarkdownOutputContract, TaskResult, ValidationResult


class BasePdfModelWrapper(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return stable model identifier used in benchmark reports."""

    @abstractmethod
    def process_pdf(self, pdf_path: Path) -> TaskResult:
        """Process one PDF path and return deterministic task metadata."""

    def create_markdown_contract(
        self,
        pdf_path: str,
        page_number: int,
        repeat_number: int = 1,
    ) -> MarkdownOutputContract:
        """Helper to create markdown output contract for a page/repeat."""
        return MarkdownOutputContract(
            pdf_path=pdf_path,
            page_number=page_number,
            repeat_number=repeat_number,
            parent_output_dir=None,  # Set by caller
        )

    def validate_markdown_output(
        self,
        pdf_path: str,
        output_dir: Path,
        expected_page_count: int,
    ) -> ValidationResult:
        """
        Check that output_dir contains all expected markdown files.

        Returns dict with:
        - is_valid (bool)
        - errors (list of missing file descriptions)
        - created_files (list of Path objects found)
        """
        errors = []
        created_files = []

        # Check each expected page and repeat
        for page_num in range(1, expected_page_count + 1):
            contract = MarkdownOutputContract(
                pdf_path=pdf_path,
                page_number=page_num,
                repeat_number=1,  # Default: single repeat per page
                parent_output_dir=output_dir,
            )

            expected_path = contract.expected_path()
            if expected_path.exists():
                created_files.append(expected_path)
            else:
                errors.append(f"Missing: {contract.expected_filename()}")

        is_valid = len(errors) == 0
        return ValidationResult(
            is_valid=is_valid,
            errors=errors,
            created_files=created_files,
        )
