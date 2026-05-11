"""
Purpose: Typed data contracts for PDF benchmark scaffolding.
Lifecycle: PERMANENT
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ============================================================================
# Exceptions
# ============================================================================


class DatasetLoadError(Exception):
    """Raised when HuggingFace dataset loading fails or schema validation fails."""

    pass


@dataclass(frozen=True)
class BenchmarkProfile:
    name: str
    device: str
    max_files: int


@dataclass(frozen=True)
class RuntimeConfig:
    config_path: Path
    execution_strategy: str
    dataset_name: str
    dataset_splits: list[str]
    dataset_cache_dir: Path
    dataset_pdf_dir: Path
    dataset_markdown_dir: Path
    dataset_bench_data_dir: Path
    dataset_selection_mode: str
    profiles: dict[str, BenchmarkProfile]
    selected_profile: BenchmarkProfile


@dataclass(frozen=True)
class TaskResult:
    path: Path
    markdown_path: Path | None
    elapsed_seconds: float
    peak_ram_mb: float | None
    peak_vram_mb: float | None
    status: str
    error_message: str | None


@dataclass(frozen=True)
class BenchmarkSummary:
    profile: str
    model: str
    planned: int
    processed: int
    failed: int
    total_seconds: float


# ============================================================================
# PACKET P2: Data Provisioning Contracts
# ============================================================================


@dataclass
class DatasetInfo:
    """Info about downloaded HF dataset."""

    dataset: object  # datasets.DatasetDict
    available_splits: list[str]
    split_sizes: dict[str, int]


@dataclass
class SelectionManifest:
    """Deterministic selection audit trail."""

    selection_seed: int
    requested_quota: int
    selected_count: int
    timestamp: str  # ISO 8601
    splits_coverage: dict[str, dict]  # {split: {ids: [...], ranks: [...]}}
    config_version: str


@dataclass
class MaterializationInfo:
    """Materialization result tracking."""

    pdf_count: int
    pdfs_verified: int
    pdfs_failed: list[str]
    jsonl_files_created: list[Path]
    total_bytes: int


# ============================================================================
# PACKET P3: Output Layout Contracts
# ============================================================================


@dataclass
class MarkdownOutputContract:
    """Enforces official olmOCR-Bench markdown naming convention."""

    pdf_path: str
    page_number: int
    repeat_number: int = 1
    parent_output_dir: Path | None = None

    def expected_filename(self) -> str:
        """Return: {pdf_basename}_pg{page}_repeat{repeat}.md"""
        pdf_basename = Path(self.pdf_path).stem
        return f"{pdf_basename}_pg{self.page_number}_repeat{self.repeat_number}.md"

    def expected_path(self) -> Path:
        """Return: {parent_output_dir}/{expected_filename}"""
        if self.parent_output_dir is None:
            raise ValueError("parent_output_dir must be set")
        return self.parent_output_dir / self.expected_filename()

    def validate_file(self, actual_path: Path) -> bool:
        """Check if actual_path matches expected naming."""
        import re

        pdf_basename = Path(self.pdf_path).stem
        pattern = rf"^{re.escape(pdf_basename)}_pg\d+_repeat\d+\.md$"
        return bool(re.match(pattern, actual_path.name))


@dataclass
class ValidationResult:
    """Output validation result."""

    is_valid: bool
    errors: list[str]
    created_files: list[Path]
