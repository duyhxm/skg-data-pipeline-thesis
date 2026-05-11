"""
Purpose: Lightweight stub wrapper for sequential benchmark orchestration validation.
Lifecycle: PERMANENT

P3 Update: Enforces official olmOCR-Bench markdown naming contract.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

from scripts.quality.experiments.pdf_benchmark.base_wrapper import BasePdfModelWrapper
from scripts.quality.experiments.pdf_benchmark.types import (
    MarkdownOutputContract,
    TaskResult,
)


class MarkerStubWrapper(BasePdfModelWrapper):
    def __init__(self, markdown_dir: Path) -> None:
        self._markdown_dir = markdown_dir
        self._markdown_dir.mkdir(parents=True, exist_ok=True)

    @property
    def model_name(self) -> str:
        return "marker_stub"

    def process_pdf(self, pdf_path: Path) -> TaskResult:
        start = perf_counter()
        if not pdf_path.exists() or not pdf_path.is_file():
            elapsed_seconds = perf_counter() - start
            return TaskResult(
                path=pdf_path,
                markdown_path=None,
                elapsed_seconds=elapsed_seconds,
                peak_ram_mb=None,
                peak_vram_mb=None,
                status="error",
                error_message=f"PDF file not found: {pdf_path}",
            )

        # Smoke-read a small byte range to validate file readability.
        with pdf_path.open("rb") as handle:
            _ = handle.read(64)

        # P3: Enforce naming contract for repeat 1, page 1
        # (stub doesn't actually extract pages - just creates one output per PDF)
        contract = MarkdownOutputContract(
            pdf_path=str(pdf_path),
            page_number=1,
            repeat_number=1,
            parent_output_dir=self._markdown_dir,
        )

        markdown_path = contract.expected_path()
        markdown_path.write_text(
            "# STUB OUTPUT\n"
            f"source: {pdf_path.name}\n"
            "model: marker_stub\n"
            "page: 1\n"
            "repeat: 1\n",
            encoding="utf-8",
        )

        elapsed_seconds = perf_counter() - start
        return TaskResult(
            path=pdf_path,
            markdown_path=markdown_path,
            elapsed_seconds=elapsed_seconds,
            peak_ram_mb=None,
            peak_vram_mb=None,
            status="success",
            error_message=None,
        )
