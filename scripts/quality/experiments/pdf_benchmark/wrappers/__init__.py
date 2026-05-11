"""
Purpose: Wrapper namespace for benchmark model adapters.
Lifecycle: PERMANENT
"""

from __future__ import annotations

from pathlib import Path

from scripts.quality.experiments.pdf_benchmark.base_wrapper import BasePdfModelWrapper
from scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper import (
    DoclingWrapper,
)
from scripts.quality.experiments.pdf_benchmark.wrappers.marker_stub_wrapper import (
    MarkerStubWrapper,
)


def get_wrapper(
    model_name: str,
    *,
    markdown_dir: Path,
    device: str = "cpu",
    wrapper_options: dict[str, object] | None = None,
) -> BasePdfModelWrapper:
    normalized = model_name.strip().lower()
    if normalized == "marker_stub":
        return MarkerStubWrapper(markdown_dir=markdown_dir)
    if normalized == "docling":
        return DoclingWrapper(
            markdown_dir=markdown_dir,
            device=device,
            wrapper_options=wrapper_options,
        )

    raise ValueError(
        "Unknown model " f"'{model_name}'. Supported models: marker_stub, docling"
    )


__all__ = [
    "get_wrapper",
    "MarkerStubWrapper",
    "DoclingWrapper",
]
