"""Docling-backed implementation of the PDF parser port."""

from __future__ import annotations

import os
from io import BytesIO
from time import perf_counter
from typing import Literal

from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.pipeline_options import (
    AcceleratorDevice,
    AcceleratorOptions,
    PdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

from skg_pipeline.infrastructure.logging import build_event_extra, get_logger
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.errors import (
    PdfParseEngineError,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.parser_port import (
    PdfParseResult,
    PdfParserPort,
)

logger = get_logger(__name__)

AcceleratorDeviceLiteral = Literal["cpu", "cuda", "mps", "auto"]

_DEVICE_TO_DOCLING: dict[str, AcceleratorDevice] = {
    "cpu": AcceleratorDevice.CPU,
    "cuda": AcceleratorDevice.CUDA,
    "mps": AcceleratorDevice.MPS,
    "auto": AcceleratorDevice.AUTO,
}


def _is_cuda_available() -> bool:
    """Best-effort runtime probe for CUDA availability without importing torch eagerly."""
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class DoclingPdfParserAdapter(PdfParserPort):
    """Convert PDF bytes into markdown via Docling DocumentConverter."""

    def __init__(
        self,
        *,
        do_ocr: bool = False,
        do_table_structure: bool = True,
        accelerator_device: AcceleratorDeviceLiteral = "cpu",
        accelerator_num_threads: int | None = None,
    ) -> None:
        self._do_ocr = do_ocr
        self._do_table_structure = do_table_structure
        self._accelerator_device = accelerator_device
        self._accelerator_num_threads = accelerator_num_threads
        self._converter: DocumentConverter | None = None

    def parse(self, *, pdf_bytes: bytes, document_name: str) -> PdfParseResult:
        """Parse one PDF input using lazily initialized Docling converter."""
        try:
            converter = self._get_or_create_converter()
            started_at = perf_counter()
            result = converter.convert(
                DocumentStream(name=document_name, stream=BytesIO(pdf_bytes))
            )
            parse_duration_ms = int((perf_counter() - started_at) * 1000)

            markdown_content = result.document.export_to_markdown()
            page_count = len(result.pages) if result.pages is not None else None
            return PdfParseResult(
                markdown_content=markdown_content,
                page_count=page_count,
                parse_duration_ms=parse_duration_ms,
                metadata={"parse_duration_ms": parse_duration_ms},
            )
        except PdfParseEngineError:
            raise
        except Exception as exc:
            raise PdfParseEngineError(
                f"Docling failed to parse document '{document_name}': {exc}"
            ) from exc

    def _get_or_create_converter(self) -> DocumentConverter:
        if self._converter is None:
            options = PdfPipelineOptions()
            options.do_ocr = self._do_ocr
            options.do_table_structure = self._do_table_structure

            requested_device = str(self._accelerator_device).strip().lower()
            docling_device = _DEVICE_TO_DOCLING.get(requested_device, AcceleratorDevice.CPU)
            cuda_available = _is_cuda_available()
            if requested_device == "cuda" and not cuda_available:
                raise PdfParseEngineError(
                    "Docling accelerator_device='cuda' requested but torch.cuda.is_available() "
                    "returned False. Install a CUDA-enabled torch wheel or fallback to "
                    "accelerator_device='cpu'/'auto'."
                )

            accelerator_kwargs: dict[str, object] = {"device": docling_device}
            if self._accelerator_num_threads is not None:
                accelerator_kwargs["num_threads"] = int(self._accelerator_num_threads)
            options.accelerator_options = AcceleratorOptions(**accelerator_kwargs)

            self._converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=options),
                }
            )

            logger.info(
                "pdf_parsing accelerator initialized.",
                extra=build_event_extra(
                    event="stage4_pdf_parsing_accelerator_initialized",
                    status="started",
                    accelerator_device=requested_device,
                    accelerator_num_threads=self._accelerator_num_threads,
                    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    cuda_available=cuda_available,
                    do_ocr=self._do_ocr,
                    do_table_structure=self._do_table_structure,
                ),
            )

        return self._converter
