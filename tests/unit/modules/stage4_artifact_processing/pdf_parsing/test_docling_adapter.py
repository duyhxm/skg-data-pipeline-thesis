from __future__ import annotations

from io import BytesIO
from typing import Any

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing import (
    docling_adapter as docling_adapter_module,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.docling_adapter import (
    DoclingPdfParserAdapter,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.errors import (
    PdfParseEngineError,
)


def _make_text_pdf_bytes(text: str = "hello docling") -> bytes:
    stream = BytesIO()
    pdf_canvas = canvas.Canvas(stream, pagesize=letter)
    pdf_canvas.drawString(72, 720, text)
    pdf_canvas.save()
    return stream.getvalue()


class _FakeDocument:
    def __init__(self, markdown: str) -> None:
        self._markdown = markdown

    def export_to_markdown(self) -> str:
        return self._markdown


class _FakeConversionResult:
    def __init__(self, markdown: str, page_count: int = 1) -> None:
        self.document = _FakeDocument(markdown)
        self.pages = [object()] * page_count


class _FakeConverter:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def convert(self, stream: Any) -> _FakeConversionResult:
        self.calls.append({"name": stream.name})
        return _FakeConversionResult(markdown="# Parsed output\n")


def test_parse_returns_markdown_for_valid_pdf():
    adapter = DoclingPdfParserAdapter()
    result = adapter.parse(
        pdf_bytes=_make_text_pdf_bytes("This is a valid PDF"),
        document_name="valid.pdf",
    )

    assert isinstance(result.markdown_content, str)
    assert result.markdown_content.strip() != ""
    assert result.page_count is not None and result.page_count >= 1
    assert result.parse_duration_ms is not None
    assert result.metadata["parse_duration_ms"] == result.parse_duration_ms


def test_parse_wraps_docling_failure_into_engine_error():
    adapter = DoclingPdfParserAdapter()

    with pytest.raises(PdfParseEngineError):
        adapter.parse(pdf_bytes=b"not-a-pdf", document_name="broken.pdf")


def test_parse_wraps_empty_input_into_engine_error():
    adapter = DoclingPdfParserAdapter()

    with pytest.raises(PdfParseEngineError):
        adapter.parse(pdf_bytes=b"", document_name="empty.pdf")


def test_lazy_initialization_creates_converter_once(monkeypatch: pytest.MonkeyPatch):
    init_calls: list[tuple[bool, bool]] = []
    fake_converter = _FakeConverter()

    def _fake_get_or_create_converter(self: DoclingPdfParserAdapter) -> _FakeConverter:
        if self._converter is None:
            init_calls.append((self._do_ocr, self._do_table_structure))
            self._converter = fake_converter
        return self._converter

    monkeypatch.setattr(
        DoclingPdfParserAdapter,
        "_get_or_create_converter",
        _fake_get_or_create_converter,
    )

    adapter = DoclingPdfParserAdapter(do_ocr=True, do_table_structure=False)
    adapter.parse(pdf_bytes=b"pdf-1", document_name="first.pdf")
    adapter.parse(pdf_bytes=b"pdf-2", document_name="second.pdf")

    assert init_calls == [(True, False)]
    assert [entry["name"] for entry in fake_converter.calls] == ["first.pdf", "second.pdf"]


def test_get_or_create_converter_passes_accelerator_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adapter must build AcceleratorOptions(device=CUDA, num_threads=4) from constructor."""

    captured: dict[str, Any] = {}

    class _CapturingPdfPipelineOptions:
        def __init__(self) -> None:
            self.do_ocr = False
            self.do_table_structure = True
            self.accelerator_options: Any = None

    class _CapturingAcceleratorOptions:
        def __init__(self, **kwargs: Any) -> None:
            captured["accelerator_kwargs"] = kwargs

    class _CapturingFormatOption:
        def __init__(self, *, pipeline_options: Any) -> None:
            captured["pipeline_options"] = pipeline_options

    class _CapturingDocumentConverter:
        def __init__(self, *, format_options: dict[Any, Any]) -> None:
            captured["format_options"] = format_options

    monkeypatch.setattr(docling_adapter_module, "PdfPipelineOptions", _CapturingPdfPipelineOptions)
    monkeypatch.setattr(
        docling_adapter_module, "AcceleratorOptions", _CapturingAcceleratorOptions
    )
    monkeypatch.setattr(docling_adapter_module, "PdfFormatOption", _CapturingFormatOption)
    monkeypatch.setattr(docling_adapter_module, "DocumentConverter", _CapturingDocumentConverter)
    monkeypatch.setattr(docling_adapter_module, "_is_cuda_available", lambda: True)

    adapter = DoclingPdfParserAdapter(
        do_ocr=False,
        do_table_structure=True,
        accelerator_device="cuda",
        accelerator_num_threads=4,
    )
    adapter._get_or_create_converter()

    assert captured["accelerator_kwargs"]["device"] == docling_adapter_module.AcceleratorDevice.CUDA
    assert captured["accelerator_kwargs"]["num_threads"] == 4
    assert isinstance(captured["pipeline_options"], _CapturingPdfPipelineOptions)
    assert captured["pipeline_options"].accelerator_options is not None


def test_get_or_create_converter_omits_num_threads_when_not_provided(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When num_threads is None, AcceleratorOptions should be built without that kwarg."""

    captured: dict[str, Any] = {}

    class _NoOpPdfPipelineOptions:
        def __init__(self) -> None:
            self.do_ocr = False
            self.do_table_structure = True
            self.accelerator_options: Any = None

    class _CapturingAcceleratorOptions:
        def __init__(self, **kwargs: Any) -> None:
            captured["accelerator_kwargs"] = kwargs

    monkeypatch.setattr(docling_adapter_module, "PdfPipelineOptions", _NoOpPdfPipelineOptions)
    monkeypatch.setattr(
        docling_adapter_module, "AcceleratorOptions", _CapturingAcceleratorOptions
    )
    monkeypatch.setattr(docling_adapter_module, "PdfFormatOption", lambda *, pipeline_options: None)
    monkeypatch.setattr(docling_adapter_module, "DocumentConverter", lambda *, format_options: None)
    monkeypatch.setattr(docling_adapter_module, "_is_cuda_available", lambda: False)

    adapter = DoclingPdfParserAdapter(accelerator_device="cpu", accelerator_num_threads=None)
    adapter._get_or_create_converter()

    assert "num_threads" not in captured["accelerator_kwargs"]
    assert (
        captured["accelerator_kwargs"]["device"]
        == docling_adapter_module.AcceleratorDevice.CPU
    )


def test_cuda_requested_but_unavailable_raises_engine_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hard fail-fast instead of silent fallback when accelerator_device='cuda' but no CUDA."""

    monkeypatch.setattr(docling_adapter_module, "_is_cuda_available", lambda: False)
    adapter = DoclingPdfParserAdapter(accelerator_device="cuda")

    with pytest.raises(PdfParseEngineError, match="cuda"):
        adapter._get_or_create_converter()
