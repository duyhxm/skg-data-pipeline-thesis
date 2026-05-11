from __future__ import annotations

import enum
import types
from pathlib import Path

import pytest

from scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper import (
    DoclingWrapper,
)


class _FakeDocument:
    def __init__(self, markdown: str) -> None:
        self._markdown = markdown

    def export_to_markdown(self) -> str:
        return self._markdown


class _FailingDocument:
    def export_to_markdown(self) -> str:
        raise RuntimeError("synthetic export failure")


class _FakeConversionResult:
    def __init__(
        self,
        markdown: str,
        *,
        status: object,
        errors: object | None = None,
        has_document: bool = True,
    ) -> None:
        self.document = _FakeDocument(markdown) if has_document else None
        self.status = status
        self.errors = [] if errors is None else errors


class _FakeConversionStatus(enum.Enum):
    PENDING = "PENDING"
    STARTED = "STARTED"
    FAILURE = "FAILURE"
    SUCCESS = "SUCCESS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    SKIPPED = "SKIPPED"


def _write_pdf(tmp_path: Path, name: str = "sample.pdf") -> Path:
    pdf_path = tmp_path / name
    pdf_path.write_bytes(b"%PDF-1.4\n%r2\n")
    return pdf_path


def test_docling_api_mode_attempted_first_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = _write_pdf(tmp_path)
    import_calls: list[str] = []

    def fake_import_module(module_name: str) -> object:
        import_calls.append(module_name)
        if module_name == "docling.document_converter":

            class _FakeConverter:
                def convert(self, source: str, *, raises_on_error: bool) -> object:
                    assert source.endswith("sample.pdf")
                    assert raises_on_error is False
                    return _FakeConversionResult(
                        "# api-first",
                        status=_FakeConversionStatus.SUCCESS,
                    )

            return types.SimpleNamespace(DocumentConverter=_FakeConverter)
        if module_name == "docling.datamodel.base_models":
            return types.SimpleNamespace(ConversionStatus=_FakeConversionStatus)
        raise ModuleNotFoundError(module_name)

    def fail_cli_lookup(_command_name: str) -> str:
        raise AssertionError("CLI lookup must not run in default api mode")

    monkeypatch.setattr(
        "scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper.importlib.import_module",
        fake_import_module,
    )
    monkeypatch.setattr(
        "scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper.shutil.which",
        fail_cli_lookup,
    )

    wrapper = DoclingWrapper(
        markdown_dir=tmp_path / "markdown",
        device="cpu",
        wrapper_options={},
    )
    result = wrapper.process_pdf(pdf_path)

    assert result.status == "ok"
    assert result.markdown_path is not None
    assert result.markdown_path.read_text(encoding="utf-8") == "# api-first"
    assert import_calls[0] == "docling.document_converter"


def test_docling_missing_api_returns_actionable_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = _write_pdf(tmp_path)

    monkeypatch.setattr(
        "scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper.importlib.import_module",
        lambda _module_name: (_ for _ in ()).throw(ModuleNotFoundError("docling")),
    )
    monkeypatch.setattr(
        "scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper.importlib_metadata.version",
        lambda _package_name: "0.99.0-test",
    )

    wrapper = DoclingWrapper(
        markdown_dir=tmp_path / "markdown",
        device="cpu",
        wrapper_options={"mode": "api", "timeout_seconds": 5},
    )
    result = wrapper.process_pdf(pdf_path)

    assert result.status == "error"
    assert result.error_message is not None
    assert "Expected symbol:" in result.error_message
    assert "docling.document_converter.DocumentConverter" in result.error_message
    assert "Installed docling version hint: 0.99.0-test" in result.error_message


def test_docling_llm_enabled_in_api_mode_returns_explicit_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = _write_pdf(tmp_path)

    class _FakeConverter:
        def convert(self, source: str) -> object:
            return _FakeConversionResult(
                "# should-not-run",
                status=_FakeConversionStatus.SUCCESS,
            )

    monkeypatch.setattr(
        "scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper.importlib.import_module",
        lambda module_name: (
            types.SimpleNamespace(DocumentConverter=_FakeConverter)
            if module_name == "docling.document_converter"
            else (_ for _ in ()).throw(ModuleNotFoundError(module_name))
        ),
    )

    wrapper = DoclingWrapper(
        markdown_dir=tmp_path / "markdown",
        device="cpu",
        wrapper_options={"mode": "api", "llm_enabled": True},
    )
    result = wrapper.process_pdf(pdf_path)

    assert result.status == "error"
    assert result.error_message is not None
    assert (
        "llm_enabled=true is currently unsupported in API mode" in result.error_message
    )


def test_docling_api_partial_success_proceeds_to_markdown_extraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = _write_pdf(tmp_path)

    class _FakeConverter:
        def convert(self, source: str, *, raises_on_error: bool) -> object:
            assert source.endswith("sample.pdf")
            assert raises_on_error is False
            return _FakeConversionResult(
                "# partial",
                status=_FakeConversionStatus.PARTIAL_SUCCESS,
                errors=["page 2 had OCR issue"],
            )

    monkeypatch.setattr(
        "scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper.importlib.import_module",
        lambda module_name: (
            types.SimpleNamespace(DocumentConverter=_FakeConverter)
            if module_name == "docling.document_converter"
            else (
                types.SimpleNamespace(ConversionStatus=_FakeConversionStatus)
                if module_name == "docling.datamodel.base_models"
                else (_ for _ in ()).throw(ModuleNotFoundError(module_name))
            )
        ),
    )

    wrapper = DoclingWrapper(
        markdown_dir=tmp_path / "markdown",
        device="cpu",
        wrapper_options={"mode": "api", "timeout_seconds": 5},
    )
    result = wrapper.process_pdf(pdf_path)

    assert result.status == "ok"
    assert result.markdown_path is not None
    assert result.markdown_path.read_text(encoding="utf-8") == "# partial"


def test_docling_api_missing_document_returns_contract_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = _write_pdf(tmp_path)

    class _FakeConverter:
        def convert(self, source: str, *, raises_on_error: bool) -> object:
            assert source.endswith("sample.pdf")
            assert raises_on_error is False
            return _FakeConversionResult(
                "# ignored",
                status=_FakeConversionStatus.SUCCESS,
                has_document=False,
            )

    monkeypatch.setattr(
        "scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper.importlib.import_module",
        lambda module_name: (
            types.SimpleNamespace(DocumentConverter=_FakeConverter)
            if module_name == "docling.document_converter"
            else (
                types.SimpleNamespace(ConversionStatus=_FakeConversionStatus)
                if module_name == "docling.datamodel.base_models"
                else (_ for _ in ()).throw(ModuleNotFoundError(module_name))
            )
        ),
    )

    wrapper = DoclingWrapper(
        markdown_dir=tmp_path / "markdown",
        device="cpu",
        wrapper_options={"mode": "api", "timeout_seconds": 5},
    )
    result = wrapper.process_pdf(pdf_path)

    assert result.status == "error"
    assert result.error_message is not None
    assert "ConversionResult.document is missing." in result.error_message


def test_docling_api_export_failure_returns_contract_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = _write_pdf(tmp_path)

    class _FakeConverter:
        def convert(self, source: str, *, raises_on_error: bool) -> object:
            assert source.endswith("sample.pdf")
            assert raises_on_error is False
            return types.SimpleNamespace(
                document=_FailingDocument(),
                status=_FakeConversionStatus.SUCCESS,
                errors=[],
            )

    monkeypatch.setattr(
        "scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper.importlib.import_module",
        lambda module_name: (
            types.SimpleNamespace(DocumentConverter=_FakeConverter)
            if module_name == "docling.document_converter"
            else (
                types.SimpleNamespace(ConversionStatus=_FakeConversionStatus)
                if module_name == "docling.datamodel.base_models"
                else (_ for _ in ()).throw(ModuleNotFoundError(module_name))
            )
        ),
    )

    wrapper = DoclingWrapper(
        markdown_dir=tmp_path / "markdown",
        device="cpu",
        wrapper_options={"mode": "api", "timeout_seconds": 5},
    )
    result = wrapper.process_pdf(pdf_path)

    assert result.status == "error"
    assert result.error_message is not None
    assert "ConversionResult.document.export_to_markdown() failed:" in result.error_message
    assert "synthetic export failure" in result.error_message


def test_docling_api_empty_markdown_returns_contract_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = _write_pdf(tmp_path)

    class _FakeConverter:
        def convert(self, source: str, *, raises_on_error: bool) -> object:
            assert source.endswith("sample.pdf")
            assert raises_on_error is False
            return _FakeConversionResult(
                "   ",
                status=_FakeConversionStatus.SUCCESS,
            )

    monkeypatch.setattr(
        "scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper.importlib.import_module",
        lambda module_name: (
            types.SimpleNamespace(DocumentConverter=_FakeConverter)
            if module_name == "docling.document_converter"
            else (
                types.SimpleNamespace(ConversionStatus=_FakeConversionStatus)
                if module_name == "docling.datamodel.base_models"
                else (_ for _ in ()).throw(ModuleNotFoundError(module_name))
            )
        ),
    )

    wrapper = DoclingWrapper(
        markdown_dir=tmp_path / "markdown",
        device="cpu",
        wrapper_options={"mode": "api", "timeout_seconds": 5},
    )
    result = wrapper.process_pdf(pdf_path)

    assert result.status == "error"
    assert result.error_message is not None
    assert (
        "ConversionResult.document.export_to_markdown() returned empty markdown."
        in result.error_message
    )


@pytest.mark.parametrize(
    ("status_value", "expected_fragment"),
    [
        (_FakeConversionStatus.FAILURE, "FAILURE"),
        (_FakeConversionStatus.SKIPPED, "SKIPPED"),
    ],
)
def test_docling_api_failure_like_status_returns_error_with_status_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_value: _FakeConversionStatus,
    expected_fragment: str,
) -> None:
    pdf_path = _write_pdf(tmp_path)

    class _FakeConverter:
        def convert(self, source: str, *, raises_on_error: bool) -> object:
            assert source.endswith("sample.pdf")
            assert raises_on_error is False
            return _FakeConversionResult(
                "# ignored",
                status=status_value,
                errors=["synthetic conversion error"],
            )

    monkeypatch.setattr(
        "scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper.importlib.import_module",
        lambda module_name: (
            types.SimpleNamespace(DocumentConverter=_FakeConverter)
            if module_name == "docling.document_converter"
            else (
                types.SimpleNamespace(ConversionStatus=_FakeConversionStatus)
                if module_name == "docling.datamodel.base_models"
                else (_ for _ in ()).throw(ModuleNotFoundError(module_name))
            )
        ),
    )

    wrapper = DoclingWrapper(
        markdown_dir=tmp_path / "markdown",
        device="cpu",
        wrapper_options={"mode": "api", "timeout_seconds": 5},
    )
    result = wrapper.process_pdf(pdf_path)

    assert result.status == "error"
    assert result.error_message is not None
    assert "status=" in result.error_message
    assert "errors=" in result.error_message
    assert expected_fragment in result.error_message


def test_docling_debug_cli_mode_is_explicit_and_not_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = _write_pdf(tmp_path)
    api_attempts = {"count": 0}
    debug_cli_calls = {"count": 0}

    def fake_import_module(module_name: str) -> object:
        api_attempts["count"] += 1
        raise ModuleNotFoundError(module_name)

    def fake_run_debug_cli(self: DoclingWrapper, source_pdf: Path) -> tuple[Path, None]:
        debug_cli_calls["count"] += 1
        output_path = self._markdown_dir / f"{source_pdf.stem}.md"
        output_path.write_text("# debug-cli", encoding="utf-8")
        return output_path, None

    monkeypatch.setattr(
        "scripts.quality.experiments.pdf_benchmark.wrappers.docling_wrapper.importlib.import_module",
        fake_import_module,
    )
    monkeypatch.setattr(DoclingWrapper, "_run_debug_cli", fake_run_debug_cli)

    default_wrapper = DoclingWrapper(
        markdown_dir=tmp_path / "markdown_default",
        device="cpu",
        wrapper_options={},
    )
    default_result = default_wrapper.process_pdf(pdf_path)

    assert default_result.status == "error"
    assert api_attempts["count"] > 0
    assert debug_cli_calls["count"] == 0

    api_attempts_before_debug_mode = api_attempts["count"]
    debug_wrapper = DoclingWrapper(
        markdown_dir=tmp_path / "markdown_debug_cli",
        device="cpu",
        wrapper_options={"mode": "debug_cli", "timeout_seconds": 5},
    )
    debug_result = debug_wrapper.process_pdf(pdf_path)

    assert debug_result.status == "ok"
    assert debug_result.markdown_path is not None
    assert debug_result.markdown_path.read_text(encoding="utf-8") == "# debug-cli"
    assert debug_cli_calls["count"] == 1
    assert api_attempts["count"] == api_attempts_before_debug_mode
