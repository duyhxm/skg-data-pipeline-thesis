"""
Purpose: Docling wrapper adapter for benchmark orchestration.
Lifecycle: PERMANENT
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
from importlib import metadata as importlib_metadata
from pathlib import Path
from time import perf_counter

from scripts.quality.experiments.pdf_benchmark.base_wrapper import BasePdfModelWrapper
from scripts.quality.experiments.pdf_benchmark.memory_tracker import MemoryTracker
from scripts.quality.experiments.pdf_benchmark.types import TaskResult


class DoclingWrapper(BasePdfModelWrapper):
    _API_MODE = "api"
    _DEBUG_CLI_MODE = "debug_cli"
    _API_CONVERTER_SYMBOL = "docling.document_converter.DocumentConverter"

    def __init__(
        self,
        markdown_dir: Path,
        device: str,
        wrapper_options: dict[str, object] | None = None,
    ) -> None:
        del device

        self._markdown_dir = markdown_dir
        self._wrapper_options = wrapper_options or {}
        self._mode = self._parse_mode_option(self._wrapper_options.get("mode"))
        self._llm_enabled = self._parse_llm_option(
            self._wrapper_options.get("llm_enabled")
        )
        self._timeout_seconds = self._parse_timeout_option(
            self._wrapper_options.get("timeout_seconds")
        )
        self._markdown_dir.mkdir(parents=True, exist_ok=True)

    @property
    def model_name(self) -> str:
        return "docling"

    def process_pdf(self, pdf_path: Path) -> TaskResult:
        started = perf_counter()
        try:
            if not pdf_path.exists() or not pdf_path.is_file():
                return self._error(started, pdf_path, f"PDF file not found: {pdf_path}")

            # Track memory during conversion
            with MemoryTracker() as mem_tracker:
                if self._mode == self._DEBUG_CLI_MODE:
                    markdown_path, conversion_error = self._run_debug_cli(pdf_path)
                else:
                    markdown_path, conversion_error = self._convert_with_docling_api(
                        pdf_path
                    )

            if markdown_path is None:
                details = f" Details: {conversion_error}" if conversion_error else ""
                return self._error(
                    started,
                    pdf_path,
                    f"{self.model_name} conversion failed in mode={self._mode}.{details}",
                )

            return TaskResult(
                path=pdf_path,
                markdown_path=markdown_path,
                elapsed_seconds=perf_counter() - started,
                peak_ram_mb=round(mem_tracker.peak_ram_mb, 2),
                peak_vram_mb=round(mem_tracker.peak_vram_mb, 2)
                if mem_tracker.peak_vram_mb is not None
                else None,
                status="ok",
                error_message=None,
            )
        except Exception as exc:
            return self._error(
                started,
                pdf_path,
                f"Unexpected wrapper failure for {self.model_name}: {exc}",
            )

    def _parse_mode_option(self, value: object) -> str:
        if value is None:
            return self._API_MODE
        if not isinstance(value, str):
            raise ValueError("docling.mode must be a string: api or debug_cli")

        normalized = value.strip().lower()
        if normalized not in {self._API_MODE, self._DEBUG_CLI_MODE}:
            raise ValueError(
                "docling.mode must be one of: api, debug_cli. " f"Received: {value!r}"
            )
        return normalized

    def _parse_llm_option(self, value: object) -> bool:
        if value is None:
            return False
        if isinstance(value, bool):
            return value
        raise ValueError("docling.llm_enabled must be a boolean")

    def _parse_timeout_option(self, value: object) -> int:
        if value is None:
            return 120
        if type(value) is bool or not isinstance(value, int) or value <= 0:
            raise ValueError("docling.timeout_seconds must be a positive integer")
        return value

    def _convert_with_docling_api(
        self, pdf_path: Path
    ) -> tuple[Path | None, str | None]:
        converter, load_errors = self._load_docling_converter()
        if converter is None:
            return None, self._build_api_load_error(load_errors)

        conversion_status, status_load_error = self._load_conversion_status()
        if conversion_status is None:
            enriched_errors = list(load_errors)
            if status_load_error:
                enriched_errors.append(status_load_error)
            return None, self._build_api_load_error(enriched_errors)

        try:
            conversion_result = self._invoke_converter(converter, pdf_path)
        except Exception as exc:
            return (
                None,
                "Docling API conversion failed using "
                f"{self._API_CONVERTER_SYMBOL}: {exc}",
            )

        conversion_state = getattr(conversion_result, "status", None)
        conversion_errors = getattr(conversion_result, "errors", None)
        if conversion_state in {
            conversion_status.FAILURE,
            conversion_status.SKIPPED,
        }:
            error_details = self._format_conversion_errors(conversion_errors)
            return (
                None,
                f"Docling conversion failed with status={conversion_state}. {error_details}",
            )

        if conversion_state not in {
            conversion_status.SUCCESS,
            conversion_status.PARTIAL_SUCCESS,
        }:
            error_details = self._format_conversion_errors(conversion_errors)
            return (
                None,
                f"Docling conversion returned unexpected status={conversion_state}. {error_details}",
            )

        markdown_text, markdown_error = self._extract_markdown_text(conversion_result)
        if markdown_text is None:
            return (
                None,
                "Docling conversion succeeded but markdown extraction failed. "
                f"Details: {markdown_error}",
            )

        output_path = self._markdown_dir / f"{pdf_path.stem}.md"
        try:
            output_path.write_text(markdown_text, encoding="utf-8")
        except (PermissionError, OSError) as exc:
            return (
                None,
                f"Cannot write markdown output to {output_path}: {type(exc).__name__}: {exc}",
            )
        return output_path, None

    def _load_conversion_status(self) -> tuple[object | None, str | None]:
        symbol_name = "docling.datamodel.base_models.ConversionStatus"
        try:
            module = importlib.import_module("docling.datamodel.base_models")
        except Exception as exc:
            return None, f"{symbol_name} import failed: {exc}"

        status_enum = getattr(module, "ConversionStatus", None)
        if status_enum is None:
            return None, f"{symbol_name} not found"

        return status_enum, None

    def _load_docling_converter(self) -> tuple[object | None, list[str]]:
        symbol_name = self._API_CONVERTER_SYMBOL
        module_name, class_name = symbol_name.rsplit(".", 1)

        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            return None, [f"{symbol_name} import failed: {exc}"]

        converter_factory = getattr(module, class_name, None)
        if converter_factory is None:
            return None, [f"{symbol_name} not found"]

        converter, init_error = self._instantiate_converter(
            converter_factory,
            symbol_name,
        )
        if converter is not None:
            return converter, []

        return None, [init_error] if init_error else [f"{symbol_name} init failed"]

    def _instantiate_converter(
        self,
        converter_factory: object,
        symbol_name: str,
    ) -> tuple[object | None, str | None]:
        if not callable(converter_factory):
            return None, f"{symbol_name} exists but is not callable"

        if self._llm_enabled:
            return (
                None,
                "docling.llm_enabled=true is currently unsupported in API mode for "
                "this adapter. Use mode=debug_cli for manual LLM CLI experiments, "
                "or set llm_enabled=false.",
            )

        try:
            return converter_factory(), None
        except TypeError as exc:
            return (
                None,
                f"{symbol_name} signature mismatch for default constructor: {exc}",
            )
        except Exception as exc:
            return (
                None,
                f"{symbol_name} constructor failed for default args: {exc}",
            )

    def _invoke_converter(self, converter: object, pdf_path: Path) -> object:
        convert_method = getattr(converter, "convert", None)
        if convert_method is None or not callable(convert_method):
            raise RuntimeError("Docling converter does not expose callable convert()")

        return convert_method(str(pdf_path), raises_on_error=False)

    def _extract_markdown_text(
        self, conversion_result: object
    ) -> tuple[str | None, str | None]:
        document = getattr(conversion_result, "document", None)
        if document is None:
            return None, "ConversionResult.document is missing."

        export_to_markdown = getattr(document, "export_to_markdown", None)
        if export_to_markdown is None or not callable(export_to_markdown):
            return (
                None,
                "ConversionResult.document.export_to_markdown() is unavailable.",
            )

        try:
            markdown_text = export_to_markdown()
        except Exception as exc:
            return (
                None,
                "ConversionResult.document.export_to_markdown() failed: " f"{exc}",
            )

        if not isinstance(markdown_text, str) or not markdown_text.strip():
            return (
                None,
                "ConversionResult.document.export_to_markdown() returned empty markdown.",
            )

        return markdown_text, None

    def _run_debug_cli(self, pdf_path: Path) -> tuple[Path | None, str | None]:
        cli_name = shutil.which("docling")
        if cli_name is None:
            return (
                None,
                "debug_cli mode requested, but docling CLI was not found on PATH.",
            )

        command = [
            cli_name,
            "convert",
            str(pdf_path),
            "--to",
            "markdown",
            "--output",
            str(self._markdown_dir),
        ]

        try:
            completed = subprocess.run(  # noqa: S603
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return (
                None,
                "Docling CLI debug conversion timed out after "
                f"{self._timeout_seconds} seconds.",
            )

        if completed.returncode != 0:
            stderr_text = (completed.stderr or "").strip()
            stdout_text = (completed.stdout or "").strip()
            return (
                None,
                stderr_text or stdout_text or f"exit code {completed.returncode}",
            )

        markdown_path = self._locate_markdown(pdf_path)
        if markdown_path is None:
            return (
                None,
                "Docling CLI debug mode completed but no markdown output was found.",
            )

        return markdown_path, None

    def _locate_markdown(self, pdf_path: Path) -> Path | None:
        """Locate markdown output from docling CLI conversion.
        
        First tries direct naming convention, then fallback recursive search.
        Returns first match or None if not found.
        """
        expected_name = f"{pdf_path.stem}.md"
        direct_path = self._markdown_dir / expected_name
        if direct_path.exists():
            return direct_path

        # Fallback: search recursively for output
        matches = sorted(self._markdown_dir.rglob(expected_name))
        if matches:
            # Log warning since output wasn't at expected location
            import warnings
            warnings.warn(
                f"Markdown output not at expected path {direct_path}. "
                f"Found at {matches[0]}. This may indicate a docling CLI "
                f"output naming change."
            )
            return matches[0]
        return None

    def _build_api_load_error(self, load_errors: list[str]) -> str:
        version_hint = self._docling_version_hint()
        attempts = (
            " | ".join(load_errors) if load_errors else "No import attempts recorded."
        )
        return (
            "Docling Python API is unavailable or incompatible. "
            f"Expected symbol: {self._API_CONVERTER_SYMBOL}. "
            f"Installed docling version hint: {version_hint}. "
            "Install or align package version with `uv add docling`, then verify API "
            "compatibility for the expected symbol. "
            f"Attempt details: {attempts}"
        )

    def _docling_version_hint(self) -> str:
        try:
            return importlib_metadata.version("docling")
        except importlib_metadata.PackageNotFoundError:
            return "not installed"
        except Exception as exc:
            return f"unknown ({exc})"

    def _format_conversion_errors(self, errors: object) -> str:
        """Format conversion errors list into human-readable string."""
        if not errors:
            return "No error details available."
        
        if not isinstance(errors, (list, tuple)):
            return f"Errors: {errors}"
        
        error_messages = []
        for error in errors:
            if hasattr(error, "error_message"):
                error_messages.append(str(error.error_message))
            else:
                error_messages.append(str(error))
        
        return "Errors: " + " | ".join(error_messages) if error_messages else "No error details."

    def _error(self, started: float, pdf_path: Path, message: str) -> TaskResult:
        return TaskResult(
            path=pdf_path,
            markdown_path=None,
            elapsed_seconds=perf_counter() - started,
            peak_ram_mb=None,
            peak_vram_mb=None,
            status="error",
            error_message=message,
        )
