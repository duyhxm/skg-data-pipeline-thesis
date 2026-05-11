"""
MinerU PDF Model Wrapper — Phase 1 Skeleton Implementation

Purpose: Adapter implementing BasePdfModelWrapper for MinerU Vision-Language Model.
Lifecycle: PERMANENT

Scope:
- Wraps MinerU 3.0+ API for multi-backend PDF-to-Markdown conversion
- Supports 4 backends: pipeline (CPU), vlm-transformers, vlm-sglang-engine, vlm-sglang-client
- Configurable parse methods (auto, ocr, txt), language support, formula/table extraction
- Automatic image extraction to disk (images/ subdirectory)
- Memory tracking via MemoryTracker context manager

Phase 1: Skeleton code — all methods defined with complete docstrings/type hints, bodies
= pass or NotImplementedError
Phase 2–4: Implementation logic (client init, orchestration, extraction)
Phase 5: Tests and multi-backend validation

References:
- Design Spec: docs/designs/experiments/mineru-wrapper-design-spec.md
- Base Contract: scripts/quality/experiments/pdf_benchmark/base_wrapper.py
- Memory Tracker: scripts/quality/experiments/pdf_benchmark/memory_tracker.py
- Docling Wrapper (Template): scripts/quality/experiments/pdf_benchmark/wrappers/docling_wrapper.py
"""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
import time
from pathlib import Path

from scripts.quality.experiments.pdf_benchmark.base_wrapper import BasePdfModelWrapper
from scripts.quality.experiments.pdf_benchmark.memory_tracker import MemoryTracker
from scripts.quality.experiments.pdf_benchmark.types import TaskResult

# ============================================================================
# Module Configuration
# ============================================================================

logger = logging.getLogger(__name__)

# ============================================================================
# Exception Classes
# ============================================================================


class MinerUClientInitError(Exception):
    """Raised when MinerU client initialization fails (backend, model load)."""

    pass


class MinerUParseError(Exception):
    """Raised when PDF parsing fails or times out."""

    pass


class MinerUMarkdownExtractionError(Exception):
    """Raised when markdown file not found or unreadable after parsing."""

    pass


class MinerUImageExtractionError(Exception):
    """Raised when image extraction from images/ directory fails."""

    pass


class MinerUConfigurationError(Exception):
    """Raised when wrapper options are invalid (unknown backend, parse method, etc.)."""

    pass


# ============================================================================
# MinerUWrapper — Main Adapter Class
# ============================================================================


class MinerUWrapper(BasePdfModelWrapper):
    """
    MinerU Vision-Language Model adapter for PDF-to-Markdown conversion.

    Implements:
    - Abstract contract from BasePdfModelWrapper
    - Memory tracking for peak RAM/VRAM
    - File-based I/O (temp directory for output)
    - Configurable backend (pipeline, vlm-transformers, vlm-sglang-engine, vlm-sglang-client)
    - Parse method selection (auto, ocr, txt)
    - Automatic image extraction to disk (images/ subdirectory)

    Class-Level Defaults:
    - backend: 'pipeline' (CPU-capable, lightweight)
    - parse_method: 'auto' (auto-detect scanned vs digital)
    - language: 'auto' (auto-detect document language)
    - enable_formula: True (extract formulas as LaTeX)
    - enable_table: True (extract tables as HTML)
    - model_source: 'huggingface' (download models from HuggingFace)
    - device: 'auto' (auto-detect device)
    - timeout_seconds: 600 (10 min, allows sliding window processing)
    """

    # Class-level defaults (Section 9.1 of spec)
    _DEFAULT_BACKEND = "pipeline"
    _DEFAULT_PARSE_METHOD = "auto"
    _DEFAULT_LANGUAGE = "auto"
    _DEFAULT_ENABLE_FORMULA = True
    _DEFAULT_ENABLE_TABLE = True
    _DEFAULT_MODEL_SOURCE = "huggingface"
    _DEFAULT_DEVICE = "auto"
    _DEFAULT_TIMEOUT_SECONDS = 600

    def __init__(
        self,
        markdown_dir: Path,
        device: str,
        wrapper_options: dict[str, object] | None = None,
    ) -> None:
        """
        Initialize MinerU wrapper.

        Args:
            markdown_dir: Output directory for markdown files (and extracted images).
            device: Device hint ('cpu' or 'cuda'); request passed to MinerU client.
            wrapper_options: Dict with optional keys:
                - 'backend': str in {'pipeline', 'vlm-transformers',
                  'vlm-sglang-engine', 'vlm-sglang-client'}
                  (default: 'pipeline')
                - 'parse_method': str in {'auto', 'ocr', 'txt'} (default: 'auto')
                  Note: only 'pipeline' backend supports all three methods
                - 'enable_formula': bool (default: True) - Extract formulas as LaTeX
                - 'enable_table': bool (default: True) - Extract tables as HTML
                - 'language': str code (default: 'auto' for auto-detect)
                  Improves OCR accuracy; supports 109 languages (e.g., 'en', 'ch', 'ja')
                - 'model_source': str in {'huggingface', 'modelscope', 'local'}
                  (default: 'huggingface')
                  Controls where MinerU downloads models from
                - 'timeout_seconds': int (default: 600)
                  Increased for v3.0+ sliding window efficiency

        Raises:
            MinerUConfigurationError: If options are invalid (unknown backend, parse_method, etc.)
        """
        # Store normalized parameters
        self.markdown_dir = Path(markdown_dir)
        self.device = device

        # Parse all options from wrapper_options dict (or use defaults)
        options = wrapper_options or {}

        self.backend = self._parse_backend_option(options.get("backend"))
        self.parse_method = self._parse_parse_method_option(options.get("parse_method"))
        self.language = self._parse_language_option(options.get("language"))
        self.model_source = self._parse_model_source_option(options.get("model_source"))
        self.enable_formula = self._parse_formula_option(options.get("enable_formula"))
        self.enable_table = self._parse_table_option(options.get("enable_table"))
        self.timeout_seconds = self._parse_timeout_option(
            options.get("timeout_seconds")
        )

        # Initialize MinerU client (will raise if invalid)
        self.client = self._initialize_engine(
            self.backend, self.parse_method, self.language, self.model_source
        )

        # Log successful initialization
        logger.info(
            f"MinerUWrapper initialized: backend={self.backend}, device={self.device}, "
            f"markdown_dir={self.markdown_dir}"
        )

    @property
    def model_name(self) -> str:
        """
        Return stable model identifier used in benchmark reports.

        Returns:
            str: Always "mineru"
        """
        return "mineru"

    def _error(
        self, pdf_path: Path, error: Exception, elapsed_seconds: float = 0.0
    ) -> TaskResult:
        """
        Create an error TaskResult for failed PDF processing.

        Responsibility: Helper method to construct consistent error results with all fields
        populated and marked as failed.

        Args:
            pdf_path: Path to the input PDF file (always included in result).
            error: Exception that caused the failure (message extracted).
            elapsed_seconds: Processing time before error (default: 0.0).

        Returns:
            TaskResult: Frozen result with status='error', error_message populated,
                markdown_path=None, peak_ram_mb=None, peak_vram_mb=None.
        """
        return TaskResult(
            path=pdf_path,
            markdown_path=None,
            elapsed_seconds=elapsed_seconds,
            peak_ram_mb=None,
            peak_vram_mb=None,
            status="error",
            error_message=str(error),
        )

    def process_pdf(self, pdf_path: Path) -> TaskResult:
        """
        Main entry point for PDF processing.

        Algorithm (from spec Section 4.3 + Section 7):
        1. Validate PDF file exists
        2. Create temp output directory
        3. Wrap in MemoryTracker context manager
        4. Initialize MinerU client (backend, parse_method, language, model_source)
        5. Invoke MinerU conversion: client.parse(pdf_path, temp_dir)
        6. Wait for completion with timeout
        7. Extract markdown file from temp directory
        8. Write markdown to markdown_dir/{pdf_stem}.md
        9. Calculate elapsed time
        10. Cleanup temp directory
        11. Return TaskResult with populated peak_ram_mb, peak_vram_mb

        Error Paths:
        - File not found → return _error()
        - Client init fail → return _error() with MinerUClientInitError
        - Parse timeout → return _error() with MinerUParseError
        - Markdown extraction fail → return _error() with MinerUMarkdownExtractionError

        Args:
            pdf_path: Path to input PDF file.

        Returns:
            TaskResult: Populated with markdown_path, elapsed_seconds, peak_ram_mb,
                peak_vram_mb, status ('ok' or 'error'), and error_message if applicable.
        """
        pdf_path = Path(pdf_path)
        elapsed_start = time.time()

        # --- Step 1: Validate input PDF ---
        if not pdf_path.exists():
            error_msg = f"PDF file does not exist: {pdf_path}"
            logger.error(error_msg)
            return self._error(pdf_path, FileNotFoundError(error_msg))

        if not pdf_path.is_file():
            error_msg = f"PDF path is not a file: {pdf_path}"
            logger.error(error_msg)
            return self._error(pdf_path, ValueError(error_msg))

        pdf_stem = pdf_path.stem
        logger.info(
            f"Starting MinerU PDF processing: {pdf_path.name} (backend={self.backend})"
        )

        # --- Step 2: Create temp directory ---
        try:
            temp_dir = Path(tempfile.mkdtemp(prefix="mineru_", suffix=f"_{pdf_stem}"))
            logger.debug(f"Temp directory created: {temp_dir}")
        except Exception as e:
            error_msg = f"Failed to create temp directory: {str(e)}"
            logger.error(error_msg)
            return self._error(
                pdf_path, OSError(error_msg), time.time() - elapsed_start
            )

        try:
            # --- Step 3: Wrap in MemoryTracker ---
            with MemoryTracker() as mem_tracker:
                try:
                    # Step 4: Initialize client (already done in __init__, reuse
                    # self.client)
                    # Note: client is already initialized in __init__()

                    # --- Step 5: Parse PDF ---
                    self._parse_pdf(
                        client=self.client,
                        pdf_path=pdf_path,
                        output_dir=temp_dir,
                        timeout_seconds=self.timeout_seconds,
                    )

                    # --- Step 6: Extract markdown ---
                    markdown_path = self._extract_markdown_output(
                        temp_dir=temp_dir,
                        pdf_stem=pdf_stem,
                        output_dir=self.markdown_dir,
                    )

                    # --- Step 7: Extract images (non-fatal) ---
                    try:
                        self._extract_images_output(
                            temp_dir=temp_dir, output_dir=self.markdown_dir
                        )
                    except MinerUImageExtractionError as e:
                        logger.warning(f"Image extraction failed (non-fatal): {str(e)}")
                        # Continue with markdown-only result

                    # --- Step 8: Calculate elapsed time ---
                    elapsed_seconds = time.time() - elapsed_start

                    # --- Step 9: Success result ---
                    result = TaskResult(
                        path=pdf_path,
                        markdown_path=markdown_path,
                        elapsed_seconds=elapsed_seconds,
                        peak_ram_mb=(
                            round(mem_tracker.peak_ram_mb, 2)
                            if mem_tracker.peak_ram_mb
                            else None
                        ),
                        peak_vram_mb=(
                            round(mem_tracker.peak_vram_mb, 2)
                            if mem_tracker.peak_vram_mb
                            else None
                        ),
                        status="ok",
                        error_message=None,
                    )

                    logger.info(
                        f"PDF processing completed: {pdf_path.name} "
                        f"({result.elapsed_seconds:.2f}s, RAM={result.peak_ram_mb}MB, "
                        f"VRAM={result.peak_vram_mb}MB)"
                    )

                    return result

                except MinerUClientInitError as e:
                    logger.error(f"MinerU client initialization failed: {str(e)}")
                    return self._error(pdf_path, e, time.time() - elapsed_start)

                except MinerUParseError as e:
                    logger.error(f"PDF parsing failed: {str(e)}")
                    return self._error(pdf_path, e, time.time() - elapsed_start)

                except MinerUMarkdownExtractionError as e:
                    logger.error(f"Markdown extraction failed: {str(e)}")
                    return self._error(pdf_path, e, time.time() - elapsed_start)

                except Exception as e:
                    # Catch-all for unexpected errors
                    logger.error(
                        f"Unexpected error during PDF processing: {str(e)}",
                        exc_info=True,
                    )
                    return self._error(pdf_path, e, time.time() - elapsed_start)

        finally:
            # --- Step 10: Cleanup temp directory (always, even on error) ---
            try:
                self._cleanup_temp_output(temp_dir)
            except Exception as cleanup_error:
                logger.warning(f"Cleanup failed: {str(cleanup_error)}")
                # Non-fatal — don't propagate

    def _initialize_engine(
        self,
        backend: str,
        parse_method: str,
        language: str,
        model_source: str,
    ) -> object:
        """
        Create and configure MinerU client for the selected backend.

        Responsibility: Initialize MinerU client based on backend configuration.

        Backend Mapping:
        - 'pipeline': CPU-capable backend with pipeline processor
        - 'vlm-transformers': VLM backend using Hugging Face transformers (GPU-optimized)
        - 'vlm-sglang-engine': Optimized VLM backend with vLLM integration
        - 'vlm-sglang-client': Remote client for sglang server (offload inference)

        Configuration passed to client:
        - parse_method: 'auto' / 'ocr' / 'txt' (pipeline backend only)
        - language: OCR language code or 'auto' for auto-detect
        - enable_formula: Include formula recognition
        - enable_table: Include table extraction
        - model_source: 'huggingface' / 'modelscope' / 'local'
        - device: CPU/GPU device hint ('cpu', 'cuda', 'cuda:0', 'mps', 'npu')

        Args:
            backend: Backend name in {'pipeline', 'vlm-transformers', 'vlm-sglang-engine',
                'vlm-sglang-client'}
            parse_method: Parse method in {'auto', 'ocr', 'txt'}
            language: Language code (e.g., 'en', 'ch', 'ja') or 'auto'
            model_source: Model source in {'huggingface', 'modelscope', 'local'}

        Returns:
            object: Initialized MinerU client object.

        Raises:
            MinerUClientInitError: If client initialization or model loading fails.
        """
        logger.info(
            f"Initializing MinerU client — backend={backend}, parse_method={parse_method}, "
            f"language={language}, model_source={model_source}"
        )

        client = None

        try:
            if backend == "pipeline":
                # Pipeline backend: CPU-capable with parse method control
                try:
                    from mineru.core.pipeline import UNIPipe
                except ImportError as e:
                    raise MinerUClientInitError(
                        f"Could not import MinerU backend module: {backend}"
                    ) from e

                try:
                    # Create pipeline client with configuration
                    client = UNIPipe(
                        parse_method=parse_method,
                        language=language,
                        enable_formula=self.enable_formula,
                        enable_table=self.enable_table,
                        model_source=model_source,
                    )
                    logger.info("Created pipeline backend client")
                except Exception as e:
                    raise MinerUClientInitError(
                        f"Failed to create pipeline client: {str(e)}"
                    ) from e

            elif backend == "vlm-transformers":
                # VLM backend using Hugging Face transformers
                try:
                    from mineru.core.vlm import VLMClient
                except ImportError as e:
                    raise MinerUClientInitError(
                        f"Could not import MinerU backend module: {backend}"
                    ) from e

                try:
                    client = VLMClient(
                        device=self.device,
                        enable_formula=self.enable_formula,
                        enable_table=self.enable_table,
                        model_source=model_source,
                    )
                    logger.info("Created vlm-transformers backend client")
                except Exception as e:
                    raise MinerUClientInitError(
                        f"Failed to create vlm-transformers client: {str(e)}"
                    ) from e

            elif backend == "vlm-sglang-engine":
                # VLM backend with sglang optimization
                try:
                    from mineru.core.vlm import SGLangEngine
                except ImportError as e:
                    raise MinerUClientInitError(
                        f"Could not import MinerU backend module: {backend}"
                    ) from e

                try:
                    client = SGLangEngine(
                        device=self.device,
                        enable_formula=self.enable_formula,
                        enable_table=self.enable_table,
                        model_source=model_source,
                    )
                    logger.info("Created vlm-sglang-engine backend client")
                except Exception as e:
                    raise MinerUClientInitError(
                        f"Failed to create vlm-sglang-engine client: {str(e)}"
                    ) from e

            elif backend == "vlm-sglang-client":
                # Remote sglang server client
                try:
                    from mineru.core.vlm import SGLangClient
                except ImportError as e:
                    raise MinerUClientInitError(
                        f"Could not import MinerU backend module: {backend}"
                    ) from e

                try:
                    # Connect to remote sglang server
                    # Default configuration (host/port can be config-driven in future)
                    client = SGLangClient(
                        host="localhost",
                        port=8000,
                        enable_formula=self.enable_formula,
                        enable_table=self.enable_table,
                    )
                    logger.info("Created vlm-sglang-client (remote) connection")
                except Exception as e:
                    raise MinerUClientInitError(
                        f"Failed to create vlm-sglang-client connection: {str(e)}"
                    ) from e

            else:
                # This should not happen due to option parsing, but handle defensively
                raise MinerUClientInitError(
                    f"Unknown backend: {backend}. "
                    "This should have been caught during option parsing."
                )

        except MinerUClientInitError:
            # Already wrapped
            logger.error(f"Failed to initialize MinerU client: {backend}")
            raise
        except Exception as e:
            # Unexpected error
            logger.error(f"Unexpected error during client initialization: {str(e)}")
            raise MinerUClientInitError(
                f"Unexpected error during client initialization: {str(e)}"
            ) from e

        logger.info(f"MinerU client initialized successfully (backend={backend})")
        return client

    def _parse_pdf(
        self,
        client: object,
        pdf_path: Path,
        output_dir: Path,
        timeout_seconds: int,
    ) -> None:
        """
        Invoke MinerU PDF parsing via client API.

        Responsibility: Execute PDF-to-Markdown conversion and wait for completion.

        Algorithm:
        1. Submit PDF to MinerU client: client.parse(pdf_path, output_dir)
        2. Wait for parsing completion with timeout
        3. MinerU writes output files to output_dir:
           - {pdf_stem}.md (Markdown with image references)
           - images/ directory (extracted images, may be absent)
           - {pdf_stem}.json (optional structured data)
        4. Validate that at least markdown file exists
        5. Check for error/incomplete parsing states

        Args:
            client: Initialized MinerU client object.
            pdf_path: Path to input PDF file.
            output_dir: Temporary directory where MinerU writes output files.
            timeout_seconds: Maximum seconds to wait for parsing completion.

        Raises:
            MinerUParseError: If PDF conversion fails, times out, or parsing state is invalid.
        """
        pdf_path = Path(pdf_path)
        output_dir = Path(output_dir)
        pdf_stem = pdf_path.stem

        # Convert paths to strings for MinerU API (cross-platform compatibility)
        pdf_str = str(pdf_path.resolve())
        output_str = str(output_dir.resolve())

        logger.debug(f"Submitting PDF to MinerU client: {pdf_str}")

        try:
            # Invoke MinerU client parse method
            # API pattern: client.parse(pdf_path, output_dir)
            # Blocking call that returns when parsing completes or fails
            client.parse(pdf_str, output_str)
            logger.debug("PDF parsing initiated, waiting for completion")
        except Exception as e:
            logger.error(f"MinerU client parse failed: {str(e)}")
            raise MinerUParseError(f"PDF parsing failed: {str(e)}") from e

        # Wait for parsing completion with timeout (polling for markdown file)
        start_time = time.time()
        md_output = output_dir / f"{pdf_stem}.md"

        while time.time() - start_time < timeout_seconds:
            if md_output.exists():
                logger.debug("PDF parsing completed (markdown found)")
                break
            time.sleep(0.5)  # Brief sleep to avoid tight polling
        else:
            # Timeout reached without finding markdown file
            logger.error(
                f"PDF parsing did not complete within {timeout_seconds} seconds"
            )
            raise MinerUParseError(f"PDF parsing timeout ({timeout_seconds}s exceeded)")

        # Validate output: markdown file must exist and be non-empty
        if not md_output.exists():
            logger.error(f"Markdown file not found after parsing: {md_output}")
            raise MinerUParseError(f"Markdown output not found: {md_output}")

        file_size = md_output.stat().st_size
        if file_size == 0:
            logger.warning(f"Markdown file is empty: {md_output}")
            raise MinerUParseError("Markdown output is empty")

        logger.info(f"PDF parsing succeeded: {md_output} ({file_size} bytes)")

    def _extract_markdown_output(
        self,
        temp_dir: Path,
        pdf_stem: str,
        output_dir: Path,
    ) -> Path:
        """
        Copy markdown file from temp directory to final output location.

        Responsibility: Extract markdown file generated by MinerU and place it in
        the final output directory with standardized naming.

        Algorithm:
        1. List files in temp_dir
        2. Find markdown file: primary pattern {pdf_stem}.md, fallback first .md found
        3. Copy markdown to output_dir / {pdf_stem}.md
        4. Verify output file exists and is readable
        5. Return final output path

        Args:
            temp_dir: Temporary directory containing MinerU output files.
            pdf_stem: PDF filename without extension (used for output naming).
            output_dir: Final output directory for markdown file.

        Returns:
            Path: Path to the final markdown file.

        Raises:
            MinerUMarkdownExtractionError: If markdown file not found or copy fails.
        """
        temp_dir = Path(temp_dir)
        output_dir = Path(output_dir)

        # Primary search: exact stem match
        primary_md = temp_dir / f"{pdf_stem}.md"
        if primary_md.exists():
            source_md = primary_md
            logger.debug(f"Found markdown with exact stem: {source_md}")
        else:
            # Fallback: first .md file found in temp directory
            md_files = list(temp_dir.glob("*.md"))
            if not md_files:
                raise MinerUMarkdownExtractionError(
                    f"No markdown files found in {temp_dir}"
                )
            source_md = md_files[0]
            logger.debug(f"Using fallback markdown: {source_md}")

        # Copy markdown to final output location
        output_md = output_dir / f"{pdf_stem}.md"
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            shutil.copy2(source_md, output_md)  # copy2 preserves metadata
            logger.debug(f"Copied markdown: {source_md} → {output_md}")
        except Exception as e:
            logger.error(f"Failed to copy markdown: {str(e)}")
            raise MinerUMarkdownExtractionError(
                f"Markdown copy failed: {str(e)}"
            ) from e

        # Verify output file exists and is readable
        if not output_md.exists():
            raise MinerUMarkdownExtractionError(
                f"Output markdown does not exist: {output_md}"
            )

        if not output_md.is_file():
            raise MinerUMarkdownExtractionError(
                f"Output markdown is not a file: {output_md}"
            )

        try:
            # Verify file is readable UTF-8
            output_md.read_text(encoding="utf-8")
        except Exception as e:
            raise MinerUMarkdownExtractionError(
                f"Markdown file is not readable: {str(e)}"
            ) from e

        logger.info(f"Markdown extraction completed: {output_md}")
        return output_md

    def _extract_images_output(
        self,
        temp_dir: Path,
        output_dir: Path,
    ) -> None:
        """
        Copy extracted images from images/ subdirectory to final output.

        Responsibility: Extract images generated by MinerU from temporary directory
        and copy to final output (if present). Non-fatal if no images directory exists.

        Algorithm:
        1. Check if temp_dir/images/ exists
        2. If exists, copy all images to output_dir/images/
        3. Log count of images copied
        4. Non-fatal: if no images, silently skip

        Args:
            temp_dir: Temporary directory containing MinerU output.
            output_dir: Final output directory (images will be copied as images/ subdirectory).

        Raises:
            MinerUImageExtractionError: Only if images/ exists but copy operation fails.
                Non-fatal if images/ directory is absent.
        """
        temp_dir = Path(temp_dir)
        output_dir = Path(output_dir)

        images_src = temp_dir / "images"

        # Check if images directory exists (non-fatal if absent)
        if not images_src.exists():
            logger.debug("No images directory found in temp output (not an error)")
            return

        if not images_src.is_dir():
            logger.warning(f"images exists but is not a directory: {images_src}")
            return

        # Copy images directory to final output location
        images_dst = output_dir / "images"

        try:
            # Remove existing images directory to avoid conflicts
            if images_dst.exists():
                shutil.rmtree(images_dst)

            # Copy entire images directory
            shutil.copytree(images_src, images_dst)

            # Count and log
            image_files = list(images_dst.glob("*"))
            logger.info(f"Extracted {len(image_files)} image(s) to {images_dst}")

        except Exception as e:
            logger.error(f"Failed to extract images: {str(e)}")
            raise MinerUImageExtractionError(
                f"Image extraction failed: {str(e)}"
            ) from e

        # Verify images directory was created and populated
        if not images_dst.exists():
            raise MinerUImageExtractionError(
                f"Images directory not created: {images_dst}"
            )

        image_count = len(list(images_dst.glob("*")))
        if image_count == 0:
            logger.warning("Images directory created but empty")

    def _cleanup_temp_output(
        self,
        temp_dir: Path,
    ) -> None:
        """
        Remove temporary directory.

        Responsibility: Clean up temporary directory after extraction and processing.

        Logic:
        - shutil.rmtree(temp_dir, ignore_errors=False)
        - Log errors if cleanup fails (non-fatal failure)

        Args:
            temp_dir: Temporary directory to remove.
        """
        temp_dir = Path(temp_dir)

        try:
            logger.debug(f"Cleaning up temp directory: {temp_dir}")
            shutil.rmtree(temp_dir, ignore_errors=False)
            logger.debug("Temp directory removed successfully")
        except Exception as e:
            logger.warning(f"Failed to clean up temp directory ({temp_dir}): {str(e)}")
            # Non-fatal — log warning but don't raise exception
            # Temp dir will be cleaned by OS eventually or next run

    def _parse_backend_option(
        self,
        value: object,
    ) -> str:
        """
        Validate and normalize backend option.

        Responsibility: Parse and validate the 'backend' configuration option.

        Contract:
        - Input: object (any type, expected str or None)
        - Output: str in {'pipeline', 'vlm-transformers', 'vlm-sglang-engine',
          'vlm-sglang-client'}
        - Default: 'pipeline'
        - Raises: MinerUConfigurationError if invalid (not string or unknown backend)

        Args:
            value: Backend option value (expected str or None for default).

        Returns:
            str: Validated backend name.

        Raises:
            MinerUConfigurationError: If value is not a string or not in allowed set.
        """
        allowed = {
            "pipeline",
            "vlm-transformers",
            "vlm-sglang-engine",
            "vlm-sglang-client",
        }

        if value is None:
            return self._DEFAULT_BACKEND
        if not isinstance(value, str):
            raise MinerUConfigurationError(
                f"Unknown backend. Expected one of: {{pipeline, vlm-transformers, "
                f"vlm-sglang-engine, vlm-sglang-client}}, got: {value}"
            )
        if value not in allowed:
            raise MinerUConfigurationError(
                f"Unknown backend. Expected one of: {{pipeline, vlm-transformers, "
                f"vlm-sglang-engine, vlm-sglang-client}}, got: {value}"
            )
        return value

    def _parse_parse_method_option(
        self,
        value: object,
    ) -> str:
        """
        Validate parse method option.

        Responsibility: Parse and validate the 'parse_method' configuration option.

        Contract:
        - Input: object (any type, expected str or None)
        - Output: str in {'auto', 'ocr', 'txt'}
        - Default: 'auto'
        - Raises: MinerUConfigurationError if invalid

        Note: Only 'pipeline' backend supports all three parse methods.
        Other backends may have restrictions validated elsewhere.

        Args:
            value: Parse method option value (expected str or None for default).

        Returns:
            str: Validated parse method.

        Raises:
            MinerUConfigurationError: If value is not a string or not in allowed set.
        """
        allowed = {"auto", "ocr", "txt"}

        if value is None:
            return self._DEFAULT_PARSE_METHOD
        if not isinstance(value, str):
            raise MinerUConfigurationError(
                f"Unknown parse_method. Expected one of: {{auto, ocr, txt}}, got: {value}"
            )
        if value not in allowed:
            raise MinerUConfigurationError(
                f"Unknown parse_method. Expected one of: {{auto, ocr, txt}}, got: {value}"
            )
        return value

    def _parse_language_option(
        self,
        value: object,
    ) -> str:
        """
        Validate language code option.

        Responsibility: Parse and validate the 'language' configuration option.

        Contract:
        - Input: object (any type, expected str or None)
        - Output: str (language code, e.g., 'en', 'ch', 'ja', 'auto')
        - Default: 'auto' (auto-detect document language)
        - Raises: MinerUConfigurationError if not string

        Supported Languages: 109 languages including but not limited to:
        'en' (English), 'ch' (Chinese), 'ja' (Japanese), 'ar' (Arabic), etc.
        Use 'auto' to enable automatic language detection.

        Args:
            value: Language option value (expected str or None for default).

        Returns:
            str: Validated language code.

        Raises:
            MinerUConfigurationError: If value is not a string.
        """
        if value is None:
            return self._DEFAULT_LANGUAGE
        if not isinstance(value, str):
            raise MinerUConfigurationError(
                f"language option must be a string code or 'auto', got: {value}"
            )
        logger.debug(f"Language option set to: {value}")
        return value

    def _parse_timeout_option(
        self,
        value: object,
    ) -> int:
        """
        Validate timeout value option.

        Responsibility: Parse and validate the 'timeout_seconds' configuration option.

        Contract:
        - Input: object (any type, expected int or None)
        - Output: int (positive seconds)
        - Default: 600 (10 minutes)
        - Raises: MinerUConfigurationError if <= 0 or not integer

        Note: v3.0+ supports sliding window optimization for long documents,
        allowing efficient processing of documents up to thousands of pages.
        Timeout should be increased for very large documents (e.g., 1200s for 500+ pages).

        Args:
            value: Timeout option value (expected int or None for default).

        Returns:
            int: Validated timeout in seconds (always > 0).

        Raises:
            MinerUConfigurationError: If value is not an integer or <= 0.
        """
        if value is None:
            return self._DEFAULT_TIMEOUT_SECONDS

        # Try to convert string to int if needed
        if isinstance(value, str):
            try:
                timeout_int = int(value)
            except ValueError as e:
                raise MinerUConfigurationError(
                    f"timeout_seconds must be a positive integer, got: {value}"
                ) from e
        elif isinstance(value, int):
            timeout_int = value
        else:
            raise MinerUConfigurationError(
                f"timeout_seconds must be a positive integer, got: {value}"
            )

        if timeout_int <= 0:
            raise MinerUConfigurationError(
                f"timeout_seconds must be a positive integer, got: {value}"
            )
        return timeout_int

    def _parse_formula_option(
        self,
        value: object,
    ) -> bool:
        """
        Parse enable_formula flag option.

        Responsibility: Parse and validate the 'enable_formula' configuration option.

        Contract:
        - Input: object (any type, expected bool or None)
        - Output: bool (True to enable formula extraction, False to disable)
        - Default: True (formulas extracted as LaTeX)
        - Raises: MinerUConfigurationError if not boolean

        Args:
            value: Formula flag option value (expected bool or None for default).

        Returns:
            bool: Formula extraction enabled flag.

        Raises:
            MinerUConfigurationError: If value is not a boolean.
        """
        if value is None:
            return self._DEFAULT_ENABLE_FORMULA
        if not isinstance(value, bool):
            raise MinerUConfigurationError(
                f"enable_formula must be a boolean, got: {value}"
            )
        return value

    def _parse_table_option(
        self,
        value: object,
    ) -> bool:
        """
        Parse enable_table flag option.

        Responsibility: Parse and validate the 'enable_table' configuration option.

        Contract:
        - Input: object (any type, expected bool or None)
        - Output: bool (True to enable table extraction, False to disable)
        - Default: True (tables extracted as HTML)
        - Raises: MinerUConfigurationError if not boolean

        Args:
            value: Table flag option value (expected bool or None for default).

        Returns:
            bool: Table extraction enabled flag.

        Raises:
            MinerUConfigurationError: If value is not a boolean.
        """
        if value is None:
            return self._DEFAULT_ENABLE_TABLE
        if not isinstance(value, bool):
            raise MinerUConfigurationError(
                f"enable_table must be a boolean, got: {value}"
            )
        return value

    def _parse_model_source_option(
        self,
        value: object,
    ) -> str:
        """
        Validate model source option.

        Responsibility: Parse and validate the 'model_source' configuration option.

        Contract:
        - Input: object (any type, expected str or None)
        - Output: str in {'huggingface', 'modelscope', 'local'}
        - Default: 'huggingface' (download models from HuggingFace Hub)
        - Raises: MinerUConfigurationError if invalid

        Model Source Descriptions:
        - 'huggingface': Download from Hugging Face Hub (default, recommended for most users)
        - 'modelscope': Download from ModelScope (alternative for cn region, faster mirrors)
        - 'local': Use local models already downloaded (requires pre-placed model files)

        Args:
            value: Model source option value (expected str or None for default).

        Returns:
            str: Validated model source.

        Raises:
            MinerUConfigurationError: If value is not a string or not in allowed set.
        """
        allowed = {"huggingface", "modelscope", "local"}

        if value is None:
            return self._DEFAULT_MODEL_SOURCE
        if not isinstance(value, str):
            raise MinerUConfigurationError(
                f"Unknown model_source. Expected one of: {{huggingface, modelscope, local}}, "
                f"got: {value}"
            )
        if value not in allowed:
            raise MinerUConfigurationError(
                f"Unknown model_source. Expected one of: {{huggingface, modelscope, local}}, "
                f"got: {value}"
            )
        return value

    def _parse_device_option(
        self,
        value: object,
    ) -> str:
        """
        Validate device option.

        Responsibility: Parse and validate the 'device' configuration option.

        Contract:
        - Input: object (any type, expected str or None)
        - Output: str (e.g., 'cpu', 'cuda', 'cuda:0', 'mps', 'npu')
        - Default: 'auto' (auto-detect device)
        - Raises: MinerUConfigurationError if format invalid

        Supported Devices:
        - 'cpu': CPU-only processing (default if CUDA unavailable)
        - 'cuda': CUDA GPU (auto-selects cuda:0 if multiple GPUs)
        - 'cuda:N': Specific GPU device (N = device index: 0, 1, 2, ...)
        - 'mps': Apple Metal Performance Shaders (macOS GPU acceleration)
        - 'npu': Neural Processing Unit (if supported by device)
        - 'auto': Auto-detect best available device

        Args:
            value: Device option value (expected str or None for default).

        Returns:
            str: Validated device specifier.

        Raises:
            MinerUConfigurationError: If device format is invalid or unrecognized.
        """
        if value is None:
            return self._DEFAULT_DEVICE
        if not isinstance(value, str):
            raise MinerUConfigurationError(
                f"device option must be one of: cpu, cuda, cuda:0, cuda:1, ..., mps, npu, auto; "
                f"got: {value}"
            )

        # Validate device format using regex: ^(cpu|cuda(:\d+)?|mps|npu|auto)$
        device_pattern = r"^(cpu|cuda(:\d+)?|mps|npu|auto)$"
        if not re.match(device_pattern, value):
            raise MinerUConfigurationError(
                f"device option must be one of: cpu, cuda, cuda:0, cuda:1, ..., mps, npu, auto; "
                f"got: {value}"
            )
        return value
