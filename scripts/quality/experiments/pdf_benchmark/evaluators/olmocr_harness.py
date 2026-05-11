"""
Packet P4: Benchmark Runner Upgrade — Official Harness Integration

Simple subprocess execution: validate installation, validate bench_data structure,
run harness, capture text output, save results.

Lifecycle: PERMANENT
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class HarnessValidationResult:
    """Result of harness structure validation."""

    is_valid: bool
    errors: list[str]
    warnings: list[str]


class HarnessNotFoundError(RuntimeError):
    """Raised when olmocr.bench.benchmark is not installed."""

    pass


class HarnessValidationError(RuntimeError):
    """Raised when bench_data structure is invalid."""

    pass


class HarnessExecutionError(RuntimeError):
    """Raised when harness execution fails."""

    pass


def validate_harness_installation() -> bool:
    """
    Check if olmocr.bench.benchmark is installed and runnable.

    Returns:
        True if harness is available

    Raises:
        HarnessNotFoundError if harness cannot be found
    """
    try:
        result = subprocess.run(
            ["python", "-m", "olmocr.bench.benchmark", "--help"],  # noqa: S603, S607
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            logger.info("Harness validation: OK")
            return True
        else:
            raise HarnessNotFoundError(f"Harness command failed: {result.stderr}")
    except FileNotFoundError as e:
        raise HarnessNotFoundError(
            "olmocr.bench.benchmark not found. " "Install with: pip install olmocr"
        ) from e
    except subprocess.TimeoutExpired as e:
        raise HarnessNotFoundError("Harness validation timed out") from e


def validate_bench_data_structure(bench_data_dir: Path) -> HarnessValidationResult:
    """
    Pre-flight validation of bench_data directory structure.

    Expected structure:
    bench_data/
    ├── pdfs/
    │   ├── split1/
    │   │   └── *.pdf
    │   └── split2/
    │       └── *.pdf
    ├── split1.jsonl
    ├── split2.jsonl
    └── split1/
        └── *.md (candidate output)

    Args:
        bench_data_dir: Path to bench_data directory

    Returns:
        HarnessValidationResult with validation status
    """
    errors = []
    warnings = []

    if not bench_data_dir.exists():
        errors.append(f"bench_data directory does not exist: {bench_data_dir}")
        return HarnessValidationResult(is_valid=False, errors=errors, warnings=warnings)

    # Check pdfs/ directory
    pdfs_dir = bench_data_dir / "pdfs"
    if not pdfs_dir.exists():
        errors.append("Missing pdfs/ directory")
    else:
        pdf_files = list(pdfs_dir.rglob("*.pdf"))
        if not pdf_files:
            errors.append("pdfs/ directory exists but contains no PDF files")
        else:
            logger.info(f"Found {len(pdf_files)} PDF files")

    # Check JSONL files
    jsonl_files = list(bench_data_dir.glob("*.jsonl"))
    if not jsonl_files:
        errors.append("No JSONL test files found in bench_data/")
    else:
        logger.info(
            f"Found {len(jsonl_files)} JSONL files: {[f.name for f in jsonl_files]}"
        )

    # Check for at least one candidate directory with markdown
    markdown_dirs = [
        d for d in bench_data_dir.iterdir() if d.is_dir() and d.name not in ("pdfs",)
    ]
    markdown_found = False
    for md_dir in markdown_dirs:
        md_files = list(md_dir.glob("*.md"))
        if md_files:
            markdown_found = True
            logger.info(f"Candidate {md_dir.name}: {len(md_files)} markdown files")

    if not markdown_found:
        errors.append("No markdown output files found in candidate directories")

    is_valid = len(errors) == 0
    return HarnessValidationResult(
        is_valid=is_valid,
        errors=errors,
        warnings=warnings,
    )


def execute_harness(
    bench_data_dir: Path,
    timeout_seconds: int = 3600,
) -> str:
    """
    Execute official olmocr.bench.benchmark harness and return text output.

    Command:
        python -m olmocr.bench.benchmark --dir {bench_data_dir}

    Args:
        bench_data_dir: Path to bench_data directory
        timeout_seconds: Timeout for harness execution (default 1 hour)

    Returns:
        Raw stdout from harness as text

    Raises:
        HarnessExecutionError if harness fails
    """
    logger.info(f"Executing harness on: {bench_data_dir}")

    cmd = [
        "python",
        "-m",
        "olmocr.bench.benchmark",
        "--dir",
        str(bench_data_dir),
    ]

    try:
        result = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as e:
        raise HarnessExecutionError(
            f"Harness timed out after {timeout_seconds}s"
        ) from e
    except Exception as e:
        raise HarnessExecutionError(f"Harness execution failed: {e}") from e

    if result.returncode != 0:
        logger.error(f"Harness stderr: {result.stderr}")
        raise HarnessExecutionError(
            f"Harness failed with exit code {result.returncode}: {result.stderr}"
        )

    logger.info("Harness execution successful")
    return result.stdout


def save_harness_results(output: str, results_file: Path) -> None:
    """
    Save harness text output to file.

    Args:
        output: Raw text output from harness
        results_file: Path to save results to

    Raises:
        IOError if file write fails
    """
    try:
        results_file.parent.mkdir(parents=True, exist_ok=True)
        results_file.write_text(output)
        logger.info(f"Saved harness results to {results_file}")
    except Exception as e:
        raise HarnessExecutionError(
            f"Failed to save harness results to {results_file}: {e}"
        ) from e


def run_olmocr_evaluation(
    markdown_dir: Path,
    pdf_dir: Path,
    profile: str,
    model: str,
    output_dir: Path,
) -> dict:
    """
    Run olmOCR-Bench evaluation on model outputs.

    Validates harness, executes harness, and saves results.

    Args:
        markdown_dir: Directory containing model outputs (*.md files)
        pdf_dir: Directory containing PDFs
        profile: Profile name (for logging)
        model: Model name (for logging)
        output_dir: Directory to save results

    Returns:
        Dict with evaluation status and result file path

    Raises:
        HarnessNotFoundError: If harness not installed
        HarnessValidationError: If validation fails
        HarnessExecutionError: If execution fails
    """
    # Validate harness is installed
    validate_harness_installation()

    # Validate bench_data structure (markdown_dir is parent of both pdfs and model dirs)
    bench_data_dir = markdown_dir.parent
    validation = validate_bench_data_structure(bench_data_dir)

    if not validation.is_valid:
        raise HarnessValidationError(
            f"bench_data validation failed: {validation.errors}"
        )

    # Execute harness
    result_text = execute_harness(bench_data_dir)

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / f"{model}_{profile}_results.txt"
    save_harness_results(result_text, results_file)

    return {
        "status": "success",
        "model": model,
        "profile": profile,
        "results_file": str(results_file),
        "output": result_text[:500],  # First 500 chars as preview
    }
