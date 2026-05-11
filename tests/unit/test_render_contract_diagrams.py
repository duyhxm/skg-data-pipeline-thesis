"""
Test suite for scripts/quality/render_contract_diagrams.py

Comprehensive tests for D2 diagram rendering pipeline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "quality"))

from render_contract_diagrams import (
    D2RendererConfig,
    D2RenderError,
    check_d2_cli,
    discover_d2_files,
    get_file_size_bytes,
    render_d2_to_svg,
    render_diagram,
    render_diagrams,
    save_manifest,
    svg_to_png_via_d2,
)


@pytest.fixture
def mock_d2_directory(tmp_path: Path) -> Path:
    """Create temporary D2 directory structure with test files."""
    d2_dir = tmp_path / "d2"
    d2_dir.mkdir()

    (d2_dir / "stage-io-topology-erd.d2").write_text(
        "direction: right\nA -> B\n", encoding="utf-8"
    )
    (d2_dir / "stage-io-boundary-handoffs-erd.d2").write_text(
        "direction: down\nX -> Y\n", encoding="utf-8"
    )
    (d2_dir / "stage-io-dependency-erd.d2").write_text(
        "direction: right\nC -> D\n", encoding="utf-8"
    )
    (d2_dir / "base-schema-erd.d2").write_text(
        "direction: right\nE -> F\n", encoding="utf-8"
    )
    (d2_dir / "domain-entity-erd.d2").write_text(
        "direction: right\nG -> H\n", encoding="utf-8"
    )

    return d2_dir


@pytest.fixture
def mock_output_dirs(tmp_path: Path) -> dict[str, Path]:
    """Create temporary output directories for SVG and PNG."""
    svg_dir = tmp_path / "svg"
    png_dir = tmp_path / "png"
    svg_dir.mkdir()
    png_dir.mkdir()
    return {"svg": svg_dir, "png": png_dir}


@pytest.fixture
def project_dirs(
    tmp_path: Path, mock_d2_directory: Path, mock_output_dirs: dict[str, Path]
):
    """Mock project configuration with temporary directories."""
    with (
        patch.object(D2RendererConfig, "PROJECT_ROOT", tmp_path),
        patch.object(D2RendererConfig, "D2_SOURCE_DIR", mock_d2_directory),
        patch.object(D2RendererConfig, "SVG_OUTPUT_DIR", mock_output_dirs["svg"]),
        patch.object(D2RendererConfig, "PNG_OUTPUT_DIR", mock_output_dirs["png"]),
        patch.object(D2RendererConfig, "MANIFEST_PATH", tmp_path / "lock.json"),
    ):
        yield {
            "root": tmp_path,
            "d2": mock_d2_directory,
            "svg": mock_output_dirs["svg"],
            "png": mock_output_dirs["png"],
        }


# ============================================================================
# Test: D2 CLI availability
# ============================================================================


def test_check_d2_cli_available() -> None:
    """Test D2 CLI detection when available."""
    with patch("render_contract_diagrams.subprocess.run") as mock_run:
        mock_run.return_value = Mock(returncode=0)
        assert check_d2_cli() is True


def test_check_d2_cli_not_available() -> None:
    """Test D2 CLI detection when not available."""
    with patch("render_contract_diagrams.subprocess.run") as mock_run:
        mock_run.side_effect = FileNotFoundError()
        assert check_d2_cli() is False


# ============================================================================
# Test: D2 file discovery
# ============================================================================


def test_discover_d2_files_by_scope_stage_io(project_dirs: dict[str, Path]) -> None:
    """Discover all stage-io D2 files by scope pattern."""
    files = discover_d2_files("stage_io")
    assert len(files) == 3
    assert all("stage-io" in f.name for f in files)


def test_discover_d2_files_by_scope_base(project_dirs: dict[str, Path]) -> None:
    """Discover base scope D2 files."""
    files = discover_d2_files("base")
    assert len(files) == 1
    assert files[0].name == "base-schema-erd.d2"


def test_discover_d2_files_by_scope_all(project_dirs: dict[str, Path]) -> None:
    """Discover all D2 files when scope='all'."""
    files = discover_d2_files("all")
    assert len(files) == 5
    assert all(f.suffix == ".d2" for f in files)


def test_discover_d2_files_sorted_order(project_dirs: dict[str, Path]) -> None:
    """Verify discovered files are sorted alphabetically."""
    files = discover_d2_files("all")
    file_names = [f.name for f in files]
    assert file_names == sorted(file_names)


def test_discover_d2_files_missing_directory() -> None:
    """Raise error if D2 source directory doesn't exist."""
    with patch.object(D2RendererConfig, "D2_SOURCE_DIR", Path("/nonexistent")):
        with pytest.raises(D2RenderError, match="D2 source directory not found"):
            discover_d2_files("stage_io")


# ============================================================================
# Test: SVG rendering
# ============================================================================


def test_render_d2_to_svg_success(project_dirs: dict[str, Path]) -> None:
    """Test successful D2 to SVG conversion."""
    d2_file = project_dirs["d2"] / "stage-io-topology-erd.d2"
    svg_file = project_dirs["svg"] / "stage-io-topology-erd.svg"

    with patch("render_contract_diagrams.subprocess.run") as mock_run:
        mock_run.return_value = Mock(returncode=0, stderr="")
        success, error_msg, render_time = render_d2_to_svg(d2_file, svg_file)

        assert success is True
        assert error_msg == ""
        assert render_time > 0


def test_render_d2_to_svg_with_error(project_dirs: dict[str, Path]) -> None:
    """Test D2 rendering with syntax error."""
    d2_file = project_dirs["d2"] / "stage-io-topology-erd.d2"
    svg_file = project_dirs["svg"] / "stage-io-topology-erd.svg"

    with patch("render_contract_diagrams.subprocess.run") as mock_run:
        mock_run.return_value = Mock(returncode=1, stderr="Parse error")
        success, error_msg, render_time = render_d2_to_svg(d2_file, svg_file)

        assert success is False
        assert "Parse error" in error_msg


# ============================================================================
# Test: PNG rendering
# ============================================================================


def test_svg_to_png_via_d2_success(project_dirs: dict[str, Path]) -> None:
    """Test PNG rendering via D2 CLI."""
    d2_file = project_dirs["d2"] / "stage-io-topology-erd.d2"
    svg_file = project_dirs["svg"] / "stage-io-topology-erd.svg"
    png_file = project_dirs["png"] / "stage-io-topology-erd.png"

    with patch("render_contract_diagrams.subprocess.run") as mock_run:
        mock_run.return_value = Mock(returncode=0, stderr="")
        success, error_msg, render_time = svg_to_png_via_d2(d2_file, svg_file, png_file)

        assert success is True
        assert render_time > 0


def test_svg_to_png_via_d2_failure(project_dirs: dict[str, Path]) -> None:
    """Test PNG rendering failure via D2 CLI."""
    d2_file = project_dirs["d2"] / "stage-io-topology-erd.d2"
    svg_file = project_dirs["svg"] / "stage-io-topology-erd.svg"
    png_file = project_dirs["png"] / "stage-io-topology-erd.png"

    with patch("render_contract_diagrams.subprocess.run") as mock_run:
        mock_run.return_value = Mock(returncode=1, stderr="PNG format unsupported")
        success, error_msg, render_time = svg_to_png_via_d2(d2_file, svg_file, png_file)

        assert success is False
        assert "PNG format" in error_msg


# ============================================================================
# Test: File size
# ============================================================================


def test_get_file_size_bytes_existing_file(tmp_path: Path) -> None:
    """Get file size of existing file."""
    test_file = tmp_path / "test.txt"
    test_file.write_text("hello world", encoding="utf-8")
    size = get_file_size_bytes(test_file)
    assert size == 11


def test_get_file_size_bytes_nonexistent_file(tmp_path: Path) -> None:
    """Get file size returns 0 for nonexistent file."""
    size = get_file_size_bytes(tmp_path / "nonexistent.txt")
    assert size == 0


# ============================================================================
# Test: Diagram rendering (full)
# ============================================================================


def test_render_diagram_success(project_dirs: dict[str, Path]) -> None:
    """Test complete diagram rendering workflow."""
    d2_file = project_dirs["d2"] / "stage-io-topology-erd.d2"
    svg_file = project_dirs["svg"] / "stage-io-topology-erd.svg"
    png_file = project_dirs["png"] / "stage-io-topology-erd.png"

    svg_file.write_text("<svg>test</svg>", encoding="utf-8")
    png_file.write_bytes(b"PNG_DATA_FAKE")

    with patch("render_contract_diagrams.subprocess.run") as mock_run:
        mock_run.return_value = Mock(returncode=0, stderr="")
        result = render_diagram(d2_file, output_format="both")

        assert result["status"] == "success"
        assert result["name"] == "stage-io-topology-erd"
        assert "svg" in result["outputs"]
        assert "png" in result["outputs"]
        assert result["size_bytes"]["svg"] > 0
        assert result["size_bytes"]["png"] > 0


def test_render_diagram_svg_only(project_dirs: dict[str, Path]) -> None:
    """Test diagram rendering with SVG format only."""
    d2_file = project_dirs["d2"] / "stage-io-topology-erd.d2"
    svg_file = project_dirs["svg"] / "stage-io-topology-erd.svg"
    svg_file.write_text("<svg>test</svg>", encoding="utf-8")

    with patch("render_contract_diagrams.subprocess.run") as mock_run:
        mock_run.return_value = Mock(returncode=0, stderr="")
        result = render_diagram(d2_file, output_format="svg")

        assert result["status"] == "success"
        assert "svg" in result["outputs"]
        assert "png" not in result["outputs"]


def test_render_diagram_with_error(project_dirs: dict[str, Path]) -> None:
    """Test diagram rendering with error."""
    d2_file = project_dirs["d2"] / "stage-io-topology-erd.d2"

    with patch("render_contract_diagrams.subprocess.run") as mock_run:
        mock_run.return_value = Mock(returncode=1, stderr="Syntax error")
        result = render_diagram(d2_file, output_format="both")

        assert result["status"] == "failed"
        assert "errors" in result


# ============================================================================
# Test: Manifest generation
# ============================================================================


def test_render_diagrams_creates_manifest(project_dirs: dict[str, Path]) -> None:
    """Test manifest creation with correct structure."""
    svg_file = project_dirs["svg"] / "stage-io-topology-erd.svg"
    png_file = project_dirs["png"] / "stage-io-topology-erd.png"
    svg_file.write_text("<svg>test</svg>", encoding="utf-8")
    png_file.write_bytes(b"PNG_DATA_FAKE")

    with (
        patch("render_contract_diagrams.subprocess.run") as mock_run,
        patch("render_contract_diagrams.check_d2_cli", return_value=True),
    ):
        mock_run.return_value = Mock(returncode=0, stderr="")
        manifest = render_diagrams(scope="stage_io", verbose=False)

        assert "timestamp" in manifest
        assert "scope" in manifest
        assert manifest["scope"] == "stage_io"
        assert "diagrams" in manifest
        assert "summary" in manifest


def test_render_diagrams_timestamp_iso8601(project_dirs: dict[str, Path]) -> None:
    """Test manifest timestamp is ISO8601 format."""
    svg_file = project_dirs["svg"] / "stage-io-topology-erd.svg"
    png_file = project_dirs["png"] / "stage-io-topology-erd.png"
    svg_file.write_text("<svg>test</svg>", encoding="utf-8")
    png_file.write_bytes(b"PNG_DATA_FAKE")

    with (
        patch("render_contract_diagrams.subprocess.run") as mock_run,
        patch("render_contract_diagrams.check_d2_cli", return_value=True),
    ):
        mock_run.return_value = Mock(returncode=0, stderr="")
        manifest = render_diagrams(scope="stage_io", verbose=False)

        timestamp = manifest["timestamp"]
        assert timestamp.endswith("Z")
        assert "T" in timestamp


def test_save_manifest(project_dirs: dict[str, Path]) -> None:
    """Test save_manifest creates file with correct structure."""
    manifest = {
        "timestamp": "2026-04-14T10:00:00Z",
        "scope": "stage_io",
        "diagrams": [{"name": "test-diagram", "status": "success"}],
        "summary": {"total": 1, "rendered": 1, "failed": 0},
    }

    save_manifest(manifest)
    manifest_path = D2RendererConfig.MANIFEST_PATH

    assert manifest_path.exists()
    with open(manifest_path, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["scope"] == "stage_io"


# ============================================================================
# Test: Error handling
# ============================================================================


def test_render_diagrams_invalid_scope() -> None:
    """Test invalid scope raises ValueError."""
    with patch("render_contract_diagrams.check_d2_cli", return_value=True):
        with pytest.raises(ValueError, match="Invalid scope"):
            render_diagrams(scope="invalid_scope", verbose=False)


def test_render_diagrams_invalid_format() -> None:
    """Test invalid format raises ValueError."""
    with patch("render_contract_diagrams.check_d2_cli", return_value=True):
        with pytest.raises(ValueError, match="Invalid format"):
            render_diagrams(scope="stage_io", output_format="gif", verbose=False)


def test_render_diagrams_d2_cli_not_available() -> None:
    """Test error when D2 CLI is not available."""
    with patch("render_contract_diagrams.check_d2_cli", return_value=False):
        with pytest.raises(D2RenderError, match="D2 CLI not found"):
            render_diagrams(scope="stage_io", verbose=False)
