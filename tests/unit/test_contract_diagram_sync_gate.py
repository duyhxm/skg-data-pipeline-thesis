"""
Test suite for scripts/quality/check_contract_diagram_sync.py

Tests for schema fingerprinting, diagram artifact verification, and sync gate logic.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "quality"))

from check_contract_diagram_sync import (
    ContractDiagramSyncConfig,
    ContractDiagramSyncError,
    check_diagram_artifacts,
    compute_schema_fingerprint,
    load_manifest,
    main,
    save_fingerprint_to_manifest,
)


@pytest.fixture
def mock_schemas(tmp_path: Path) -> Path:
    """Create temporary schema directory with test schemas."""
    schema_dir = tmp_path / "schemas" / "stage_io"
    schema_dir.mkdir(parents=True)

    active_dir = schema_dir / "active" / "ingest"
    active_dir.mkdir(parents=True)

    (active_dir / "ingest.output.v2.schema.json").write_text(
        json.dumps(
            {
                "type": "object",
                "properties": {
                    "paper_id": {"type": "string"},
                    "title": {"type": "string"},
                },
            }
        ),
        encoding="utf-8",
    )

    common_dir = schema_dir / "common"
    common_dir.mkdir(parents=True)

    (common_dir / "error.common.v1.schema.json").write_text(
        json.dumps(
            {"type": "object", "properties": {"error_code": {"type": "string"}}}
        ),
        encoding="utf-8",
    )

    return schema_dir


@pytest.fixture
def mock_diagrams(tmp_path: Path) -> dict[str, Path]:
    """Create temporary diagram structure with D2, SVG, PNG."""
    d2_dir = tmp_path / "d2"
    svg_dir = tmp_path / "svg"
    png_dir = tmp_path / "png"

    for d in [d2_dir, svg_dir, png_dir]:
        d.mkdir(parents=True)

    (d2_dir / "stage-io-topology-erd.d2").write_text("# D2\nA -> B", encoding="utf-8")
    (d2_dir / "stage-io-boundary-handoffs-erd.d2").write_text(
        "# D2\nC -> D", encoding="utf-8"
    )
    (svg_dir / "stage-io-topology-erd.svg").write_text("<svg></svg>", encoding="utf-8")
    (svg_dir / "stage-io-boundary-handoffs-erd.svg").write_text(
        "<svg></svg>", encoding="utf-8"
    )
    (png_dir / "stage-io-topology-erd.png").write_bytes(b"PNG_DATA_FAKE_1")
    (png_dir / "stage-io-boundary-handoffs-erd.png").write_bytes(b"PNG_DATA_FAKE_2")

    return {"d2": d2_dir, "svg": svg_dir, "png": png_dir}


@pytest.fixture
def project_config(tmp_path: Path, mock_schemas: Path, mock_diagrams: dict[str, Path]):
    """Mock project configuration with test resources."""
    with (
        patch.object(ContractDiagramSyncConfig, "PROJECT_ROOT", tmp_path),
        patch.object(ContractDiagramSyncConfig, "SCHEMA_ROOT", tmp_path / "schemas"),
        patch.object(ContractDiagramSyncConfig, "D2_SOURCE_DIR", mock_diagrams["d2"]),
        patch.object(ContractDiagramSyncConfig, "SVG_OUTPUT_DIR", mock_diagrams["svg"]),
        patch.object(ContractDiagramSyncConfig, "PNG_OUTPUT_DIR", mock_diagrams["png"]),
        patch.object(
            ContractDiagramSyncConfig, "MANIFEST_PATH", tmp_path / "lock.json"
        ),
    ):
        yield {
            "root": tmp_path,
            "diagrams": mock_diagrams,
            "schemas": mock_schemas,
        }


# ============================================================================
# Test: Schema fingerprinting
# ============================================================================


def test_compute_schema_fingerprint_deterministic(
    project_config: dict[str, Path],
) -> None:
    """Fingerprint is deterministic (same content = same hash)."""
    fp1 = compute_schema_fingerprint(scope="stage_io")
    fp2 = compute_schema_fingerprint(scope="stage_io")

    assert fp1 == fp2
    assert len(fp1) == 64  # SHA256 hex


def test_compute_schema_fingerprint_differs_on_content_change(
    project_config: dict[str, Path],
) -> None:
    """Fingerprint changes when schema content changes."""
    fp_before = compute_schema_fingerprint(scope="stage_io")

    # Modify one schema file
    schema_file = (
        project_config["schemas"] / "active" / "ingest" / "ingest.output.v2.schema.json"
    )
    schema_file.write_text(
        json.dumps(
            {
                "type": "object",
                "properties": {
                    "paper_id": {"type": "string"},
                    "title": {"type": "string"},
                    "abstract": {"type": "string"},  # New field
                },
            }
        ),
        encoding="utf-8",
    )

    fp_after = compute_schema_fingerprint(scope="stage_io")
    assert fp_before != fp_after


def test_compute_schema_fingerprint_normalized_json(
    project_config: dict[str, Path],
) -> None:
    """Fingerprint is stable regardless of JSON formatting."""
    schema_dir = project_config["schemas"] / "active" / "test"
    schema_dir.mkdir(parents=True, exist_ok=True)

    (schema_dir / "test.v1.schema.json").write_text(
        '{"type":"object","properties":{"id":{"type":"string"}}}',
        encoding="utf-8",
    )
    fp1 = compute_schema_fingerprint(scope="stage_io")

    (schema_dir / "test.v1.schema.json").write_text(
        json.dumps(
            {"type": "object", "properties": {"id": {"type": "string"}}}, indent=2
        ),
        encoding="utf-8",
    )
    fp2 = compute_schema_fingerprint(scope="stage_io")

    assert fp1 == fp2


def test_compute_schema_fingerprint_missing_directory() -> None:
    """Raise error if schema directory doesn't exist."""
    with patch.object(ContractDiagramSyncConfig, "SCHEMA_ROOT", Path("/nonexistent")):
        with pytest.raises(
            ContractDiagramSyncError, match="Schema directory not found"
        ):
            compute_schema_fingerprint(scope="stage_io")


def test_compute_schema_fingerprint_invalid_json(
    project_config: dict[str, Path],
) -> None:
    """Raise error if schema file contains invalid JSON."""
    schema_file = (
        project_config["schemas"] / "active" / "ingest" / "ingest.output.v2.schema.json"
    )
    schema_file.write_text("{ invalid json }", encoding="utf-8")

    with pytest.raises(ContractDiagramSyncError, match="Invalid JSON"):
        compute_schema_fingerprint(scope="stage_io")


# ============================================================================
# Test: Diagram artifact verification
# ============================================================================


def test_check_diagram_artifacts_all_present(project_config: dict[str, Path]) -> None:
    """All D2 files have SVG and PNG outputs."""
    result = check_diagram_artifacts(scope="stage_io")

    assert result["status"] == "pass"
    assert result["diagrams_found"] == 2
    assert result["diagrams_valid"] == 2
    assert result["missing_svg"] == []
    assert result["missing_png"] == []


def test_check_diagram_artifacts_missing_svg(project_config: dict[str, Path]) -> None:
    """Detect missing SVG file."""
    svg_file = project_config["diagrams"]["svg"] / "stage-io-topology-erd.svg"
    svg_file.unlink()

    result = check_diagram_artifacts(scope="stage_io")

    assert result["status"] == "fail"
    assert "stage-io-topology-erd.svg" in result["missing_svg"]


def test_check_diagram_artifacts_missing_png(project_config: dict[str, Path]) -> None:
    """Detect missing PNG file."""
    png_file = project_config["diagrams"]["png"] / "stage-io-boundary-handoffs-erd.png"
    png_file.unlink()

    result = check_diagram_artifacts(scope="stage_io")

    assert result["status"] == "fail"
    assert "stage-io-boundary-handoffs-erd.png" in result["missing_png"]


def test_check_diagram_artifacts_empty_svg(project_config: dict[str, Path]) -> None:
    """Detect empty SVG file."""
    svg_file = project_config["diagrams"]["svg"] / "stage-io-topology-erd.svg"
    svg_file.write_text("", encoding="utf-8")

    result = check_diagram_artifacts(scope="stage_io")

    assert result["status"] == "fail"
    assert any("empty" in err for err in result["empty_files"])


def test_check_diagram_artifacts_empty_png(project_config: dict[str, Path]) -> None:
    """Detect empty PNG file."""
    png_file = project_config["diagrams"]["png"] / "stage-io-boundary-handoffs-erd.png"
    png_file.write_bytes(b"")

    result = check_diagram_artifacts(scope="stage_io")

    assert result["status"] == "fail"
    assert any("empty" in err for err in result["empty_files"])


def test_check_diagram_artifacts_missing_d2_directory(
    project_config: dict[str, Path],
) -> None:
    """Handle missing D2 source directory."""
    with patch.object(ContractDiagramSyncConfig, "D2_SOURCE_DIR", Path("/nonexistent")):
        result = check_diagram_artifacts(scope="stage_io")
        assert result["status"] == "fail"


# ============================================================================
# Test: Manifest operations
# ============================================================================


def test_load_manifest_and_extract_fingerprint(project_config: dict[str, Path]) -> None:
    """Load manifest and extract stored fingerprint."""
    manifest = {
        "timestamp": "2026-04-14T10:00:00Z",
        "scope": "stage_io",
        "diagrams": [],
        "metadata": {
            "schema_fingerprints": {
                "stage_io": {
                    "fingerprint": "abcd1234" * 8,
                    "timestamp": "2026-04-14T10:00:00Z",
                }
            }
        },
    }

    manifest_path = ContractDiagramSyncConfig.MANIFEST_PATH
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    loaded = load_manifest()
    assert loaded is not None
    assert (
        loaded["metadata"]["schema_fingerprints"]["stage_io"]["fingerprint"]
        == "abcd1234" * 8
    )


def test_load_manifest_not_found() -> None:
    """Handle missing manifest."""
    with patch.object(ContractDiagramSyncConfig, "MANIFEST_PATH", Path("/nonexistent")):
        loaded = load_manifest()
        assert loaded is None


def test_load_manifest_invalid_json(tmp_path: Path) -> None:
    """Handle invalid JSON in manifest."""
    manifest_path = tmp_path / "lock.json"
    manifest_path.write_text("{ invalid json }", encoding="utf-8")

    with patch.object(ContractDiagramSyncConfig, "MANIFEST_PATH", manifest_path):
        loaded = load_manifest()
        assert loaded is None


def test_save_fingerprint_to_manifest(tmp_path: Path) -> None:
    """Save fingerprint to manifest."""
    manifest = {"timestamp": "2026-04-14T10:00:00Z", "scope": "stage_io"}
    fingerprint = "abcd1234" * 8

    save_fingerprint_to_manifest(manifest, scope="stage_io", fingerprint=fingerprint)

    assert "metadata" in manifest
    assert "schema_fingerprints" in manifest["metadata"]
    assert (
        manifest["metadata"]["schema_fingerprints"]["stage_io"]["fingerprint"]
        == fingerprint
    )


# ============================================================================
# Test: Sync gate main logic
# ============================================================================


def test_main_fingerprint_match(project_config: dict[str, Path]) -> None:
    """Gateway passes when fingerprint matches."""
    current_fp = compute_schema_fingerprint(scope="stage_io")
    manifest = {
        "timestamp": "2026-04-14T10:00:00Z",
        "scope": "stage_io",
        "diagrams": [],
        "metadata": {
            "schema_fingerprints": {
                "stage_io": {
                    "fingerprint": current_fp,
                    "timestamp": "2026-04-14T10:00:00Z",
                }
            }
        },
    }

    manifest_path = ContractDiagramSyncConfig.MANIFEST_PATH
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    with patch("sys.argv", ["check_contract_diagram_sync.py", "--check-only"]):
        exit_code = main()

    assert exit_code == 0


def test_main_fingerprint_mismatch_check_only(project_config: dict[str, Path]) -> None:
    """Check-only mode fails when fingerprint doesn't match."""
    bad_fingerprint = "0000000000000000000000000000000000000000000000000000000000000000"
    manifest = {
        "timestamp": "2026-04-14T10:00:00Z",
        "scope": "stage_io",
        "diagrams": [],
        "metadata": {
            "schema_fingerprints": {
                "stage_io": {
                    "fingerprint": bad_fingerprint,
                    "timestamp": "2026-04-14T10:00:00Z",
                }
            }
        },
    }

    manifest_path = ContractDiagramSyncConfig.MANIFEST_PATH
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    with patch("sys.argv", ["check_contract_diagram_sync.py", "--check-only"]):
        exit_code = main()

    assert exit_code == 1


def test_main_manifest_not_found(project_config: dict[str, Path]) -> None:
    """Fail with actionable message if manifest doesn't exist."""
    manifest_path = ContractDiagramSyncConfig.MANIFEST_PATH
    if manifest_path.exists():
        manifest_path.unlink()

    with patch("sys.argv", ["check_contract_diagram_sync.py", "--check-only"]):
        exit_code = main()

    assert exit_code == 1


def test_main_default_scope(project_config: dict[str, Path]) -> None:
    """Default scope is stage_io."""
    current_fp = compute_schema_fingerprint(scope="stage_io")
    manifest = {
        "timestamp": "2026-04-14T10:00:00Z",
        "metadata": {
            "schema_fingerprints": {
                "stage_io": {
                    "fingerprint": current_fp,
                }
            }
        },
    }

    manifest_path = ContractDiagramSyncConfig.MANIFEST_PATH
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    with patch("sys.argv", ["check_contract_diagram_sync.py", "--check-only"]):
        exit_code = main()

    assert exit_code == 0


def test_artifact_files_missing_after_fingerprint_match(
    project_config: dict[str, Path],
) -> None:
    """Fail if artifacts are missing even if fingerprint matches."""
    current_fp = compute_schema_fingerprint(scope="stage_io")
    manifest = {
        "timestamp": "2026-04-14T10:00:00Z",
        "metadata": {
            "schema_fingerprints": {
                "stage_io": {
                    "fingerprint": current_fp,
                }
            }
        },
    }

    manifest_path = ContractDiagramSyncConfig.MANIFEST_PATH
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    # Remove SVG files
    svg_dir = project_config["diagrams"]["svg"]
    for f in svg_dir.glob("*.svg"):
        f.unlink()

    with patch("sys.argv", ["check_contract_diagram_sync.py", "--check-only"]):
        exit_code = main()

    assert exit_code == 1
