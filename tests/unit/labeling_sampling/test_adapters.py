"""Unit tests for source adapters (Spec Section 9.1 - Adapter contract)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from research.labeling_sampling.contracts import SourceConfig
from research.labeling_sampling.source_adapters import (
    JSONLSourceAdapter,
    MongoDBSourceAdapter,
    build_source_adapter,
)

# ============================================================================
# JSONL Adapter Tests (Spec Section 9.1 - test_jsonl_adapter_*)
# ============================================================================


def test_jsonl_adapter_load_records_basic() -> None:
    """Verify JSONL adapter reads fixture JSONL and yields records."""
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = Path(tmpdir) / "records.jsonl"
        records_data = [
            {"id": "paper-1", "title": "Paper One", "year": 2024},
            {"id": "paper-2", "title": "Paper Two", "year": 2023},
            {"id": "paper-3", "title": "Paper Three", "year": 2024},
        ]

        with jsonl_path.open("w") as f:
            for record in records_data:
                f.write(json.dumps(record) + "\n")

        adapter = JSONLSourceAdapter()
        source_config = SourceConfig(
            adapter_id="jsonl",
            options={"path": str(jsonl_path)},
        )

        loaded = list(adapter.load_records(source_config))
        assert len(loaded) == 3
        assert loaded[0]["id"] == "paper-1"
        assert loaded[1]["id"] == "paper-2"
        assert loaded[2]["id"] == "paper-3"


def test_jsonl_adapter_load_records_empty_lines() -> None:
    """Verify JSONL adapter skips empty lines gracefully."""
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = Path(tmpdir) / "records.jsonl"

        with jsonl_path.open("w") as f:
            f.write('{"id": "paper-1"}\n')
            f.write("\n")  # Empty line
            f.write('{"id": "paper-2"}\n')
            f.write("   \n")  # Whitespace-only line
            f.write('{"id": "paper-3"}\n')

        adapter = JSONLSourceAdapter()
        source_config = SourceConfig(
            adapter_id="jsonl",
            options={"path": str(jsonl_path)},
        )

        loaded = list(adapter.load_records(source_config))
        assert len(loaded) == 3


def test_jsonl_adapter_invalid_json_raises_error() -> None:
    """Verify malformed JSON line raises ValueError with line info."""
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = Path(tmpdir) / "records.jsonl"

        with jsonl_path.open("w") as f:
            f.write('{"id": "paper-1"}\n')
            f.write('{"id": "paper-2", invalid json here}\n')  # Malformed

        adapter = JSONLSourceAdapter()
        source_config = SourceConfig(
            adapter_id="jsonl",
            options={"path": str(jsonl_path)},
        )

        with pytest.raises(ValueError, match="Invalid JSONL payload at line 2"):
            list(adapter.load_records(source_config))


def test_jsonl_adapter_non_object_json_raises_error() -> None:
    """Verify non-object JSON records raise ValueError."""
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = Path(tmpdir) / "records.jsonl"

        with jsonl_path.open("w") as f:
            f.write('{"id": "paper-1"}\n')
            f.write("[1, 2, 3]\n")  # Array instead of object

        adapter = JSONLSourceAdapter()
        source_config = SourceConfig(
            adapter_id="jsonl",
            options={"path": str(jsonl_path)},
        )

        with pytest.raises(ValueError, match="must be JSON objects"):
            list(adapter.load_records(source_config))


def test_jsonl_adapter_empty_file() -> None:
    """Verify JSONL adapter returns empty iterator for empty file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = Path(tmpdir) / "records.jsonl"
        jsonl_path.write_text("")  # Empty file

        adapter = JSONLSourceAdapter()
        source_config = SourceConfig(
            adapter_id="jsonl",
            options={"path": str(jsonl_path)},
        )

        loaded = list(adapter.load_records(source_config))
        assert len(loaded) == 0


def test_jsonl_adapter_missing_path_option() -> None:
    """Verify missing 'path' option raises ValueError."""
    adapter = JSONLSourceAdapter()
    source_config = SourceConfig(
        adapter_id="jsonl",
        options={},  # Missing 'path'
    )

    with pytest.raises(ValueError, match="requires source.options.path"):
        list(adapter.load_records(source_config))


def test_jsonl_adapter_file_not_found() -> None:
    """Verify non-existent file path raises FileNotFoundError."""
    adapter = JSONLSourceAdapter()
    source_config = SourceConfig(
        adapter_id="jsonl",
        options={"path": "/nonexistent/file.jsonl"},
    )

    with pytest.raises(FileNotFoundError, match="not found"):
        list(adapter.load_records(source_config))


def test_jsonl_adapter_preserves_record_structure() -> None:
    """Verify record structure is preserved as-is during load."""
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = Path(tmpdir) / "records.jsonl"

        original_record = {
            "id": "paper-1",
            "title": "Test",
            "nested": {"field": "value"},
            "array": [1, 2, 3],
            "null_field": None,
        }

        with jsonl_path.open("w") as f:
            f.write(json.dumps(original_record) + "\n")

        adapter = JSONLSourceAdapter()
        source_config = SourceConfig(
            adapter_id="jsonl",
            options={"path": str(jsonl_path)},
        )

        loaded = list(adapter.load_records(source_config))
        assert loaded[0] == original_record


# ============================================================================
# MongoDB Adapter Tests (Spec Section 9.1 - test_mongodb_adapter_*)
# ============================================================================


def test_mongodb_adapter_raises_not_implemented() -> None:
    """Verify MongoDB adapter raises NotImplementedError."""
    adapter = MongoDBSourceAdapter()
    source_config = SourceConfig(
        adapter_id="mongodb",
        options={"database": "test_db", "collection": "papers"},
    )

    with pytest.raises(NotImplementedError, match="T-049.1"):
        list(adapter.load_records(source_config))


# ============================================================================
# Adapter Selection Tests (Spec Section 9.1 - test_adapter_selection_*)
# ============================================================================


def test_build_adapter_jsonl() -> None:
    """Verify adapter_id='jsonl' returns JSONLAdapter instance."""
    adapter = build_source_adapter("jsonl")
    assert isinstance(adapter, JSONLSourceAdapter)
    assert adapter.adapter_id == "jsonl"


def test_build_adapter_mongodb() -> None:
    """Verify adapter_id='mongodb' returns MongoDBAdapter instance."""
    adapter = build_source_adapter("mongodb")
    assert isinstance(adapter, MongoDBSourceAdapter)
    assert adapter.adapter_id == "mongodb"


def test_build_adapter_case_insensitive() -> None:
    """Verify adapter selection is case-insensitive."""
    adapter1 = build_source_adapter("JSONL")
    adapter2 = build_source_adapter("JsonL")
    adapter3 = build_source_adapter("jsonl")

    assert isinstance(adapter1, JSONLSourceAdapter)
    assert isinstance(adapter2, JSONLSourceAdapter)
    assert isinstance(adapter3, JSONLSourceAdapter)


def test_build_adapter_unknown_id_raises_error() -> None:
    """Verify invalid adapter_id raises ValueError."""
    with pytest.raises(ValueError, match="Unsupported source adapter id"):
        build_source_adapter("unknown_adapter")


def test_build_adapter_whitespace_handling() -> None:
    """Verify adapter selection handles whitespace."""
    adapter = build_source_adapter("  jsonl  ")
    assert isinstance(adapter, JSONLSourceAdapter)
