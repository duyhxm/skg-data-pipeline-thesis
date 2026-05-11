"""Tests for ``scripts.ops.prepare_benchmark_dataset.prepare_citation_input``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.ops.prepare_benchmark_dataset import (
    CITATION_CHUNKS_DIR,
    PAPER_IDS,
    _chunk_sort_key,
    _concatenate_chunks,
    _load_paper_title,
    prepare_citation_input,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_output_dir(tmp_path: Path) -> Path:
    """A temporary output directory for samples.jsonl."""
    d = tmp_path / "citation-extraction" / "input"
    d.mkdir(parents=True)
    return d


# ---------------------------------------------------------------------------
# Unit: _chunk_sort_key
# ---------------------------------------------------------------------------


class TestChunkSortKey:
    """Verify chunk-index extraction from filenames."""

    def test_single_digit(self) -> None:
        assert _chunk_sort_key(Path("chunk-0001.md")) == 1

    def test_multi_digit(self) -> None:
        assert _chunk_sort_key(Path("chunk-0010.md")) == 10

    def test_large_index(self) -> None:
        assert _chunk_sort_key(Path("chunk-9999.md")) == 9999

    def test_invalid_name_raises(self) -> None:
        with pytest.raises(ValueError, match="Unexpected chunk filename"):
            _chunk_sort_key(Path("not-a-chunk.md"))


# ---------------------------------------------------------------------------
# Unit: _load_paper_title
# ---------------------------------------------------------------------------


class TestLoadPaperTitle:
    """Verify title extraction from stage5 meta.json."""

    def test_known_paper_has_title(self) -> None:
        """b8fgqTCBJe is ``Finding and Listing Front-door Adjustment Sets``."""
        title = _load_paper_title("b8fgqTCBJe")
        assert title == "Finding and Listing Front-door Adjustment Sets"

    def test_missing_paper_returns_empty(self) -> None:
        title = _load_paper_title("nonexistent-id")
        assert title == ""

    def test_missing_meta_returns_empty(self, tmp_path: Path) -> None:
        d = tmp_path / "no-meta"
        d.mkdir()
        title = _load_paper_title("no-meta")
        assert title == ""


# ---------------------------------------------------------------------------
# Unit: _concatenate_chunks
# ---------------------------------------------------------------------------


class TestConcatenateChunks:
    """Verify chunk-concatenation logic."""

    def test_known_paper_has_content(self) -> None:
        """b8fgqTCBJe has 5 chunks — content must be non-empty."""
        content = _concatenate_chunks("b8fgqTCBJe")
        assert len(content) > 0
        # Should start with a reference marker
        assert content.startswith("- [1]")

    def test_paper_has_all_chunks(self) -> None:
        """b8fgqTCBJe has 5 chunks, all of which are references."""
        content = _concatenate_chunks("b8fgqTCBJe")
        # Each chunk has ~10 references; the full list should be much larger
        assert content.count("\n- [") > 20, (
            "Expected many reference entries after concatenation"
        )

    def test_chunks_joined_with_newline(self) -> None:
        """Consecutive chunks are separated by a single newline."""
        content = _concatenate_chunks("b8fgqTCBJe")
        # chunk-0001 ends with a reference line, chunk-0002 starts with one
        # The boundary should be \n (not \n\n or anything else)
        assert "\n- [11]" in content, (
            "Expected chunk boundary to seamlessly join"
        )

    def test_nonexistent_paper_returns_empty(self) -> None:
        content = _concatenate_chunks("nonexistent-id")
        assert content == ""

    def test_all_30_papers_have_content(self) -> None:
        """Every one of the 30 papers must have at least one chunk."""
        for pid in PAPER_IDS:
            content = _concatenate_chunks(pid)
            assert len(content) > 0, f"Paper {pid} has no chunk content"


# ---------------------------------------------------------------------------
# Integration: prepare_citation_input
# ---------------------------------------------------------------------------


class TestPrepareCitationInput:
    """End-to-end verification of the output JSONL file."""

    def test_output_has_30_lines(self, tmp_output_dir: Path) -> None:
        output = prepare_citation_input(output_dir=tmp_output_dir)
        lines = output.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 30

    def test_all_lines_valid_json(self, tmp_output_dir: Path) -> None:
        output = prepare_citation_input(output_dir=tmp_output_dir)
        for line in output.read_text(encoding="utf-8").strip().splitlines():
            record = json.loads(line)
            assert "sample_id" in record
            assert "content" in record
            assert "metadata" in record

    def test_sample_id_uniqueness(self, tmp_output_dir: Path) -> None:
        output = prepare_citation_input(output_dir=tmp_output_dir)
        ids = [
            json.loads(line)["sample_id"]
            for line in output.read_text(encoding="utf-8").strip().splitlines()
        ]
        assert len(ids) == len(set(ids)), "Duplicate sample_id values found"

    def test_contract_fields_present(self, tmp_output_dir: Path) -> None:
        """Every record must have the prescribed contract shape."""
        output = prepare_citation_input(output_dir=tmp_output_dir)
        for line in output.read_text(encoding="utf-8").strip().splitlines():
            record = json.loads(line)
            meta = record["metadata"]
            assert record["sample_id"] == meta["openreview_id"]
            assert isinstance(record["content"], str)
            assert isinstance(meta["title"], str)
            assert meta["expected_reference_count"] == 0

    def test_content_is_concatenation_of_chunks(
        self, tmp_output_dir: Path,
    ) -> None:
        """For one paper, verify content equals raw chunk concatenation."""
        output = prepare_citation_input(output_dir=tmp_output_dir)
        for line in output.read_text(encoding="utf-8").strip().splitlines():
            record = json.loads(line)
            pid = record["sample_id"]
            expected = _concatenate_chunks(pid)
            assert record["content"] == expected, (
                f"Content mismatch for {pid}: "
                f"expected {len(expected)} bytes, got {len(record['content'])}"
            )

    def test_expected_reference_count_is_zero(
        self, tmp_output_dir: Path,
    ) -> None:
        """expected_reference_count must be 0 (filled by T-03)."""
        output = prepare_citation_input(output_dir=tmp_output_dir)
        for line in output.read_text(encoding="utf-8").strip().splitlines():
            record = json.loads(line)
            assert record["metadata"]["expected_reference_count"] == 0

    def test_title_populated_for_all_papers(
        self, tmp_output_dir: Path,
    ) -> None:
        """All 30 papers should have a non-empty title from meta.json."""
        output = prepare_citation_input(output_dir=tmp_output_dir)
        for line in output.read_text(encoding="utf-8").strip().splitlines():
            record = json.loads(line)
            assert len(record["metadata"]["title"]) > 0, (
                f"Missing title for {record['sample_id']}"
            )

    def test_paper_ids_in_order(self, tmp_output_dir: Path) -> None:
        """Output order must match PAPER_IDS order."""
        output = prepare_citation_input(output_dir=tmp_output_dir)
        ids = [
            json.loads(line)["sample_id"]
            for line in output.read_text(encoding="utf-8").strip().splitlines()
        ]
        assert ids == PAPER_IDS

    def test_content_not_empty_for_any_paper(
        self, tmp_output_dir: Path,
    ) -> None:
        """Every paper must have non-empty content."""
        output = prepare_citation_input(output_dir=tmp_output_dir)
        for line in output.read_text(encoding="utf-8").strip().splitlines():
            record = json.loads(line)
            assert len(record["content"]) > 0, (
                f"Empty content for {record['sample_id']}"
            )

    def test_no_chunk_boundary_markers(self, tmp_output_dir: Path) -> None:
        """The output must not contain any chunk-boundary markers."""
        output = prepare_citation_input(output_dir=tmp_output_dir)
        text = output.read_text(encoding="utf-8")
        markers = ["---chunk", "=== chunk", "# chunk", "CHUNK_BOUNDARY"]
        for marker in markers:
            assert marker not in text, f"Found chunk marker: {marker}"

    def test_output_ends_with_newline(self, tmp_output_dir: Path) -> None:
        """JSONL output must end with a single newline."""
        output = prepare_citation_input(output_dir=tmp_output_dir)
        raw = output.read_bytes()
        assert raw.endswith(b"\n"), "File must end with newline"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Non-happy-path scenarios."""

    def test_nonexistent_output_dir_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            prepare_citation_input(
                output_dir=Path("/nonexistent/path"),
            )

    def test_custom_paper_ids(self, tmp_output_dir: Path) -> None:
        """Only the supplied IDs are processed."""
        subset = ["b8fgqTCBJe", "--fdtqo-iKM"]
        output = prepare_citation_input(
            output_dir=tmp_output_dir,
            paper_ids=subset,
        )
        lines = output.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        ids = [json.loads(l)["sample_id"] for l in lines]
        assert ids == subset

    def test_empty_paper_list(self, tmp_output_dir: Path) -> None:
        """An empty paper list produces an empty file."""
        output = prepare_citation_input(
            output_dir=tmp_output_dir,
            paper_ids=[],
        )
        assert output.read_text(encoding="utf-8").strip() == ""
