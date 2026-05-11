from __future__ import annotations

from pathlib import Path

import pytest

from skg_pipeline.infrastructure.storage.adapters.local.adapter import (
    LocalObjectStorageAdapter,
)


def test_download_by_uri_reads_file_within_base_dir(tmp_path: Path) -> None:
    adapter = LocalObjectStorageAdapter(base_dir=tmp_path)
    target_file = tmp_path / "run-001" / "paper-001.md"
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_bytes(b"markdown-content")

    payload = adapter.download_by_uri(uri=target_file.as_uri())

    assert payload == b"markdown-content"


def test_download_by_uri_rejects_outside_base_dir(tmp_path: Path) -> None:
    adapter = LocalObjectStorageAdapter(base_dir=tmp_path / "storage")
    outside_file = tmp_path / "outside.md"
    outside_file.write_bytes(b"outside")

    with pytest.raises(ValueError, match="cannot escape adapter base directory"):
        adapter.download_by_uri(uri=outside_file.as_uri())


@pytest.mark.parametrize(
    "uri",
    [
        "gdrive://folder-001/run-001/paper-001.md",
        "file://localhost/tmp/paper-001.md",
        "file://",
        "file://?query=1",
        "file:///tmp/paper-001.md#frag",
    ],
)
def test_download_by_uri_rejects_unsupported_or_malformed_uri(
    tmp_path: Path,
    uri: str,
) -> None:
    adapter = LocalObjectStorageAdapter(base_dir=tmp_path)

    with pytest.raises(ValueError):
        adapter.download_by_uri(uri=uri)


@pytest.mark.parametrize(
    "relative_path",
    [
        "run 001/paper final.md",
        "run-002/paper-#1.md",
    ],
)
def test_download_by_uri_accepts_percent_encoded_canonical_paths(
    tmp_path: Path,
    relative_path: str,
) -> None:
    adapter = LocalObjectStorageAdapter(base_dir=tmp_path)
    target_file = tmp_path / relative_path
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_bytes(b"payload")
    canonical_uri = target_file.as_uri()
    assert "%" in canonical_uri

    payload = adapter.download_by_uri(uri=canonical_uri)

    assert payload == b"payload"


def test_download_by_uri_rejects_non_canonical_single_slash_file_uri(
    tmp_path: Path,
) -> None:
    adapter = LocalObjectStorageAdapter(base_dir=tmp_path)
    target_file = tmp_path / "run-001" / "paper-001.md"
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_bytes(b"payload")

    single_slash_uri = f"file:{target_file}"
    with pytest.raises(ValueError, match="canonical form"):
        adapter.download_by_uri(uri=single_slash_uri)


def test_download_by_uri_rejects_uri_with_encoded_parent_traversal(
    tmp_path: Path,
) -> None:
    adapter = LocalObjectStorageAdapter(base_dir=tmp_path / "storage")
    encoded_traversal_uri = f"file:///{(tmp_path / 'storage').as_posix().lstrip('/')}/%2E%2E/outside.md"

    with pytest.raises(ValueError, match="cannot escape adapter base directory"):
        adapter.download_by_uri(uri=encoded_traversal_uri)
