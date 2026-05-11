"""Local filesystem object storage adapter for dev/test usage."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from skg_pipeline.infrastructure.storage.ports import ObjectStoragePort


def _normalize_key(key: str) -> str:
    normalized = key.strip().lstrip("/")
    if not normalized:
        raise ValueError("Object storage key must be a non-empty path.")
    return normalized


class LocalObjectStorageAdapter(ObjectStoragePort):
    """Persist object blobs in a local directory keyed by object key."""

    def __init__(self, *, base_dir: str | Path | None = None) -> None:
        self._base_dir = (
            Path(base_dir)
            if base_dir is not None
            else Path("data") / "02_interim" / "object_storage"
        )

    def _resolve_path(self, *, key: str) -> Path:
        normalized_key = _normalize_key(key)
        resolved_path = (self._base_dir / normalized_key).resolve()
        if not resolved_path.is_relative_to(self._base_dir.resolve()):
            raise ValueError("Object storage key cannot escape adapter base directory.")
        return resolved_path

    def upload(
        self,
        *,
        key: str,
        data: bytes,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        del metadata

        destination_path = self._resolve_path(key=key)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        destination_path.write_bytes(data)
        return destination_path.as_uri()

    def download(self, *, key: str) -> bytes:
        source_path = self._resolve_path(key=key)
        return source_path.read_bytes()

    def download_by_uri(self, *, uri: str) -> bytes:
        parsed_uri = urlparse(uri)
        if parsed_uri.scheme != "file":
            raise ValueError("Unsupported object storage URI scheme for local adapter.")
        if parsed_uri.netloc:
            raise ValueError("Local object storage URI must not contain a host.")
        if parsed_uri.params or parsed_uri.query or parsed_uri.fragment:
            raise ValueError(
                "Local object storage URI must not contain params, query, or fragment."
            )
        if not parsed_uri.path:
            raise ValueError("Local object storage URI must include an absolute path.")

        resolved_path = Path(unquote(parsed_uri.path)).resolve()
        base_dir_resolved = self._base_dir.resolve()
        if not resolved_path.is_absolute():
            raise ValueError("Local object storage URI path must be absolute.")
        if not resolved_path.is_relative_to(base_dir_resolved):
            raise ValueError("Object storage URI cannot escape adapter base directory.")
        canonical_uri = resolved_path.as_uri()
        if uri != canonical_uri:
            raise ValueError(
                "Local object storage URI must be in canonical form file://<absolute_path>."
            )

        return resolved_path.read_bytes()

    def exists(self, *, key: str) -> bool:
        source_path = self._resolve_path(key=key)
        return source_path.exists()
