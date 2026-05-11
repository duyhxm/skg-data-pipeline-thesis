"""Object storage port used by ingest artifact modules."""

from __future__ import annotations

from typing import Any, Protocol


class StorageUploadError(Exception):
    """Raised when upload fails after configured retries."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class ObjectStoragePort(Protocol):
    """Store and retrieve binary artifacts by deterministic keys."""

    def upload(
        self,
        *,
        key: str,
        data: bytes,
        metadata: dict[str, Any] | None = None,
    ) -> str: ...

    def download(self, *, key: str) -> bytes: ...

    def download_by_uri(self, *, uri: str) -> bytes: ...

    def exists(self, *, key: str) -> bool: ...
