"""Object storage adapter implementations."""

from skg_pipeline.infrastructure.storage.adapters.gdrive import (
    GoogleDriveObjectStorageAdapter,
)
from skg_pipeline.infrastructure.storage.adapters.local import LocalObjectStorageAdapter

__all__ = [
    "GoogleDriveObjectStorageAdapter",
    "LocalObjectStorageAdapter",
]
