"""Storage port interfaces."""

from skg_pipeline.infrastructure.storage.ports.object_storage import (
    ObjectStoragePort,
    StorageUploadError,
)

__all__ = ["ObjectStoragePort", "StorageUploadError"]
