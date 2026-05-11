"""Google Drive object storage adapter."""

from skg_pipeline.infrastructure.storage.adapters.gdrive.adapter import (
    GoogleDriveObjectStorageAdapter,
)
from skg_pipeline.infrastructure.storage.adapters.gdrive.gdrive_oauth_preflight import (
    ensure_gdrive_oauth_token_ready_for_process_pool,
)

__all__ = ["GoogleDriveObjectStorageAdapter", "ensure_gdrive_oauth_token_ready_for_process_pool"]
