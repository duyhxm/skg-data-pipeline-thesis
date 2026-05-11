"""Google Drive object storage adapter with deterministic key semantics."""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from skg_pipeline.infrastructure.storage.ports import (
    ObjectStoragePort,
    StorageUploadError,
)

try:
    from googleapiclient.errors import HttpError
except ImportError:  # pragma: no cover - depends on optional deps
    class HttpError(Exception):
        """Fallback HttpError when optional deps are unavailable."""


_GDRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]


def _normalize_key(key: str) -> str:
    normalized = key.strip().lstrip("/")
    if not normalized:
        raise ValueError("Object storage key must be a non-empty path.")
    return normalized


def _parse_gdrive_uri(uri: str) -> tuple[str, str]:
    parsed_uri = urlparse(uri)
    if parsed_uri.scheme != "gdrive":
        raise ValueError("Unsupported object storage URI scheme for Google Drive adapter.")
    if parsed_uri.params or parsed_uri.query or parsed_uri.fragment:
        raise ValueError(
            "Google Drive object storage URI must not contain params, query, or fragment."
        )

    folder_id = parsed_uri.netloc.strip()
    if not folder_id:
        raise ValueError("Google Drive object storage URI must include a folder_id.")

    raw_key = unquote(parsed_uri.path).lstrip("/")
    normalized_key = _normalize_key(raw_key)
    return folder_id, normalized_key


def _escape_drive_query_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _normalize_metadata(metadata: dict[str, Any] | None) -> dict[str, str]:
    if not metadata:
        return {}

    normalized: dict[str, str] = {}
    for raw_key in sorted(metadata, key=lambda item: str(item)):
        raw_value = metadata[raw_key]
        key = str(raw_key)
        if isinstance(raw_value, (dict, list)):
            normalized[key] = json.dumps(
                raw_value,
                sort_keys=True,
                separators=(",", ":"),
            )
        else:
            normalized[key] = str(raw_value)
    return normalized


def _is_retryable_http_error(exc: BaseException) -> bool:
    if not isinstance(exc, HttpError):
        return False

    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "resp", None)
        status_code = getattr(response, "status", None)
    return status_code in (403, 429, 500, 502, 503)


def _raise_storage_upload_error(retry_state: RetryCallState) -> None:
    outcome = retry_state.outcome
    root_cause = outcome.exception() if outcome is not None else None
    if root_cause is None:
        raise StorageUploadError(
            "Google Drive upload failed after 5 retry attempts."
        )
    raise StorageUploadError(
        "Google Drive upload failed after 5 retry attempts."
    ) from root_cause


class GoogleDriveObjectStorageAdapter(ObjectStoragePort):
    """Persist object blobs in Google Drive by deterministic object key."""

    def __init__(
        self,
        *,
        oauth_client_secret_path: str | Path,
        folder_id: str,
        token_path: str | Path | None = None,
        allow_interactive_auth: bool = True,
        drive_service: Any | None = None,
    ) -> None:
        normalized_folder_id = str(folder_id).strip()
        if not normalized_folder_id:
            raise ValueError("Google Drive folder_id must be a non-empty string.")

        self._oauth_client_secret_path = Path(oauth_client_secret_path)
        self._token_path = (
            Path(token_path)
            if token_path is not None
            else Path("checkpoints") / "gdrive" / "oauth_token.json"
        )
        self._folder_id = normalized_folder_id
        self._allow_interactive_auth = bool(allow_interactive_auth)
        self._using_injected_drive_service = drive_service is not None
        self._drive_service = drive_service or self._build_drive_service()
        self._subfolder_cache: dict[str, str] = {}
        self._io_lock = threading.RLock()

    def _build_drive_service(self) -> Any:
        try:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from googleapiclient.discovery import build
        except ImportError as exc:  # pragma: no cover - depends on optional deps
            raise RuntimeError(
                "Google Drive adapter requires google-auth, google-auth-oauthlib, "
                "and google-api-python-client."
            ) from exc

        # Local import to avoid a hard import cycle with the preflight helper module.
        from skg_pipeline.infrastructure.storage.adapters.gdrive.gdrive_oauth_preflight import (
            resolve_interactive_auth_mode,
            run_manual_paste_oauth_flow,
        )

        credentials: Any | None = None
        if self._token_path.exists():
            credentials = Credentials.from_authorized_user_file(
                str(self._token_path),
                _GDRIVE_SCOPES,
            )

        if (
            credentials is not None
            and credentials.expired
            and credentials.refresh_token
        ):
            credentials.refresh(Request())
            self._persist_credentials(credentials)

        if credentials is None or not credentials.valid:
            if not self._allow_interactive_auth:
                raise RuntimeError(
                    "No valid Google Drive OAuth token found and "
                    "SKG_GDRIVE_ALLOW_INTERACTIVE_AUTH is disabled."
                )

            if not self._oauth_client_secret_path.exists():
                raise FileNotFoundError(
                    "Google Drive OAuth client secret file was not found: "
                    f"{self._oauth_client_secret_path}"
                )

            auth_mode = resolve_interactive_auth_mode()
            if auth_mode == "manual_paste":
                credentials = run_manual_paste_oauth_flow(
                    client_secret_path=self._oauth_client_secret_path,
                    scopes=_GDRIVE_SCOPES,
                )
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(self._oauth_client_secret_path),
                    scopes=_GDRIVE_SCOPES,
                )
                credentials = flow.run_local_server(port=0)
            self._persist_credentials(credentials)

        return build(
            "drive",
            "v3",
            credentials=credentials,
            cache_discovery=False,
        )

    def _persist_credentials(self, credentials: Any) -> None:
        self._token_path.parent.mkdir(parents=True, exist_ok=True)
        self._token_path.write_text(credentials.to_json(), encoding="utf-8")

    def _resolve_folder_path(self, path_parts: list[str]) -> str:
        if not path_parts:
            return self._folder_id

        current_folder_id = self._folder_id
        cumulative_parts: list[str] = []
        for part in path_parts:
            cumulative_parts.append(part)
            cumulative_path = "/".join(cumulative_parts)
            cached_folder_id = self._subfolder_cache.get(cumulative_path)
            if cached_folder_id is not None:
                current_folder_id = cached_folder_id
                continue

            escaped_part = _escape_drive_query_value(part)
            escaped_parent = _escape_drive_query_value(current_folder_id)
            query = (
                f"name = '{escaped_part}' "
                f"and '{escaped_parent}' in parents "
                "and mimeType = 'application/vnd.google-apps.folder' "
                "and trashed = false"
            )
            response = (
                self._drive_service.files()
                .list(
                    q=query,
                    spaces="drive",
                    fields="files(id,name,parents)",
                    pageSize=100,
                )
                .execute()
            )
            folders = response.get("files", [])
            if not folders:
                created = (
                    self._drive_service.files()
                    .create(
                        body={
                            "name": part,
                            "parents": [current_folder_id],
                            "mimeType": "application/vnd.google-apps.folder",
                        },
                        fields="id",
                    )
                    .execute()
                )
                folder_id = str(created["id"])
            else:
                folders_sorted = sorted(
                    folders, key=lambda item: str(item.get("id", ""))
                )
                folder_id = str(folders_sorted[0]["id"])

            self._subfolder_cache[cumulative_path] = folder_id
            current_folder_id = folder_id

        return current_folder_id

    def _find_file_by_key(self, *, key: str) -> dict[str, Any] | None:
        key_parts = key.split("/")
        filename = key_parts[-1]
        folder_id = self._resolve_folder_path(key_parts[:-1])
        escaped_key = _escape_drive_query_value(filename)
        escaped_folder_id = _escape_drive_query_value(folder_id)
        query = (
            f"name = '{escaped_key}' "
            f"and '{escaped_folder_id}' in parents "
            "and trashed = false"
        )

        response = (
            self._drive_service.files()
            .list(
                q=query,
                spaces="drive",
                fields="files(id,name,parents)",
                pageSize=100,
            )
            .execute()
        )
        files = response.get("files", [])
        if not files:
            return None

        files_sorted = sorted(files, key=lambda item: str(item.get("id", "")))
        return dict(files_sorted[0])

    def _build_media_upload(self, data: bytes) -> Any:
        try:
            from googleapiclient.http import MediaIoBaseUpload
        except ImportError as exc:  # pragma: no cover - depends on optional deps
            if self._using_injected_drive_service:
                return bytes(data)
            raise RuntimeError(
                "Google Drive adapter requires google-api-python-client."
            ) from exc

        return MediaIoBaseUpload(
            io.BytesIO(data),
            mimetype="application/octet-stream",
            resumable=False,
        )

    def _download_file_bytes(self, *, file_id: str) -> bytes:
        request = self._drive_service.files().get_media(
            fileId=file_id,
            acknowledgeAbuse=True,
        )

        if self._using_injected_drive_service:
            execute = getattr(request, "execute", None)
            if callable(execute):
                payload = execute()
                if isinstance(payload, bytes):
                    return payload

        try:
            from googleapiclient.http import MediaIoBaseDownload
        except ImportError as exc:  # pragma: no cover - depends on optional deps
            raise RuntimeError(
                "Google Drive adapter requires google-api-python-client."
            ) from exc

        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buffer.getvalue()

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(5),
        retry=retry_if_exception(_is_retryable_http_error),
        retry_error_callback=_raise_storage_upload_error,
    )
    def upload(
        self,
        *,
        key: str,
        data: bytes,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        with self._io_lock:
            normalized_key = _normalize_key(key)
            key_parts = normalized_key.split("/")
            filename = key_parts[-1]
            resolved_folder_id = self._resolve_folder_path(key_parts[:-1])

            create_body: dict[str, Any] = {
                "name": filename,
                "parents": [resolved_folder_id],
            }
            update_body: dict[str, Any] = {"name": filename}

            app_properties = _normalize_metadata(metadata)
            if app_properties:
                create_body["appProperties"] = app_properties
                update_body["appProperties"] = app_properties

            media_body = self._build_media_upload(data)
            existing_file = self._find_file_by_key(key=normalized_key)

            if existing_file is None:
                self._drive_service.files().create(
                    body=create_body,
                    media_body=media_body,
                    fields="id",
                ).execute()
            else:
                self._drive_service.files().update(
                    fileId=str(existing_file["id"]),
                    body=update_body,
                    media_body=media_body,
                    fields="id",
                ).execute()

            return f"gdrive://{self._folder_id}/{normalized_key}"

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(5),
        retry=retry_if_exception(_is_retryable_http_error),
    )
    def download(self, *, key: str) -> bytes:
        with self._io_lock:
            normalized_key = _normalize_key(key)
            file_record = self._find_file_by_key(key=normalized_key)
            if file_record is None:
                raise FileNotFoundError(
                    f"Google Drive object key not found: {normalized_key}"
                )
            return self._download_file_bytes(file_id=str(file_record["id"]))

    def download_by_uri(self, *, uri: str) -> bytes:
        folder_id, normalized_key = _parse_gdrive_uri(uri)
        if folder_id != self._folder_id:
            raise ValueError(
                "Google Drive URI folder_id does not match configured adapter folder."
            )
        return self.download(key=normalized_key)

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(5),
        retry=retry_if_exception(_is_retryable_http_error),
    )
    def exists(self, *, key: str) -> bool:
        with self._io_lock:
            normalized_key = _normalize_key(key)
            return self._find_file_by_key(key=normalized_key) is not None
