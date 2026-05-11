from __future__ import annotations

import re
import sys
import types
from typing import Any
from unittest.mock import MagicMock

import pytest
from tenacity import wait_none

from skg_pipeline.infrastructure.storage.adapters.gdrive import adapter as gdrive_adapter
from skg_pipeline.infrastructure.storage.adapters.gdrive.adapter import (
    GoogleDriveObjectStorageAdapter,
)
from skg_pipeline.infrastructure.storage.ports import StorageUploadError

_FILE_LIST_QUERY_PATTERN = re.compile(
    r"name = '(?P<name>(?:\\'|[^'])*)' "
    r"and '(?P<folder>(?:\\'|[^'])*)' in parents "
    r"and trashed = false"
)
_FOLDER_LIST_QUERY_PATTERN = re.compile(
    r"name = '(?P<name>(?:\\'|[^'])*)' "
    r"and '(?P<folder>(?:\\'|[^'])*)' in parents "
    r"and mimeType = 'application/vnd\.google-apps\.folder' "
    r"and trashed = false"
)


def _unescape_drive_query_value(value: str) -> str:
    return value.replace("\\'", "'").replace("\\\\", "\\")


def _parse_file_list_query(query: str) -> tuple[str, str]:
    match = _FILE_LIST_QUERY_PATTERN.fullmatch(query)
    if match is None:
        raise AssertionError(f"Unexpected Google Drive file query: {query}")

    return (
        _unescape_drive_query_value(match.group("name")),
        _unescape_drive_query_value(match.group("folder")),
    )


def _parse_folder_list_query(query: str) -> tuple[str, str]:
    match = _FOLDER_LIST_QUERY_PATTERN.fullmatch(query)
    if match is None:
        raise AssertionError(f"Unexpected Google Drive folder query: {query}")

    return (
        _unescape_drive_query_value(match.group("name")),
        _unescape_drive_query_value(match.group("folder")),
    )


def _read_media_bytes(media_body: Any) -> bytes:
    if isinstance(media_body, bytes):
        return media_body

    buffer = getattr(media_body, "_fd", None)
    if buffer is not None:
        cursor = buffer.tell()
        buffer.seek(0)
        payload = buffer.read()
        buffer.seek(cursor)
        return bytes(payload)

    stream_fn = getattr(media_body, "stream", None)
    if callable(stream_fn):
        stream = stream_fn()
        if hasattr(stream, "read"):
            cursor = stream.tell() if hasattr(stream, "tell") else None
            if hasattr(stream, "seek"):
                stream.seek(0)
            payload = stream.read()
            if cursor is not None and hasattr(stream, "seek"):
                stream.seek(cursor)
            return bytes(payload)

    raise TypeError(f"Unsupported media body type: {type(media_body)!r}")


class _FakeRequest:
    def __init__(self, callback: Any) -> None:
        self._callback = callback

    def execute(self) -> Any:
        return self._callback()


class _FakeDriveFilesResource:
    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}
        self._next_id = 1

    def list(
        self, *, q: str, spaces: str, fields: str, **kwargs: Any
    ) -> _FakeRequest:
        page_size = kwargs.pop("pageSize", None)
        if kwargs:
            raise AssertionError(f"Unexpected list kwargs: {kwargs}")
        del spaces, fields, page_size

        is_folder_query = (
            "mimeType = 'application/vnd.google-apps.folder'" in q
        )
        if is_folder_query:
            key, folder_id = _parse_folder_list_query(q)
        else:
            key, folder_id = _parse_file_list_query(q)

        def _execute() -> dict[str, list[dict[str, Any]]]:
            matches: list[dict[str, Any]] = []
            for file_id, record in self._records.items():
                if (
                    record["name"] == key
                    and folder_id in record["parents"]
                    and (
                        record["mimeType"] == "application/vnd.google-apps.folder"
                        if is_folder_query
                        else record["mimeType"]
                        != "application/vnd.google-apps.folder"
                    )
                    and not record["trashed"]
                ):
                    matches.append(
                        {
                            "id": file_id,
                            "name": record["name"],
                            "parents": list(record["parents"]),
                        }
                    )

            matches.sort(key=lambda item: str(item["id"]))
            return {"files": matches}

        return _FakeRequest(_execute)

    def create(
        self,
        *,
        body: dict[str, Any],
        fields: str,
        media_body: Any | None = None,
    ) -> _FakeRequest:
        del fields

        def _execute() -> dict[str, str]:
            file_id = f"file-{self._next_id:04d}"
            self._next_id += 1
            mime_type = str(body.get("mimeType", "application/octet-stream"))
            self._records[file_id] = {
                "name": str(body["name"]),
                "parents": list(body.get("parents", [])),
                "mimeType": mime_type,
                "appProperties": dict(body.get("appProperties", {})),
                "content": (
                    b""
                    if media_body is None
                    else _read_media_bytes(media_body)
                ),
                "trashed": False,
            }
            return {"id": file_id}

        return _FakeRequest(_execute)

    def update(
        self,
        *,
        fileId: str,  # noqa: N803
        body: dict[str, Any],
        media_body: Any,
        fields: str,
    ) -> _FakeRequest:
        del fields

        def _execute() -> dict[str, str]:
            record = self._records[fileId]
            record["name"] = str(body.get("name", record["name"]))
            if "appProperties" in body:
                record["appProperties"] = dict(body["appProperties"])
            record["content"] = _read_media_bytes(media_body)
            return {"id": fileId}

        return _FakeRequest(_execute)

    def get_media(  # noqa: N803
        self,
        *,
        fileId: str,
        acknowledgeAbuse: bool | None = None,  # noqa: N803
    ) -> _FakeRequest:
        del acknowledgeAbuse
        def _execute() -> bytes:
            return bytes(self._records[fileId]["content"])

        return _FakeRequest(_execute)

    def count_files(self) -> int:
        return len(self._records)

    def count_binary_objects(self) -> int:
        return sum(
            1
            for record in self._records.values()
            if record["mimeType"] != "application/vnd.google-apps.folder"
        )


class _FakeDriveService:
    def __init__(self) -> None:
        self._files = _FakeDriveFilesResource()

    def files(self) -> _FakeDriveFilesResource:
        return self._files


def _build_adapter(fake_service: _FakeDriveService) -> GoogleDriveObjectStorageAdapter:
    return GoogleDriveObjectStorageAdapter(
        oauth_client_secret_path=".scratch/not-used-client-secret.json",  # noqa: S106
        token_path=".scratch/not-used-token.json",  # noqa: S106
        folder_id="folder-001",
        allow_interactive_auth=False,
        drive_service=fake_service,
    )


def test_upload_create_exists_download_using_fake_in_memory_drive_service() -> None:
    fake_service = _FakeDriveService()
    adapter = _build_adapter(fake_service)

    uploaded_uri = adapter.upload(
        key="run-001/pdfs/paper-001.pdf",
        data=b"pdf-bytes-v1",
        metadata={"checksum": "abc123"},
    )

    assert uploaded_uri == "gdrive://folder-001/run-001/pdfs/paper-001.pdf"
    assert adapter.exists(key="run-001/pdfs/paper-001.pdf") is True
    assert adapter.download(key="run-001/pdfs/paper-001.pdf") == b"pdf-bytes-v1"


def test_upload_is_idempotent_second_upload_updates_same_logical_key() -> None:
    fake_service = _FakeDriveService()
    adapter = _build_adapter(fake_service)

    first_uri = adapter.upload(key="run-002/pdfs/paper-001.pdf", data=b"first-version")
    second_uri = adapter.upload(
        key="run-002/pdfs/paper-001.pdf",
        data=b"second-version",
    )

    assert first_uri == second_uri
    assert fake_service.files().count_binary_objects() == 1
    assert adapter.download(key="run-002/pdfs/paper-001.pdf") == b"second-version"


def test_download_missing_key_raises_filenotfounderror() -> None:
    fake_service = _FakeDriveService()
    adapter = _build_adapter(fake_service)

    with pytest.raises(FileNotFoundError, match="missing-key.pdf"):
        adapter.download(key="missing-key.pdf")


def test_download_by_uri_delegates_to_download_with_normalized_key() -> None:
    adapter = _build_adapter(_FakeDriveService())
    adapter.download = MagicMock(return_value=b"payload")  # type: ignore[method-assign]

    payload = adapter.download_by_uri(uri="gdrive://folder-001/run-001/pdfs/paper-001.pdf")

    assert payload == b"payload"
    adapter.download.assert_called_once_with(key="run-001/pdfs/paper-001.pdf")


def test_download_by_uri_rejects_folder_mismatch() -> None:
    adapter = _build_adapter(_FakeDriveService())

    with pytest.raises(ValueError, match="folder_id does not match"):
        adapter.download_by_uri(uri="gdrive://other-folder/run-001/pdfs/paper-001.pdf")


@pytest.mark.parametrize(
    "uri",
    [
        "file:///tmp/object.pdf",
        "gdrive://",
        "gdrive:///run-001/pdfs/paper-001.pdf",
        "gdrive://folder-001",
        "gdrive://folder-001?query=1",
        "gdrive://folder-001/run-001/pdfs/paper-001.pdf#section-2",
    ],
)
def test_download_by_uri_rejects_malformed_or_unsupported_uri(uri: str) -> None:
    adapter = _build_adapter(_FakeDriveService())

    with pytest.raises(ValueError):
        adapter.download_by_uri(uri=uri)


def test_download_by_uri_normalizes_percent_encoded_key_segments() -> None:
    adapter = _build_adapter(_FakeDriveService())
    adapter.download = MagicMock(return_value=b"payload")  # type: ignore[method-assign]

    payload = adapter.download_by_uri(
        uri="gdrive://folder-001/run%20001/pdfs/paper%20v1%23final.pdf"
    )

    assert payload == b"payload"
    adapter.download.assert_called_once_with(key="run 001/pdfs/paper v1#final.pdf")


def test_download_by_uri_rejects_percent_encoded_empty_key() -> None:
    adapter = _build_adapter(_FakeDriveService())

    with pytest.raises(ValueError, match="non-empty path"):
        adapter.download_by_uri(uri="gdrive://folder-001/%20%20%20")


def test_upload_nested_key_creates_subfolders_and_uses_resolved_parent() -> None:
    fake_service = _FakeDriveService()
    adapter = _build_adapter(fake_service)

    adapter.upload(key="a/b/file.pdf", data=b"nested-pdf")

    file_record = adapter._find_file_by_key(key="a/b/file.pdf")
    assert file_record is not None
    parent_folder_id = str(file_record["parents"][0])

    folder_b = fake_service.files()._records[parent_folder_id]
    assert folder_b["name"] == "b"
    assert folder_b["mimeType"] == "application/vnd.google-apps.folder"

    folder_a_id = str(folder_b["parents"][0])
    folder_a = fake_service.files()._records[folder_a_id]
    assert folder_a["name"] == "a"
    assert folder_a["mimeType"] == "application/vnd.google-apps.folder"
    assert folder_a["parents"] == ["folder-001"]


class _FakeHttpError(Exception):
    def __init__(self, status: int) -> None:
        self.resp = type("Resp", (), {"status": status})()
        super().__init__(f"http error {status}")


def test_download_retries_on_429_and_succeeds_on_third_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drive_service = MagicMock()
    files_resource = drive_service.files.return_value
    media_request = MagicMock()
    files_resource.get_media.return_value = media_request
    media_request.execute.side_effect = [
        _FakeHttpError(429),
        _FakeHttpError(429),
        b"final-payload",
    ]

    adapter = GoogleDriveObjectStorageAdapter(
        oauth_client_secret_path=".scratch/not-used-client-secret.json",  # noqa: S106
        token_path=".scratch/not-used-token.json",  # noqa: S106
        folder_id="folder-001",
        allow_interactive_auth=False,
        drive_service=drive_service,
    )
    monkeypatch.setattr(gdrive_adapter, "HttpError", _FakeHttpError)
    monkeypatch.setattr(adapter.download.retry, "wait", wait_none())
    monkeypatch.setattr(
        adapter,
        "_find_file_by_key",
        lambda *, key: {"id": "file-123", "name": key, "parents": ["folder-001"]},
    )

    downloaded = adapter.download(key="run-001/pdfs/paper-001.pdf")

    assert downloaded == b"final-payload"
    assert files_resource.get_media.call_count == 3
    assert media_request.execute.call_count == 3


def test_upload_raises_storage_upload_error_after_five_retryable_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drive_service = MagicMock()
    files_resource = drive_service.files.return_value
    create_request = MagicMock()
    files_resource.create.return_value = create_request
    create_request.execute.side_effect = [_FakeHttpError(503) for _ in range(5)]

    adapter = GoogleDriveObjectStorageAdapter(
        oauth_client_secret_path=".scratch/not-used-client-secret.json",  # noqa: S106
        token_path=".scratch/not-used-token.json",  # noqa: S106
        folder_id="folder-001",
        allow_interactive_auth=False,
        drive_service=drive_service,
    )
    monkeypatch.setattr(gdrive_adapter, "HttpError", _FakeHttpError)
    monkeypatch.setattr(adapter.upload.retry, "wait", wait_none())
    monkeypatch.setattr(adapter, "_resolve_folder_path", lambda path_parts: "folder-001")
    monkeypatch.setattr(adapter, "_find_file_by_key", lambda *, key: None)
    monkeypatch.setattr(adapter, "_build_media_upload", lambda data: data)

    with pytest.raises(StorageUploadError) as exc_info:
        adapter.upload(key="run-001/pdfs/paper-001.pdf", data=b"payload")

    assert isinstance(exc_info.value.__cause__, _FakeHttpError)
    assert files_resource.create.call_count == 5
    assert create_request.execute.call_count == 5


def test_normalize_key_rejects_empty_and_slash_only_values() -> None:
    with pytest.raises(ValueError):
        gdrive_adapter._normalize_key("")
    with pytest.raises(ValueError):
        gdrive_adapter._normalize_key("   /   ")


def test_normalize_key_trims_and_removes_leading_slash() -> None:
    assert gdrive_adapter._normalize_key("  /run-001/paper.pdf  ") == "run-001/paper.pdf"


def test_init_rejects_empty_folder_id() -> None:
    with pytest.raises(ValueError, match="folder_id"):
        GoogleDriveObjectStorageAdapter(
            oauth_client_secret_path=".scratch/not-used-client-secret.json",  # noqa: S106
            token_path=".scratch/not-used-token.json",  # noqa: S106
            folder_id="   ",
            allow_interactive_auth=False,
            drive_service=MagicMock(),
        )


def test_normalize_metadata_handles_scalars_and_structured_values() -> None:
    normalized = gdrive_adapter._normalize_metadata(
        {
            "int": 7,
            "list": [2, 1],
            "dict": {"b": 2, "a": 1},
            "bool": False,
        }
    )
    assert normalized["int"] == "7"
    assert normalized["bool"] == "False"
    assert normalized["list"] == "[2,1]"
    assert normalized["dict"] == '{"a":1,"b":2}'


def test_is_retryable_http_error_non_http_returns_false() -> None:
    assert gdrive_adapter._is_retryable_http_error(ValueError("x")) is False


def test_is_retryable_http_error_uses_status_code_attribute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _HttpWithStatusCodeError(Exception):
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code
            super().__init__(f"status-code-{status_code}")

    monkeypatch.setattr(gdrive_adapter, "HttpError", _HttpWithStatusCodeError)

    assert gdrive_adapter._is_retryable_http_error(_HttpWithStatusCodeError(503)) is True
    assert gdrive_adapter._is_retryable_http_error(_HttpWithStatusCodeError(404)) is False


def test_is_retryable_http_error_uses_resp_status_attribute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _HttpWithRespError(Exception):
        def __init__(self, status: int) -> None:
            self.resp = type("Resp", (), {"status": status})()
            super().__init__(f"resp-status-{status}")

    monkeypatch.setattr(gdrive_adapter, "HttpError", _HttpWithRespError)

    assert gdrive_adapter._is_retryable_http_error(_HttpWithRespError(500)) is True
    assert gdrive_adapter._is_retryable_http_error(_HttpWithRespError(418)) is False


def test_raise_storage_upload_error_without_root_cause() -> None:
    retry_state = MagicMock()
    retry_state.outcome = None

    with pytest.raises(StorageUploadError) as exc_info:
        gdrive_adapter._raise_storage_upload_error(retry_state)

    assert exc_info.value.__cause__ is None


def test_resolve_folder_path_empty_and_cache_hit() -> None:
    fake_service = _FakeDriveService()
    adapter = _build_adapter(fake_service)
    assert adapter._resolve_folder_path([]) == "folder-001"

    adapter._subfolder_cache["a"] = "cached-a"
    assert adapter._resolve_folder_path(["a"]) == "cached-a"


def test_resolve_folder_path_prefers_deterministically_sorted_existing_folder_ids() -> None:
    fake_service = _FakeDriveService()
    files_resource = fake_service.files()
    files_resource._records["z-id"] = {
        "name": "a",
        "parents": ["folder-001"],
        "mimeType": "application/vnd.google-apps.folder",
        "appProperties": {},
        "content": b"",
        "trashed": False,
    }
    files_resource._records["a-id"] = {
        "name": "a",
        "parents": ["folder-001"],
        "mimeType": "application/vnd.google-apps.folder",
        "appProperties": {},
        "content": b"",
        "trashed": False,
    }
    adapter = _build_adapter(fake_service)

    assert adapter._resolve_folder_path(["a"]) == "a-id"


def test_resolve_folder_path_creates_folder_when_missing() -> None:
    fake_service = _FakeDriveService()
    adapter = _build_adapter(fake_service)

    resolved = adapter._resolve_folder_path(["missing-folder"])

    assert resolved.startswith("file-")
    created = fake_service.files()._records[resolved]
    assert created["name"] == "missing-folder"
    assert created["mimeType"] == "application/vnd.google-apps.folder"


def test_build_media_upload_importerror_with_injected_service_returns_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _build_adapter(_FakeDriveService())
    monkeypatch.setitem(sys.modules, "googleapiclient.http", None)

    import builtins

    real_import = builtins.__import__

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "googleapiclient.http":
            raise ImportError("missing optional dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)

    payload = adapter._build_media_upload(b"abc")
    assert payload == b"abc"


def test_build_media_upload_importerror_without_injected_service_raises_runtimeerror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._using_injected_drive_service = False

    import builtins

    real_import = builtins.__import__

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "googleapiclient.http":
            raise ImportError("missing optional dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)

    with pytest.raises(RuntimeError, match="google-api-python-client"):
        adapter._build_media_upload(b"abc")


def test_build_media_upload_success_path_with_media_iobase_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeMediaIoBaseUpload:
        def __init__(self, stream: Any, *, mimetype: str, resumable: bool) -> None:
            self._fd = stream
            self.mimetype = mimetype
            self.resumable = resumable

    fake_module = types.SimpleNamespace(MediaIoBaseUpload=_FakeMediaIoBaseUpload)
    monkeypatch.setitem(sys.modules, "googleapiclient.http", fake_module)

    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._using_injected_drive_service = False
    media = adapter._build_media_upload(b"payload")

    assert isinstance(media, _FakeMediaIoBaseUpload)
    assert media.mimetype == "application/octet-stream"
    assert media.resumable is False
    assert media._fd.read() == b"payload"


def test_download_file_bytes_uses_injected_execute_bytes() -> None:
    drive_service = MagicMock()
    request = MagicMock()
    request.execute.return_value = b"direct"
    drive_service.files.return_value.get_media.return_value = request
    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._drive_service = drive_service
    adapter._using_injected_drive_service = True

    assert adapter._download_file_bytes(file_id="f1") == b"direct"


def test_download_file_bytes_falls_back_to_media_download_when_execute_non_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeDownloader:
        def __init__(self, buffer: Any, request: Any) -> None:
            self._buffer = buffer
            self._request = request
            self._done = False

        def next_chunk(self) -> tuple[None, bool]:
            if not self._done:
                self._buffer.write(b"from-downloader")
                self._done = True
                return None, False
            return None, True

    fake_http_module = types.SimpleNamespace(MediaIoBaseDownload=_FakeDownloader)
    monkeypatch.setitem(sys.modules, "googleapiclient.http", fake_http_module)

    drive_service = MagicMock()
    request = MagicMock()
    request.execute.return_value = "not-bytes"
    drive_service.files.return_value.get_media.return_value = request
    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._drive_service = drive_service
    adapter._using_injected_drive_service = True

    assert adapter._download_file_bytes(file_id="f1") == b"from-downloader"


def test_download_file_bytes_importerror_media_download_raises_runtimeerror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drive_service = MagicMock()
    request = MagicMock()
    request.execute.return_value = "not-bytes"
    drive_service.files.return_value.get_media.return_value = request
    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._drive_service = drive_service
    adapter._using_injected_drive_service = True

    import builtins

    real_import = builtins.__import__

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "googleapiclient.http":
            raise ImportError("missing optional dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)

    with pytest.raises(RuntimeError, match="google-api-python-client"):
        adapter._download_file_bytes(file_id="f1")


def test_download_file_bytes_non_injected_directly_uses_media_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeDownloader:
        def __init__(self, buffer: Any, request: Any) -> None:
            self._buffer = buffer
            self._done = False
            del request

        def next_chunk(self) -> tuple[None, bool]:
            if not self._done:
                self._buffer.write(b"non-injected-downloader")
                self._done = True
                return None, False
            return None, True

    monkeypatch.setitem(
        sys.modules,
        "googleapiclient.http",
        types.SimpleNamespace(MediaIoBaseDownload=_FakeDownloader),
    )

    drive_service = MagicMock()
    drive_service.files.return_value.get_media.return_value = MagicMock()
    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._drive_service = drive_service
    adapter._using_injected_drive_service = False

    assert adapter._download_file_bytes(file_id="f1") == b"non-injected-downloader"
    drive_service.files.return_value.get_media.assert_called_once_with(
        fileId="f1",
        acknowledgeAbuse=True,
    )


def test_download_file_bytes_injected_non_callable_execute_falls_back_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeDownloader:
        def __init__(self, buffer: Any, request: Any) -> None:
            self._buffer = buffer
            self._done = False
            del request

        def next_chunk(self) -> tuple[None, bool]:
            if not self._done:
                self._buffer.write(b"non-callable-execute")
                self._done = True
                return None, False
            return None, True

    monkeypatch.setitem(
        sys.modules,
        "googleapiclient.http",
        types.SimpleNamespace(MediaIoBaseDownload=_FakeDownloader),
    )

    drive_service = MagicMock()
    request = MagicMock()
    request.execute = "not-callable"
    drive_service.files.return_value.get_media.return_value = request
    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._drive_service = drive_service
    adapter._using_injected_drive_service = True

    assert adapter._download_file_bytes(file_id="f1") == b"non-callable-execute"


def test_persist_credentials_writes_token_file(tmp_path: Any) -> None:
    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._token_path = tmp_path / "tokens" / "oauth.json"
    credentials = MagicMock()
    credentials.to_json.return_value = '{"access_token":"abc"}'

    adapter._persist_credentials(credentials)

    assert adapter._token_path.read_text(encoding="utf-8") == '{"access_token":"abc"}'


def test_build_drive_service_importerror_dependencies_raises_runtimeerror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._token_path = MagicMock()
    adapter._oauth_client_secret_path = MagicMock()
    adapter._allow_interactive_auth = False

    import builtins

    real_import = builtins.__import__

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "google.auth.transport.requests":
            raise ImportError("missing deps")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)

    with pytest.raises(RuntimeError, match="requires google-auth"):
        adapter._build_drive_service()


def test_build_drive_service_token_expired_refreshes_and_persists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_calls: list[bool] = []

    class _FakeRequest:
        pass

    def _fake_request() -> _FakeRequest:
        request_calls.append(True)
        return _FakeRequest()

    refreshed_with: list[Any] = []
    fake_credentials = MagicMock()
    fake_credentials.expired = True
    fake_credentials.refresh_token = "refresh-token-value"  # noqa: S105
    fake_credentials.valid = True
    fake_credentials.refresh.side_effect = lambda req: refreshed_with.append(req)

    fake_credentials_cls = types.SimpleNamespace(
        from_authorized_user_file=MagicMock(return_value=fake_credentials)
    )
    fake_build = MagicMock(return_value="drive-service")

    monkeypatch.setitem(
        sys.modules,
        "google.auth.transport.requests",
        types.SimpleNamespace(Request=_fake_request),
    )
    monkeypatch.setitem(
        sys.modules,
        "google.oauth2.credentials",
        types.SimpleNamespace(Credentials=fake_credentials_cls),
    )
    monkeypatch.setitem(
        sys.modules,
        "google_auth_oauthlib.flow",
        types.SimpleNamespace(InstalledAppFlow=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "googleapiclient.discovery",
        types.SimpleNamespace(build=fake_build),
    )

    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._token_path = MagicMock()
    adapter._token_path.exists.return_value = True
    adapter._oauth_client_secret_path = MagicMock()
    adapter._allow_interactive_auth = False
    adapter._persist_credentials = MagicMock()

    built = adapter._build_drive_service()

    assert built == "drive-service"
    assert request_calls
    assert refreshed_with and isinstance(refreshed_with[0], _FakeRequest)
    adapter._persist_credentials.assert_called_once_with(fake_credentials)


def test_build_drive_service_invalid_credentials_and_interactive_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_credentials = MagicMock()
    fake_credentials.expired = False
    fake_credentials.refresh_token = None
    fake_credentials.valid = False

    monkeypatch.setitem(
        sys.modules,
        "google.auth.transport.requests",
        types.SimpleNamespace(Request=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "google.oauth2.credentials",
        types.SimpleNamespace(
            Credentials=types.SimpleNamespace(
                from_authorized_user_file=MagicMock(return_value=fake_credentials)
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "google_auth_oauthlib.flow",
        types.SimpleNamespace(InstalledAppFlow=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "googleapiclient.discovery",
        types.SimpleNamespace(build=MagicMock()),
    )

    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._token_path = MagicMock()
    adapter._token_path.exists.return_value = True
    adapter._oauth_client_secret_path = MagicMock()
    adapter._allow_interactive_auth = False

    with pytest.raises(RuntimeError, match="SKG_GDRIVE_ALLOW_INTERACTIVE_AUTH"):
        adapter._build_drive_service()


def test_build_drive_service_missing_client_secret_file_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "google.auth.transport.requests",
        types.SimpleNamespace(Request=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "google.oauth2.credentials",
        types.SimpleNamespace(
            Credentials=types.SimpleNamespace(from_authorized_user_file=MagicMock())
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "google_auth_oauthlib.flow",
        types.SimpleNamespace(InstalledAppFlow=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "googleapiclient.discovery",
        types.SimpleNamespace(build=MagicMock()),
    )

    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._token_path = MagicMock()
    adapter._token_path.exists.return_value = False
    adapter._oauth_client_secret_path = MagicMock()
    adapter._oauth_client_secret_path.exists.return_value = False
    adapter._oauth_client_secret_path.__str__.return_value = "missing-client.json"
    adapter._allow_interactive_auth = True

    with pytest.raises(FileNotFoundError, match="missing-client.json"):
        adapter._build_drive_service()


def test_build_drive_service_interactive_flow_success_persists_and_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interactive_credentials = MagicMock()
    fake_flow_instance = MagicMock()
    fake_flow_instance.run_local_server.return_value = interactive_credentials
    fake_installed_flow = types.SimpleNamespace(
        from_client_secrets_file=MagicMock(return_value=fake_flow_instance)
    )
    fake_build = MagicMock(return_value="drive-service")

    monkeypatch.setitem(
        sys.modules,
        "google.auth.transport.requests",
        types.SimpleNamespace(Request=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "google.oauth2.credentials",
        types.SimpleNamespace(
            Credentials=types.SimpleNamespace(from_authorized_user_file=MagicMock())
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "google_auth_oauthlib.flow",
        types.SimpleNamespace(InstalledAppFlow=fake_installed_flow),
    )
    monkeypatch.setitem(
        sys.modules,
        "googleapiclient.discovery",
        types.SimpleNamespace(build=fake_build),
    )

    adapter = object.__new__(GoogleDriveObjectStorageAdapter)
    adapter._token_path = MagicMock()
    adapter._token_path.exists.return_value = False
    adapter._oauth_client_secret_path = MagicMock()
    adapter._oauth_client_secret_path.exists.return_value = True
    adapter._allow_interactive_auth = True
    adapter._persist_credentials = MagicMock()

    built = adapter._build_drive_service()

    assert built == "drive-service"
    adapter._persist_credentials.assert_called_once_with(interactive_credentials)
    fake_installed_flow.from_client_secrets_file.assert_called_once()


def test_upload_download_exists_propagate_non_retryable_errors() -> None:
    adapter = _build_adapter(_FakeDriveService())

    adapter._find_file_by_key = MagicMock(side_effect=ValueError("boom"))  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="boom"):
        adapter.download(key="x/y/z.pdf")
    with pytest.raises(ValueError, match="boom"):
        adapter.exists(key="x/y/z.pdf")

    adapter._resolve_folder_path = MagicMock(return_value="folder-001")  # type: ignore[method-assign]
    adapter._build_media_upload = MagicMock(return_value=b"payload")  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="boom"):
        adapter.upload(key="x/y/z.pdf", data=b"payload")
