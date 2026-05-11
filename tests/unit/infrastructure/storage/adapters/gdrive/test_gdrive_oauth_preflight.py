from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.infrastructure.storage.adapters.gdrive.gdrive_oauth_preflight import (
    ensure_gdrive_oauth_token_ready_for_process_pool,
    resolve_interactive_auth_mode,
    run_manual_paste_oauth_flow,
)


def test_preflight_raises_when_token_file_missing(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    secret = tmp_path / "client.json"
    secret.write_text("{}")

    with pytest.raises(RuntimeError, match="token file is missing"):
        ensure_gdrive_oauth_token_ready_for_process_pool(
            token_path=missing,
            oauth_client_secret_path=secret,
            allow_interactive_auth=False,
        )


def test_preflight_raises_when_token_json_unreadable(tmp_path: Path) -> None:
    token = tmp_path / "bad.json"
    token.write_text("not-json")
    secret = tmp_path / "client.json"
    secret.write_text("{}")

    with patch("google.oauth2.credentials.Credentials") as mock_cred_cls:
        mock_cred_cls.from_authorized_user_file.side_effect = ValueError("boom")
        with pytest.raises(RuntimeError, match="unreadable"):
            ensure_gdrive_oauth_token_ready_for_process_pool(
                token_path=token,
                oauth_client_secret_path=secret,
                allow_interactive_auth=False,
            )


def test_preflight_refresh_then_ok(tmp_path: Path) -> None:
    token = tmp_path / "token.json"
    token.write_text("{}")
    secret = tmp_path / "client.json"
    secret.write_text("{}")

    credentials = MagicMock()
    credentials.expired = True
    credentials.refresh_token = "rt"
    credentials.valid = True
    credentials.expiry = None
    credentials.to_json.return_value = '{"refreshed": true}'

    with (
        patch("google.oauth2.credentials.Credentials") as mock_cred_cls,
        patch("google.auth.transport.requests.Request"),
    ):
        mock_cred_cls.from_authorized_user_file.return_value = credentials
        meta = ensure_gdrive_oauth_token_ready_for_process_pool(
            token_path=token,
            oauth_client_secret_path=secret,
            allow_interactive_auth=False,
        )

    credentials.refresh.assert_called_once()
    assert token.read_text() == '{"refreshed": true}'
    assert meta["oauth_refreshed"] is True
    assert meta["interactive_auth_used"] is False


def test_preflight_fails_non_interactive_when_still_invalid(tmp_path: Path) -> None:
    token = tmp_path / "token.json"
    token.write_text("{}")
    secret = tmp_path / "client.json"
    secret.write_text("{}")

    credentials = MagicMock()
    credentials.expired = False
    credentials.refresh_token = None
    credentials.valid = False

    with patch("google.oauth2.credentials.Credentials") as mock_cred_cls:
        mock_cred_cls.from_authorized_user_file.return_value = credentials
        with pytest.raises(RuntimeError, match="non-interactively"):
            ensure_gdrive_oauth_token_ready_for_process_pool(
                token_path=token,
                oauth_client_secret_path=secret,
                allow_interactive_auth=False,
            )


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ensure_gdrive_oauth_token_ready_for_process_pool"
)
def test_pdf_parsing_flow_process_pool_gdrive_calls_oauth_preflight(
    mock_preflight: MagicMock,
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
) -> None:
    from skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow import (
        PdfParsingWorkflow,
    )

    runtime_config = MagicMock()
    runtime_config.storage.backend = "local"
    runtime_config.storage.local.root_dir = "data/02_interim/object_storage"
    runtime_config.stages.artifact.pdf_parsing.model_dump.return_value = {
        "batch_size": 25,
        "workers": 2,
        "concurrency_batch_size": 2,
        "docling_concurrency_mode": "process_pool_safe",
        "docling_max_workers": 4,
        "process_start_method": "spawn",
        "process_task_timeout_seconds": 180.0,
        "parse_parts": ["p1", "rest"],
        "parser_engine": "docling",
        "do_ocr": False,
        "do_table_structure": True,
        "storage_path_template": (
            "{database_name}/{primary_source}/{venue_name}/{venue_track}/"
            "{publication_year}/{paper_id}"
        ),
    }
    runtime_config.mongodb.database = "skg_pipeline"

    paper_repo = MagicMock()
    raw_repo = MagicMock()

    def _paper_projection(pid: str) -> dict:
        return {
            "paper_id": pid,
            "core": {
                "primary_source": "openreview",
                "venue": {"name": "NeurIPS", "track": "main"},
                "publication_year": 2025,
            },
            "artifacts": {"pdf": {"metadata": {"split_mode": "multi_page"}}},
        }

    def _row(pid: str) -> dict:
        return {
            "paper_id": pid,
            "core": {
                "primary_source": "openreview",
                "venue": {"name": "NeurIPS", "track": "main"},
                "publication_year": 2025,
            },
            "artifacts": {"pdf": {"metadata": {"split_mode": "multi_page"}}},
            "_id": f"oid_{pid}",
        }

    paper_repo.find_projection_page.side_effect = [
        [_row("paper_1"), _row("paper_2")],
        [],
    ]

    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    ipc = {
        "backend": "gdrive",
        "oauth_client_secret_path": "/secrets/client.json",
        "folder_id": "folder",
        "token_path": "/tokens/oauth.json",
        "allow_interactive_auth": False,
    }
    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    futures: list[MagicMock] = []
    for pid in ("paper_1", "paper_2"):
        future = MagicMock()
        future.result.return_value = {
            "paper_id": pid,
            "projection": workflow._projection_to_worker_payload(_row(pid)),
            "response_id": workflow._response_id(job_id="job_g", paper_id=pid),
            "is_success": True,
            "artifact_payload": {"artifact_id": f"markdown_{pid}", "artifact_type": "markdown"},
            "raw_payload": {"effective_parts": ["p1"], "total_parse_duration_ms": 1},
            "error_details": None,
        }
        future.done.return_value = True
        futures.append(future)
    executor.submit.side_effect = futures

    with patch.object(workflow, "_ipc_storage_spec", return_value=ipc):
        with patch(
            "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.as_completed",
            return_value=futures,
        ):
            workflow.execute(job_id="job_g", run_id="run_g", config={})

    mock_preflight.assert_called_once_with(
        token_path="/tokens/oauth.json",
        oauth_client_secret_path="/secrets/client.json",
        allow_interactive_auth=False,
    )


def test_resolve_interactive_auth_mode_defaults_to_local_server() -> None:
    assert resolve_interactive_auth_mode(env={}) == "local_server"
    assert resolve_interactive_auth_mode(env={"SKG_GDRIVE_INTERACTIVE_AUTH_MODE": ""}) == "local_server"


def test_resolve_interactive_auth_mode_reads_env_manual_paste() -> None:
    assert (
        resolve_interactive_auth_mode(env={"SKG_GDRIVE_INTERACTIVE_AUTH_MODE": "manual_paste"})
        == "manual_paste"
    )
    assert (
        resolve_interactive_auth_mode(env={"SKG_GDRIVE_INTERACTIVE_AUTH_MODE": " MANUAL_PASTE  "})
        == "manual_paste"
    )


def test_resolve_interactive_auth_mode_unknown_value_falls_back() -> None:
    assert (
        resolve_interactive_auth_mode(env={"SKG_GDRIVE_INTERACTIVE_AUTH_MODE": "qr_code"})
        == "local_server"
    )


def test_resolve_interactive_auth_mode_explicit_arg_wins_over_env() -> None:
    assert (
        resolve_interactive_auth_mode(
            "local_server",
            env={"SKG_GDRIVE_INTERACTIVE_AUTH_MODE": "manual_paste"},
        )
        == "local_server"
    )


def test_run_manual_paste_oauth_flow_prints_url_and_uses_input(tmp_path: Path) -> None:
    secret = tmp_path / "client.json"
    secret.write_text("{}")

    fake_flow = MagicMock()
    fake_flow.authorization_url.return_value = ("https://accounts.example/oauth?state=abc&code=", "state-x")
    fake_flow.credentials = MagicMock()

    printed_lines: list[str] = []

    def _capture_print(*args: object, **_: object) -> None:
        printed_lines.append(" ".join(str(a) for a in args))

    redirect_url = "http://localhost:8080/?state=abc&code=AUTHCODE"

    with patch(
        "google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file",
        return_value=fake_flow,
    ):
        creds = run_manual_paste_oauth_flow(
            client_secret_path=secret,
            scopes=("https://www.googleapis.com/auth/drive",),
            input_fn=lambda _prompt: redirect_url,
            print_fn=_capture_print,
        )

    assert creds is fake_flow.credentials
    fake_flow.fetch_token.assert_called_once_with(authorization_response=redirect_url)
    fake_flow.authorization_url.assert_called_once()
    auth_url_call_kwargs = fake_flow.authorization_url.call_args.kwargs
    assert auth_url_call_kwargs["prompt"] == "consent"
    assert auth_url_call_kwargs["access_type"] == "offline"

    printed_blob = "\n".join(printed_lines)
    assert "https://accounts.example/oauth" in printed_blob
    assert "Redirect" in printed_blob or "redirect" in printed_blob


def test_preflight_manual_paste_mode_when_token_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When env selects manual_paste, preflight must call the manual flow (no local browser)."""

    token = tmp_path / "token.json"
    token.write_text("{}")
    secret = tmp_path / "client.json"
    secret.write_text("{}")

    monkeypatch.setenv("SKG_GDRIVE_INTERACTIVE_AUTH_MODE", "manual_paste")

    invalid_credentials = MagicMock()
    invalid_credentials.expired = False
    invalid_credentials.refresh_token = None
    invalid_credentials.valid = False

    refreshed_credentials = MagicMock()
    refreshed_credentials.valid = True
    refreshed_credentials.expiry = None
    refreshed_credentials.to_json.return_value = '{"manual_paste": true}'

    manual_flow_mock = MagicMock(return_value=refreshed_credentials)

    with (
        patch("google.oauth2.credentials.Credentials") as mock_cred_cls,
        patch(
            "skg_pipeline.infrastructure.storage.adapters.gdrive.gdrive_oauth_preflight."
            "run_manual_paste_oauth_flow",
            manual_flow_mock,
        ),
        patch("google_auth_oauthlib.flow.InstalledAppFlow") as mock_installed_app_flow_cls,
    ):
        mock_cred_cls.from_authorized_user_file.return_value = invalid_credentials
        meta = ensure_gdrive_oauth_token_ready_for_process_pool(
            token_path=token,
            oauth_client_secret_path=secret,
            allow_interactive_auth=True,
        )

    manual_flow_mock.assert_called_once()
    # local_server path must NOT be touched in manual_paste mode
    assert not mock_installed_app_flow_cls.from_client_secrets_file.called
    assert token.read_text() == '{"manual_paste": true}'
    assert meta["oauth_refreshed"] is True
    assert meta["interactive_auth_used"] is True
    assert meta["interactive_auth_mode"] == "manual_paste"


def test_preflight_local_server_mode_default_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression guard: when env is unset, preflight uses InstalledAppFlow.run_local_server."""

    token = tmp_path / "token.json"
    token.write_text("{}")
    secret = tmp_path / "client.json"
    secret.write_text("{}")

    monkeypatch.delenv("SKG_GDRIVE_INTERACTIVE_AUTH_MODE", raising=False)

    invalid_credentials = MagicMock()
    invalid_credentials.expired = False
    invalid_credentials.refresh_token = None
    invalid_credentials.valid = False

    refreshed_credentials = MagicMock()
    refreshed_credentials.valid = True
    refreshed_credentials.expiry = None
    refreshed_credentials.to_json.return_value = '{"local_server": true}'

    fake_installed_flow = MagicMock()
    fake_installed_flow.run_local_server.return_value = refreshed_credentials

    with (
        patch("google.oauth2.credentials.Credentials") as mock_cred_cls,
        patch("google_auth_oauthlib.flow.InstalledAppFlow") as mock_installed_app_flow_cls,
        patch(
            "skg_pipeline.infrastructure.storage.adapters.gdrive.gdrive_oauth_preflight."
            "run_manual_paste_oauth_flow"
        ) as mock_manual_flow,
    ):
        mock_cred_cls.from_authorized_user_file.return_value = invalid_credentials
        mock_installed_app_flow_cls.from_client_secrets_file.return_value = fake_installed_flow
        meta = ensure_gdrive_oauth_token_ready_for_process_pool(
            token_path=token,
            oauth_client_secret_path=secret,
            allow_interactive_auth=True,
        )

    fake_installed_flow.run_local_server.assert_called_once_with(port=0)
    assert not mock_manual_flow.called
    assert meta["interactive_auth_used"] is True
    assert meta["interactive_auth_mode"] == "local_server"
