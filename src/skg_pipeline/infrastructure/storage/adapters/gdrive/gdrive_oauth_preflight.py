"""Parent-process Google Drive OAuth checks before multiprocess storage I/O."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from skg_pipeline.infrastructure.logging import build_event_extra, get_logger

logger = get_logger(__name__)

_GDRIVE_SCOPES = ("https://www.googleapis.com/auth/drive",)
_HEADLESS_REDIRECT_URI = "http://localhost:8080"

InteractiveAuthMode = Literal["local_server", "manual_paste"]


def resolve_interactive_auth_mode(
    explicit_mode: InteractiveAuthMode | None = None,
    *,
    env: "os._Environ[str] | dict[str, str] | None" = None,
) -> InteractiveAuthMode:
    """Resolve interactive OAuth flow style.

    Priority: explicit kwarg > ``SKG_GDRIVE_INTERACTIVE_AUTH_MODE`` env > ``local_server``.
    Unknown values fall back to ``local_server`` so non-Kaggle hosts behave as before.
    """
    if explicit_mode is not None:
        return explicit_mode
    raw = ((env if env is not None else os.environ).get("SKG_GDRIVE_INTERACTIVE_AUTH_MODE", "")
           or "").strip().lower()
    if raw == "manual_paste":
        return "manual_paste"
    return "local_server"


def run_manual_paste_oauth_flow(
    *,
    client_secret_path: str | Path,
    scopes: list[str] | tuple[str, ...] = _GDRIVE_SCOPES,
    redirect_uri: str = _HEADLESS_REDIRECT_URI,
    input_fn: "Any" = input,
    print_fn: "Any" = print,
) -> Any:
    """Run a headless OAuth flow that prints the auth URL and reads the redirect URL via stdin.

    Suitable for environments without a browser (Kaggle notebooks, CI shells). The user
    opens the URL on a separate browser, grants access, then copies the resulting
    redirect URL (which fails to load — that is expected) and pastes it here.
    """
    from google_auth_oauthlib.flow import InstalledAppFlow

    flow = InstalledAppFlow.from_client_secrets_file(
        str(client_secret_path),
        scopes=list(scopes),
    )
    flow.redirect_uri = redirect_uri
    auth_url, _ = flow.authorization_url(
        prompt="consent",
        access_type="offline",
        include_granted_scopes="true",
    )
    print_fn("=" * 70, flush=True)
    print_fn("GDrive OAuth required — open this URL in YOUR browser:", flush=True)
    print_fn(auth_url, flush=True)
    print_fn(
        f"After granting access, the browser will be redirected to {redirect_uri}/?...",
        flush=True,
    )
    print_fn(
        "That page will FAIL to load (no localhost server here). That is expected.",
        flush=True,
    )
    print_fn(
        "Copy the FULL URL from the browser address bar (with ?state=...&code=...) and paste:",
        flush=True,
    )
    print_fn("=" * 70, flush=True)
    redirect_response = str(input_fn("Redirect URL: ")).strip()
    flow.fetch_token(authorization_response=redirect_response)
    return flow.credentials


def ensure_gdrive_oauth_token_ready_for_process_pool(
    *,
    token_path: str | Path,
    oauth_client_secret_path: str | Path,
    allow_interactive_auth: bool,
    interactive_auth_mode: InteractiveAuthMode | None = None,
) -> dict[str, Any]:
    """Load (and if needed refresh) the on-disk OAuth token once in the parent process.

    Intended for ``docling_concurrency_mode=process_pool_safe`` with GDrive: children rebuild
    adapters from the same ``token_path``; refreshing here reduces parallel refresh contention.

    Does not start interactive browser flows when ``allow_interactive_auth`` is false.

    The interactive flow style is controlled by ``interactive_auth_mode`` (or env
    ``SKG_GDRIVE_INTERACTIVE_AUTH_MODE``):
    - ``"local_server"`` (default): opens local browser, binds ``http://localhost:<port>``.
      Suitable for workstations.
    - ``"manual_paste"``: prints the authorization URL and reads the redirect URL via
      ``input()``. Suitable for headless environments such as Kaggle notebooks.

    Raises:
        RuntimeError: Token file missing, unreadable, or cannot be made valid without
            interactive OAuth (when ``allow_interactive_auth`` is false).

    Returns:
        JSON-friendly metadata for structured logs (no secrets).
    """
    path = Path(token_path)
    secret_path = Path(oauth_client_secret_path)
    resolved_auth_mode = resolve_interactive_auth_mode(interactive_auth_mode)

    if not path.exists():
        raise RuntimeError(
            f"GDrive OAuth token file is missing at {path}. "
            "process_pool_safe with backend gdrive requires a persisted token before worker "
            "processes start. Create one with interactive auth outside the pool (e.g. "
            "serial_safe run or a small auth helper), then retry. See runbook: "
            "docs/governance/operations/pdf-parsing-gdrive-multiprocess-runbook.md"
        )

    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:  # pragma: no cover - optional stack
        raise RuntimeError(
            "GDrive OAuth preflight requires google-auth and google-auth-oauthlib."
        ) from exc

    try:
        credentials = Credentials.from_authorized_user_file(str(path), list(_GDRIVE_SCOPES))
    except Exception as exc:
        raise RuntimeError(
            f"GDrive OAuth token at {path} is unreadable or not valid authorized-user JSON."
        ) from exc

    refreshed = False
    if credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
        refreshed = True
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(credentials.to_json(), encoding="utf-8")

    interactive_used = False
    if not credentials.valid:
        if not allow_interactive_auth:
            raise RuntimeError(
                "GDrive OAuth token is invalid or expired and cannot be refreshed non-interactively "
                "(SKG_GDRIVE_ALLOW_INTERACTIVE_AUTH disabled or no refresh_token). "
                "Fix the token file or run a one-time interactive auth outside process_pool_safe. "
                "Runbook: docs/governance/operations/pdf-parsing-gdrive-multiprocess-runbook.md"
            )
        if not secret_path.exists():
            raise RuntimeError(
                f"GDrive OAuth client secret file not found at {secret_path}; "
                "cannot perform interactive token acquisition before process pool starts."
            )
        if resolved_auth_mode == "manual_paste":
            credentials = run_manual_paste_oauth_flow(
                client_secret_path=secret_path,
                scopes=_GDRIVE_SCOPES,
            )
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(secret_path),
                scopes=list(_GDRIVE_SCOPES),
            )
            credentials = flow.run_local_server(port=0)
        interactive_used = True
        refreshed = True
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(credentials.to_json(), encoding="utf-8")

    if not credentials.valid:
        raise RuntimeError(
            "GDrive OAuth token remained invalid after preflight refresh/interactive step."
        )

    expiry = getattr(credentials, "expiry", None)
    expiry_iso = expiry.isoformat() if expiry is not None else None

    logger.info(
        "gdrive oauth preflight completed before pdf_parsing process pool.",
        extra=build_event_extra(
            event="stage4_pdf_parsing_gdrive_oauth_preflight_ok",
            status="completed",
            token_path=str(path),
            oauth_refreshed=refreshed,
            interactive_auth_used=interactive_used,
            interactive_auth_mode=resolved_auth_mode if interactive_used else None,
            credential_expiry=expiry_iso,
        ),
    )

    if refreshed:
        logger.warning(
            "GDrive OAuth token was refreshed in the parent before process pool spawn; "
            "ensure no other pipeline processes write the same token_path concurrently.",
            extra=build_event_extra(
                event="stage4_pdf_parsing_gdrive_oauth_preflight_refreshed",
                status="warning",
                token_path=str(path),
            ),
        )

    return {
        "oauth_refreshed": refreshed,
        "interactive_auth_used": interactive_used,
        "interactive_auth_mode": resolved_auth_mode if interactive_used else None,
        "credential_expiry": expiry_iso,
    }
