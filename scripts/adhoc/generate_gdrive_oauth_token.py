"""Generate a Google Drive OAuth authorized-user token JSON for local/Kaggle use.

Usage examples:
  uv run python scripts/adhoc/generate_gdrive_oauth_token.py \
    --client-secret-path /abs/path/client_secret.json \
    --auth-mode local_server

  uv run python scripts/adhoc/generate_gdrive_oauth_token.py \
    --client-id "<id>.apps.googleusercontent.com" \
    --client-secret "<secret>" \
    --auth-mode manual_paste
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from google_auth_oauthlib.flow import InstalledAppFlow

DEFAULT_SCOPE = "https://www.googleapis.com/auth/drive"
DEFAULT_TOKEN_OUTPUT = Path("checkpoints/gdrive/oauth_token.json")
DEFAULT_REDIRECT_URI = "http://localhost:8080"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate gdrive oauth_token.json with interactive OAuth flow."
    )
    parser.add_argument(
        "--client-secret-path",
        default=os.environ.get("SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH", "").strip(),
        help=(
            "Path to OAuth client secret JSON (downloaded from Google Cloud). "
            "Defaults to env SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH."
        ),
    )
    parser.add_argument(
        "--client-id",
        default=os.environ.get("SKG_GDRIVE_CLIENT_ID", "").strip(),
        help="OAuth client ID for installed app flow (optional if --client-secret-path is provided).",
    )
    parser.add_argument(
        "--client-secret",
        default=os.environ.get("SKG_GDRIVE_CLIENT_SECRET", "").strip(),
        help="OAuth client secret (optional if --client-secret-path is provided).",
    )
    parser.add_argument(
        "--auth-mode",
        choices=("local_server", "manual_paste"),
        default="local_server",
        help="OAuth interaction mode. Use manual_paste for headless terminals.",
    )
    parser.add_argument(
        "--token-output",
        default=str(DEFAULT_TOKEN_OUTPUT),
        help=f"Output token path (default: {DEFAULT_TOKEN_OUTPUT}).",
    )
    parser.add_argument(
        "--scope",
        action="append",
        default=[],
        help=f"OAuth scope (can be repeated). Default: {DEFAULT_SCOPE}",
    )
    return parser.parse_args()


def _build_flow(args: argparse.Namespace, scopes: list[str]) -> InstalledAppFlow:
    secret_path = Path(str(args.client_secret_path).strip()) if args.client_secret_path else None
    if secret_path and secret_path.exists():
        return InstalledAppFlow.from_client_secrets_file(str(secret_path), scopes=scopes)

    client_id = str(args.client_id).strip()
    client_secret = str(args.client_secret).strip()
    if client_id and client_secret:
        client_config: dict[str, Any] = {
            "installed": {
                "client_id": client_id,
                "client_secret": client_secret,
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
                "redirect_uris": [DEFAULT_REDIRECT_URI, "http://localhost"],
            }
        }
        return InstalledAppFlow.from_client_config(client_config, scopes=scopes)

    raise SystemExit(
        "Cannot resolve OAuth client credentials. Provide either:\n"
        "  1) --client-secret-path /path/client_secret.json\n"
        "  2) --client-id ... --client-secret ...\n"
        "Or set env SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH."
    )


def _run_manual_paste(flow: InstalledAppFlow) -> Any:
    flow.redirect_uri = DEFAULT_REDIRECT_URI
    auth_url, _ = flow.authorization_url(
        prompt="consent",
        access_type="offline",
        include_granted_scopes="true",
    )
    print("=" * 70, flush=True)
    print("Open this URL in your browser and complete Google consent:", flush=True)
    print(auth_url, flush=True)
    print(
        "After consent, browser redirects to localhost URL and may fail to load. "
        "Copy FULL URL from address bar and paste below.",
        flush=True,
    )
    print("=" * 70, flush=True)
    redirect_response = input("Redirect URL: ").strip()
    flow.fetch_token(authorization_response=redirect_response)
    return flow.credentials


def main() -> int:
    args = _parse_args()
    scopes = args.scope or [DEFAULT_SCOPE]
    flow = _build_flow(args, scopes=scopes)

    if args.auth_mode == "manual_paste":
        credentials = _run_manual_paste(flow)
    else:
        credentials = flow.run_local_server(port=0)

    token_output = Path(args.token_output).expanduser().resolve()
    token_output.parent.mkdir(parents=True, exist_ok=True)
    token_output.write_text(credentials.to_json(), encoding="utf-8")
    token_output.chmod(0o600)

    # Print a compact, non-sensitive summary.
    payload = json.loads(token_output.read_text(encoding="utf-8"))
    expiry = payload.get("expiry")
    has_refresh = bool(payload.get("refresh_token"))
    print(f"\nSaved token to: {token_output}")
    print(f"Has refresh_token: {has_refresh}")
    print(f"Expiry (access token): {expiry}")
    print(
        "\nNext step (Linux) to create Kaggle secret value:\n"
        f"  base64 -w0 < \"{token_output}\""
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
