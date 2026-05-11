#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./teardown.sh <VPS_IP> <SSH_KEY_PATH> [--prune-volumes]
  DEPLOY_SSH_USER=<user> ./teardown.sh <VPS_IP> <SSH_KEY_PATH> [--prune-volumes]
  ./teardown.sh --help

Actions:
  - SSH into VPS
  - Run docker compose down in ~/llm-server
  - Optionally remove model cache volume when --prune-volumes is set
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage >&2
  exit 1
fi

VPS_IP="$1"
SSH_KEY_PATH="$2"
PRUNE_VOLUMES="false"
REMOTE_USER="${DEPLOY_SSH_USER:-ubuntu}"

if [[ $# -eq 3 ]]; then
  if [[ "$3" != "--prune-volumes" ]]; then
    usage >&2
    exit 1
  fi
  PRUNE_VOLUMES="true"
fi

if [[ ! -f "${SSH_KEY_PATH}" ]]; then
  printf 'ERROR: SSH key file not found: %s\n' "${SSH_KEY_PATH}" >&2
  exit 1
fi

SSH_OPTS=(
  -i "${SSH_KEY_PATH}"
  -o BatchMode=yes
  -o ConnectTimeout=10
  -o StrictHostKeyChecking=accept-new
)

printf 'Teardown target: %s\n' "${VPS_IP}"
printf 'SSH user: %s\n' "${REMOTE_USER}"
printf 'Prune volumes: %s\n' "${PRUNE_VOLUMES}"
printf 'Stopping compose stack in ~/llm-server...\n'

if ! ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${VPS_IP}" "set -euo pipefail; if [[ ! -d ~/llm-server ]]; then echo 'ERROR: ~/llm-server not found' >&2; exit 1; fi; cd ~/llm-server; docker compose down"; then
  printf 'ERROR: Failed to run docker compose down on %s\n' "${VPS_IP}" >&2
  exit 1
fi

if [[ "${PRUNE_VOLUMES}" == "true" ]]; then
  printf 'Removing model cache volume (if present)...\n'
  if ! ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${VPS_IP}" "set -euo pipefail; docker volume rm llm-server_hf_cache >/dev/null 2>&1 || true"; then
    printf 'ERROR: Failed while pruning volumes on %s\n' "${VPS_IP}" >&2
    exit 1
  fi
fi

printf 'Teardown completed successfully for %s\n' "${VPS_IP}"
