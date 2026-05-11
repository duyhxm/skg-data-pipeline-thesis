#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_ENV_FILE="${SCRIPT_DIR}/.env"
DEFAULT_MODELS_FILE="${SCRIPT_DIR}/models.yaml"

VPS_IP=""
SSH_KEY_PATH=""
ENV_FILE="$DEFAULT_ENV_FILE"
MODELS_FILE="$DEFAULT_MODELS_FILE"
REMOTE_DIR="~/llm-server"
REMOTE_USER="${DEPLOY_SSH_USER:-}"

TMP_DIR=""
GENERATED_COMPOSE=""
GENERATED_LITELLM=""
MODEL_NAMES=""
PRIMARY_MODEL=""
DEPLOY_STARTED=0
GPU_BACKEND=""
MODEL_FILTER=()
AUTO_MODELS_FILE=""
SMI_OUT=""

usage() {
  cat <<'EOF'
Usage:
  ./deploy.sh <VPS_IP> [SSH_KEY_PATH] [--env-file .env] [--models-file models.yaml]

Arguments:
  VPS_IP         Public IP of the target VPS.
  SSH_KEY_PATH   Optional path to private SSH key used for remote access.
                 If omitted, deploy.sh auto-detects from:
                   1) DEPLOY_SSH_KEY_PATH env var
                   2) ~/.ssh/id_ed25519
                   3) ~/.ssh/id_rsa

Options:
  --env-file     Path to environment file (default: deploy/llm-server/.env)
  --models-file  Path to models registry file (default: deploy/llm-server/models.yaml)
  --gpu-backend  GPU backend: nvidia (default) or rocm (AMD). Auto-detected if omitted.
  --model        Model name to deploy (can be repeated). If omitted, only enabled models deploy.
  -h, --help     Show this help message.
EOF
}

log() {
  printf '[deploy] %s\n' "$1"
}

phase() {
  printf '\n========== %s ==========\n' "$1"
}

fail() {
  printf '[deploy] ERROR: %s\n' "$1" >&2
  exit 1
}

cleanup_local() {
  if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup_local EXIT

mask_secret() {
  local value="${1:-}"
  if [[ -z "$value" ]]; then
    printf '<empty>'
    return
  fi
  local length=${#value}
  if (( length <= 8 )); then
    printf '%s****' "${value:0:2}"
    return
  fi
  printf '%s****%s' "${value:0:7}" "${value: -4}"
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || fail "Missing required command: $1"
}

run_ssh() {
  local remote_cmd="$1"
  ssh \
    -o BatchMode=yes \
    -o StrictHostKeyChecking=accept-new \
    -i "$SSH_KEY_PATH" \
    "${REMOTE_USER}@${VPS_IP}" \
    "$remote_cmd"
}

run_scp() {
  local src="$1"
  local dest="$2"
  scp \
    -o BatchMode=yes \
    -o StrictHostKeyChecking=accept-new \
    -i "$SSH_KEY_PATH" \
    "$src" \
    "${REMOTE_USER}@${VPS_IP}:$dest"
}

rollback_compose() {
  if [[ $DEPLOY_STARTED -eq 1 ]]; then
    log "Rolling back compose stack..."
    run_ssh "cd ${REMOTE_DIR} && docker compose down" || true
  fi
}

parse_args() {
  if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
  fi
  if [[ $# -lt 1 ]]; then
    usage
    exit 1
  fi

  VPS_IP="$1"
  shift 1

  if [[ $# -gt 0 && "$1" != --* ]]; then
    SSH_KEY_PATH="$1"
    shift 1
  fi

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --env-file)
        [[ $# -ge 2 ]] || fail "--env-file requires a value"
        ENV_FILE="$2"
        shift 2
        ;;
      --models-file)
        [[ $# -ge 2 ]] || fail "--models-file requires a value"
        MODELS_FILE="$2"
        shift 2
        ;;
      --gpu-backend)
        [[ $# -ge 2 ]] || fail "--gpu-backend requires a value (nvidia|rocm)"
        GPU_BACKEND="$2"
        shift 2
        ;;
      --model)
        [[ $# -ge 2 ]] || fail "--model requires a value"
        MODEL_FILTER+=("--model" "$2")
        shift 2
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        fail "Unknown argument: $1"
        ;;
    esac
  done
}

resolve_ssh_key_path() {
  if [[ -n "$SSH_KEY_PATH" ]]; then
    return
  fi

  local candidates=()
  if [[ -n "${DEPLOY_SSH_KEY_PATH:-}" ]]; then
    candidates+=("${DEPLOY_SSH_KEY_PATH}")
  fi
  candidates+=("$HOME/.ssh/id_ed25519" "$HOME/.ssh/id_rsa")

  local key
  for key in "${candidates[@]}"; do
    if [[ -r "$key" ]]; then
      SSH_KEY_PATH="$key"
      log "Using SSH key: $SSH_KEY_PATH"
      return
    fi
  done

  fail "Could not resolve SSH key. Pass SSH_KEY_PATH arg or set DEPLOY_SSH_KEY_PATH."
}

detect_remote_user() {
  if [[ -n "$REMOTE_USER" ]]; then
    log "Using remote SSH user from DEPLOY_SSH_USER: $REMOTE_USER"
    return
  fi

  local candidate
  for candidate in ubuntu root; do
    if ssh \
      -o BatchMode=yes \
      -o StrictHostKeyChecking=accept-new \
      -o ConnectTimeout=8 \
      -i "$SSH_KEY_PATH" \
      "${candidate}@${VPS_IP}" \
      "echo connected >/dev/null" >/dev/null 2>&1; then
      REMOTE_USER="$candidate"
      log "Auto-detected remote SSH user: $REMOTE_USER"
      return
    fi
  done

  fail "Could not authenticate via SSH as 'ubuntu' or 'root'. Set DEPLOY_SSH_USER explicitly."
}

detect_gpu_backend() {
  if [[ -n "$GPU_BACKEND" ]]; then
    log "Using GPU backend from --gpu-backend flag: $GPU_BACKEND"
    return
  fi
  log "Auto-detecting GPU backend from remote host..."
  local vendor
  vendor="$(run_ssh "lspci -nn 2>/dev/null | grep -iE 'vga|3d|display' | grep -ioE 'nvidia|amd' | head -1 | tr '[:upper:]' '[:lower:]'" 2>/dev/null || true)"
  if [[ -z "$vendor" ]]; then
    log "lspci did not match; checking SMI tools..."
    if run_ssh "command -v nvidia-smi >/dev/null 2>&1" 2>/dev/null; then
      vendor="nvidia"
    elif run_ssh "command -v rocm-smi >/dev/null 2>&1" 2>/dev/null; then
      vendor="rocm"
    fi
  fi
  if [[ -z "$vendor" ]]; then
    log "Warning: Could not detect GPU backend. Defaulting to nvidia."
    vendor="nvidia"
  fi
  GPU_BACKEND="$vendor"
  log "GPU backend: $GPU_BACKEND"
}

validate_inputs() {
  resolve_ssh_key_path
  [[ -r "$SSH_KEY_PATH" ]] || fail "SSH key is missing or not readable: $SSH_KEY_PATH"
  [[ -r "$ENV_FILE" ]] || fail "Env file is missing or not readable: $ENV_FILE"
  [[ -r "$MODELS_FILE" ]] || fail "Models file is missing or not readable: $MODELS_FILE"
  need_cmd ssh
  need_cmd scp
  need_cmd uv

  # Local generation prerequisites.
  [[ -r "${SCRIPT_DIR}/scripts/generate_compose.py" ]] || fail "Missing script: scripts/generate_compose.py"
  [[ -r "${SCRIPT_DIR}/scripts/estimate_vram.py" ]] || fail "Missing script: scripts/estimate_vram.py"
  [[ -r "${SCRIPT_DIR}/scripts/setup_firewall.sh" ]] || fail "Missing script: scripts/setup_firewall.sh"
}

load_local_metadata() {
  local metadata
  local effective_models="${AUTO_MODELS_FILE:-$MODELS_FILE}"
  metadata="$(
    uv run python - <<'PY' "$effective_models"
import sys
from pathlib import Path
import yaml

path = Path(sys.argv[1])
data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
models = data.get("models") or []
names = [str(item.get("name", "unknown")) for item in models]
if not names:
    raise SystemExit("No models found in models file.")
print(",".join(names))
PY
  )"
  PRIMARY_MODEL="${metadata%%,*}"
  MODEL_NAMES="${metadata//,/, }"
}

phase1_preflight() {
  phase "Phase 1/6 - Pre-flight Checks"
  log "Checking SSH connectivity..."
  run_ssh "echo connected >/dev/null"

  log "Querying remote GPU VRAM..."
  if [[ "$GPU_BACKEND" == "rocm" ]]; then
    SMI_OUT="$(run_ssh "rocm-smi --showmeminfo vram 2>/dev/null | grep 'VRAM Total Memory (B)' | awk '{print \$NF}'" 2>/dev/null)" \
      || fail "Unable to query rocm-smi on remote host. Ensure AMD ROCm drivers are installed."
  else
    SMI_OUT="$(run_ssh "nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits")" \
      || fail "Unable to query nvidia-smi on remote host. Ensure GPU drivers are installed."
  fi

  if [[ -z "$SMI_OUT" ]]; then
    fail "Remote GPU query returned empty output."
  fi

  log "Running VRAM requirement check..."
  local vram_report
  if ! vram_report="$(uv run python "${SCRIPT_DIR}/scripts/estimate_vram.py" "$MODELS_FILE" --nvidia-smi-text "$SMI_OUT" --gpu-backend "$GPU_BACKEND" 2>&1)"; then
    printf '%s\n' "$vram_report" >&2
    fail "VRAM pre-flight check failed."
  fi
  printf '%s\n' "$vram_report"
}

phase1_5_autoconfig() {
  phase "Phase 1.5/7 - Auto-Configure vLLM Parameters"
  log "Running auto-config for GPU backend: ${GPU_BACKEND}"

  # Ensure a temporary directory exists for the auto-generated models file.
  if [[ -z "$TMP_DIR" ]]; then
    TMP_DIR="$(mktemp -d)"
  fi

  # smi_out must contain the VRAM total in bytes (ROCm) or MiB (NVIDIA).
  local vram_bytes="$SMI_OUT"
  if [[ "$GPU_BACKEND" == "nvidia" ]]; then
    # nvidia-smi returns MiB → convert to bytes
    vram_bytes=$(( SMI_OUT * 1024 * 1024 ))
  fi

  log "VRAM total: ${vram_bytes} bytes"

  AUTO_MODELS_FILE="${TMP_DIR}/models.auto.yaml"

  if ! uv run python "${SCRIPT_DIR}/scripts/auto_config_vllm.py" \
    --models-file "$MODELS_FILE" \
    --vram-total-bytes "$vram_bytes" \
    --gpu-backend "$GPU_BACKEND" \
    --kv-cache-dtype fp8 \
    --output-overrides "$AUTO_MODELS_FILE" 2>&1; then
    log "Warning: Auto-config failed. Falling back to original models.yaml."
    AUTO_MODELS_FILE="$MODELS_FILE"
  else
    log "Auto-config completed successfully."
    log "Using auto-configured models file."
  fi
}

phase2_prerequisites() {
  phase "Phase 2/6 - Remote Prerequisites"
  log "Installing and configuring Docker (idempotent)..."
  run_ssh "GPU_BACKEND='${GPU_BACKEND}' bash -s" <<'EOF'
set -euo pipefail

if ! command -v sudo >/dev/null 2>&1; then
  echo "sudo is required on remote host." >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive

# Install Docker (common to all GPU backends)
if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y ca-certificates curl gnupg lsb-release
  sudo install -m 0755 -d /etc/apt/keyrings
  if [[ ! -f /etc/apt/keyrings/docker.gpg ]]; then
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
      | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
    sudo chmod a+r /etc/apt/keyrings/docker.gpg
  fi
  source /etc/os-release
  echo \
    "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
    ${VERSION_CODENAME} stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update -y
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
fi

# Backend-specific GPU runtime
if [[ "$GPU_BACKEND" == "nvidia" ]]; then
  echo "Configuring NVIDIA Container Toolkit..."
  if ! command -v nvidia-ctk >/dev/null 2>&1; then
    distribution=$(. /etc/os-release; echo "${ID}${VERSION_ID}")
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL "https://nvidia.github.io/libnvidia-container/${distribution}/libnvidia-container.list" \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    sudo apt-get update -y
    sudo apt-get install -y nvidia-container-toolkit
  fi
  sudo nvidia-ctk runtime configure --runtime=docker >/dev/null
elif [[ "$GPU_BACKEND" == "rocm" ]]; then
  echo "Verifying AMD ROCm GPU access..."
  if ! command -v rocm-smi >/dev/null 2>&1; then
    echo "Warning: rocm-smi not found. AMD ROCm drivers may not be installed."
    echo "Attempting to install rocm-smi..."
    sudo apt-get update -y
    sudo apt-get install -y rocm-smi 2>/dev/null || true
  fi
  if [[ ! -e /dev/kfd ]]; then
    echo "Warning: /dev/kfd not found. AMDGPU kernel module may not be loaded."
  fi
  if [[ ! -e /dev/dri ]]; then
    echo "Warning: /dev/dri not found. GPU device files missing."
  fi
  # ROCm devices are mapped via docker-compose.yml devices section;
  # no additional runtime configuration needed.
fi

sudo systemctl restart docker
sudo systemctl is-active --quiet docker
EOF
}

phase3_upload() {
  phase "Phase 3/6 - Generate and Upload Config"
  if [[ -z "$TMP_DIR" ]]; then
    TMP_DIR="$(mktemp -d)"
  fi
  GENERATED_COMPOSE="${TMP_DIR}/docker-compose.yml"
  GENERATED_LITELLM="${TMP_DIR}/litellm_config.yaml"

  local effective_models="${AUTO_MODELS_FILE:-$MODELS_FILE}"
  log "Using models file: ${effective_models}"

  uv run python "${SCRIPT_DIR}/scripts/generate_compose.py" \
    --models-file "$effective_models" \
    --docker-output "$GENERATED_COMPOSE" \
    --litellm-output "$GENERATED_LITELLM" \
    --gpu-backend "$GPU_BACKEND" \
    "${MODEL_FILTER[@]}"

  run_ssh "mkdir -p ${REMOTE_DIR}/scripts"
  run_scp "$GENERATED_COMPOSE" "${REMOTE_DIR}/docker-compose.yml"
  run_scp "$GENERATED_LITELLM" "${REMOTE_DIR}/litellm_config.yaml"
  run_scp "$ENV_FILE" "${REMOTE_DIR}/.env"
  run_scp "${SCRIPT_DIR}/scripts/setup_firewall.sh" "${REMOTE_DIR}/scripts/setup_firewall.sh"
  run_ssh "chmod +x ${REMOTE_DIR}/scripts/setup_firewall.sh"
}

phase4_firewall() {
  phase "Phase 4/6 - Configure Firewall"
  log "Applying firewall rules with lockout guard..."
  run_ssh "bash ${REMOTE_DIR}/scripts/setup_firewall.sh"
  run_ssh "echo firewall-session-ok >/dev/null" \
    || fail "SSH continuity verification failed after firewall update."
}

phase5_deploy() {
  phase "Phase 5/6 - Deploy Services"
  DEPLOY_STARTED=1
  log "Pulling images and starting compose stack..."
  if ! run_ssh "cd ${REMOTE_DIR} && docker compose pull && docker compose up -d"; then
    log "Collecting diagnostics after compose failure..."
    run_ssh "cd ${REMOTE_DIR} && docker compose ps" || true
    run_ssh "cd ${REMOTE_DIR} && docker compose logs --tail=200" || true
    rollback_compose
    fail "Compose deployment failed. See diagnostics above."
  fi
  log "Services are starting. Model download/load may take several minutes."
}

phase6_health() {
  local primary_model="$1"
  phase "Phase 6/6 - Health Verification"
  local start_ts
  local now_ts
  local max_wait=1800
  local delay=10
  local attempt=1
  start_ts="$(date +%s)"

  while true; do
    now_ts="$(date +%s)"
    if (( now_ts - start_ts > max_wait )); then
      log "Health check timeout reached (${max_wait}s)."
      run_ssh "cd ${REMOTE_DIR} && docker compose ps" || true
      run_ssh "cd ${REMOTE_DIR} && docker compose logs --tail=200" || true
      rollback_compose
      fail "Deployment rolled back after health timeout."
    fi

    if run_ssh "PRIMARY_MODEL='${primary_model}' bash -s" <<'EOF'
set -euo pipefail
cd ~/llm-server
source ./.env
curl -fsS -H "Authorization: Bearer ${LITELLM_MASTER_KEY}" \
  http://127.0.0.1:4000/health >/dev/null
curl -fsS -H "Authorization: Bearer ${LITELLM_MASTER_KEY}" \
  http://127.0.0.1:4000/v1/models >/dev/null
curl -fsS \
  -H "Authorization: Bearer ${LITELLM_MASTER_KEY}" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"${PRIMARY_MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"max_tokens\":1}" \
  http://127.0.0.1:4000/v1/chat/completions >/dev/null
EOF
    then
      log "Health checks passed."
      break
    fi

    log "Health attempt ${attempt} failed; retrying in ${delay}s..."
    sleep "$delay"
    attempt=$((attempt + 1))
    if (( delay < 30 )); then
      delay=$((delay * 2))
      if (( delay > 30 )); then
        delay=30
      fi
    fi
  done
}

print_success_report() {
  local api_key
  api_key="$(run_ssh "cd ${REMOTE_DIR} && source ./.env && printf '%s' \"\$LITELLM_MASTER_KEY\"")"

  cat <<EOF

╔══════════════════════════════════════════════════════╗
║  ✅ LLM API Server Deployed Successfully            ║
╠══════════════════════════════════════════════════════╣
║  API URL:    http://${VPS_IP}:4000
║  API Key:    $(mask_secret "$api_key")
║  Models:     ${MODEL_NAMES}
╠══════════════════════════════════════════════════════╣
║  Pipeline Config:
║  export SKG_LLM_API_BASE=http://${VPS_IP}:4000
║  export SKG_LLM_API_KEY=<same key as VPS .env>
╚══════════════════════════════════════════════════════╝
EOF
}

main() {
  parse_args "$@"
  validate_inputs
  detect_remote_user
  detect_gpu_backend
  load_local_metadata
  phase1_preflight
  phase1_5_autoconfig
  load_local_metadata    # Reload metadata with auto-configured models
  phase2_prerequisites
  phase3_upload
  phase5_deploy
  phase6_health "${PRIMARY_MODEL}"
  print_success_report

  cat <<'NOTICE'

╔══════════════════════════════════════════════════════════════╗
║  🔒 FIREWALL NOT YET CONFIGURED                             ║
║                                                              ║
║  After verifying the server works, lock it down with:        ║
║                                                              ║
║      ./deploy/llm-server/scripts/setup_firewall.sh            ║
║                                                              ║
║  (Run this manually — it is NOT part of deploy.sh to         ║
║   avoid locking yourself out if the IP changes.)             ║
╚══════════════════════════════════════════════════════════════╝
NOTICE
}

main "$@"

main "$@"
