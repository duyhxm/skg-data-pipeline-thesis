#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./healthcheck.sh <VPS_IP> <API_KEY> [--model <MODEL_NAME>]
  ./healthcheck.sh --help

Checks (in order):
  1) TCP/HTTP reachability for http://<VPS_IP>:4000
  2) GET /health
  3) GET /v1/models (authorized)
  4) POST /v1/chat/completions smoke test (authorized)
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

MODEL_NAME="${SKG_LLM_HEALTHCHECK_MODEL:-qwen3.6-27b}"

if [[ $# -lt 2 || $# -gt 4 ]]; then
  usage >&2
  exit 1
fi

VPS_IP="$1"
API_KEY="$2"
shift 2

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      [[ $# -ge 2 ]] || {
        usage >&2
        exit 1
      }
      MODEL_NAME="$2"
      shift 2
      ;;
    *)
      usage >&2
      exit 1
      ;;
  esac
done

BASE_URL="http://${VPS_IP}:4000"
AUTH_HEADER="Authorization: Bearer ${API_KEY}"
CURL_COMMON_ARGS=(--silent --show-error --connect-timeout 5 --max-time 20)

mask_key() {
  local key="$1"
  local len="${#key}"
  if (( len <= 8 )); then
    printf '***'
    return
  fi
  local prefix="${key:0:6}"
  local suffix="${key:len-4:4}"
  printf '%s****%s' "${prefix}" "${suffix}"
}

pass() {
  printf 'PASS: %s\n' "$1"
}

fail() {
  printf 'FAIL: %s\n' "$1" >&2
  printf '      %s\n' "$2" >&2
  exit 1
}

printf 'Healthcheck target: %s\n' "${BASE_URL}"
printf 'Using API key: %s\n' "$(mask_key "${API_KEY}")"
printf 'Smoke model: %s\n' "${MODEL_NAME}"

printf '\n[1/4] Checking TCP/HTTP reachability...\n'
reachability_status="$(curl "${CURL_COMMON_ARGS[@]}" --output /dev/null --write-out "%{http_code}" "${BASE_URL}/")" || {
  fail "Reachability check" "Cannot connect to ${BASE_URL}. Verify VPS IP, port 4000, and firewall rules."
}
pass "Reachability check (HTTP ${reachability_status})"

printf '\n[2/4] Checking /health endpoint...\n'
health_body_file="$(mktemp)"
health_status="$(curl "${CURL_COMMON_ARGS[@]}" --header "${AUTH_HEADER}" --output "${health_body_file}" --write-out "%{http_code}" "${BASE_URL}/health")" || {
  rm -f "${health_body_file}"
  fail "/health check" "Request failed. Service may be down or unreachable."
}
if [[ "${health_status}" != "200" ]]; then
  health_body="$(tr '\n' ' ' < "${health_body_file}")"
  rm -f "${health_body_file}"
  fail "/health check" "Expected HTTP 200, got ${health_status}. Response: ${health_body}"
fi
rm -f "${health_body_file}"
pass "/health check"

printf '\n[3/4] Checking /v1/models with authorization...\n'
models_body_file="$(mktemp)"
models_status="$(curl "${CURL_COMMON_ARGS[@]}" --header "${AUTH_HEADER}" --output "${models_body_file}" --write-out "%{http_code}" "${BASE_URL}/v1/models")" || {
  rm -f "${models_body_file}"
  fail "/v1/models check" "Authorized request failed. Verify network and API key."
}
if [[ "${models_status}" != "200" ]]; then
  models_body="$(tr '\n' ' ' < "${models_body_file}")"
  rm -f "${models_body_file}"
  fail "/v1/models check" "Expected HTTP 200, got ${models_status}. Response: ${models_body}"
fi
if ! rg -q '"id"|"model_name"' "${models_body_file}"; then
  models_body="$(tr '\n' ' ' < "${models_body_file}")"
  rm -f "${models_body_file}"
  fail "/v1/models check" "No model identifiers found in response. Response: ${models_body}"
fi
rm -f "${models_body_file}"
pass "/v1/models check"

printf '\n[4/4] Running chat completion smoke test...\n'
smoke_payload='{"model":"'"${MODEL_NAME}"'","messages":[{"role":"user","content":"Reply with OK only."}],"max_tokens":8,"temperature":0}'
smoke_body_file="$(mktemp)"
smoke_status="$(curl "${CURL_COMMON_ARGS[@]}" --header "${AUTH_HEADER}" --header "Content-Type: application/json" --data "${smoke_payload}" --output "${smoke_body_file}" --write-out "%{http_code}" "${BASE_URL}/v1/chat/completions")" || {
  rm -f "${smoke_body_file}"
  fail "Smoke completion check" "Request failed. Model backend may not be ready."
}
if [[ "${smoke_status}" != "200" ]]; then
  smoke_body="$(tr '\n' ' ' < "${smoke_body_file}")"
  rm -f "${smoke_body_file}"
  fail "Smoke completion check" "Expected HTTP 200, got ${smoke_status}. Response: ${smoke_body}"
fi
if ! rg -q '"choices"' "${smoke_body_file}"; then
  smoke_body="$(tr '\n' ' ' < "${smoke_body_file}")"
  rm -f "${smoke_body_file}"
  fail "Smoke completion check" "Response does not contain completion choices. Response: ${smoke_body}"
fi
rm -f "${smoke_body_file}"
pass "Smoke completion check"

printf '\nAll health checks passed for %s\n' "${BASE_URL}"
