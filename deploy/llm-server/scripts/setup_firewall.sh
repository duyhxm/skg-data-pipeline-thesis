#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: setup_firewall.sh [CALLER_IP]

Configures UFW safely for LLM server access (ADDITIVE — preserves
existing rules, never resets):

- Set default deny-incoming / allow-outgoing (only if not already set)
- Allow TCP/22  from CALLER_IP (idempotent)
- Allow TCP/4000 from CALLER_IP (idempotent)
- Keep all existing allow rules intact

Old IPs from previous deployments remain allowed — no lockout risk.

If CALLER_IP is omitted, the script resolves it from SSH_CLIENT.
EOF
}

log()   { printf '[firewall] %s\n' "$1"; }
fail()  { printf '[firewall] ERROR: %s\n' "$1" >&2; exit 1; }

BACKUP_DIR=""

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || fail "Required command missing: $1"
}

resolve_caller_ip() {
  if [[ -n "${1:-}" ]]; then
    printf '%s' "$1"
    return 0
  fi
  if [[ -n "${SSH_CLIENT:-}" ]]; then
    printf '%s' "${SSH_CLIENT%% *}"
    return 0
  fi
  fail "Unable to resolve caller IP. Provide CALLER_IP or run over SSH."
}

validate_ipv4() {
  local ip="$1"
  if [[ ! "$ip" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]; then
    fail "Invalid IPv4 address: $ip"
  fi
}

backup_ufw_state() {
  local backup_dir="$1"
  sudo mkdir -p "$backup_dir"
  sudo cp /etc/default/ufw "${backup_dir}/default_ufw" 2>/dev/null || true
  sudo cp /etc/ufw/user.rules "${backup_dir}/user.rules" 2>/dev/null || true
  sudo cp /etc/ufw/user6.rules "${backup_dir}/user6.rules" 2>/dev/null || true
  sudo ufw status verbose >"${backup_dir}/status.verbose" 2>/dev/null || true
}

_ufw_rule_exists() {
  local ip="$1"
  local port="$2"
  sudo ufw status | grep -Eq "${port}/tcp[[:space:]]+ALLOW[[:space:]]+${ip}"
}

main() {
  if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
  fi

  need_cmd sudo
  need_cmd ufw
  need_cmd mktemp
  need_cmd grep

  local caller_ip
  caller_ip="$(resolve_caller_ip "${1:-}")"
  validate_ipv4 "$caller_ip"

  log "Adding/reapplying UFW rules for caller IP: ${caller_ip}"

  # Backup current state for rollback if something goes wrong.
  BACKUP_DIR="$(mktemp -d /tmp/ufw-backup-XXXXXX)"
  backup_ufw_state "$BACKUP_DIR"
  trap '[[ -d "$BACKUP_DIR" ]] && rm -rf "$BACKUP_DIR"' EXIT

  # ── Set default policies only once (idempotent) ───────────────
  # If `ufw status verbose` already shows "deny (incoming)", skip.
  local current_default
  current_default="$(sudo ufw status verbose 2>/dev/null | grep -i '^Default' || true)"
  if ! printf '%s\n' "$current_default" | grep -qi "deny.*incoming"; then
    sudo ufw default deny incoming
  fi
  if ! printf '%s\n' "$current_default" | grep -qi "allow.*outgoing"; then
    sudo ufw default allow outgoing
  fi

  # ── Re-enable UFW if disabled (idempotent) ────────────────────
  sudo ufw --force enable 2>/dev/null || true

  # ── Add rules for this caller (idempotent) ────────────────────
  if ! _ufw_rule_exists "$caller_ip" 22; then
    sudo ufw allow from "$caller_ip" to any port 22 proto tcp
    log "Added SSH allow rule for ${caller_ip}"
  else
    log "SSH allow rule for ${caller_ip} already exists — skipping"
  fi

  if ! _ufw_rule_exists "$caller_ip" 4000; then
    sudo ufw allow from "$caller_ip" to any port 4000 proto tcp
    log "Added API allow rule for ${caller_ip}"
  else
    log "API allow rule for ${caller_ip} already exists — skipping"
  fi

  # ── Validate ──────────────────────────────────────────────────
  local status
  status="$(sudo ufw status)"
  if ! printf '%s\n' "$status" | grep -Eq "22/tcp[[:space:]]+ALLOW[[:space:]]+${caller_ip}"; then
    fail "UFW validation failed: missing SSH allow rule for ${caller_ip}"
  fi
  if ! printf '%s\n' "$status" | grep -Eq "4000/tcp[[:space:]]+ALLOW[[:space:]]+${caller_ip}"; then
    fail "UFW validation failed: missing API allow rule for ${caller_ip}"
  fi

  log "UFW rules applied successfully for ${caller_ip}."
  log "Existing rules for other IPs have been preserved."
}

main "$@"
