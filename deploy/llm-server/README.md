# LLM Server Deployment Toolkit

This folder contains the deployment toolkit for running a self-hosted LLM API server (`vLLM` + `LiteLLM`) on a GPU VPS.

Current status: **operational baseline implemented** (`DEPLOY-01` to `DEPLOY-05`).

## What this toolkit will contain

- `deploy.sh`: main SSH-based deployment flow
- `teardown.sh`: stop/remove deployed stack
- `healthcheck.sh`: verify API readiness
- `models.yaml`: declarative model registry
- `docker-compose.yml.j2`: Docker Compose template
- `litellm_config.yaml.j2`: LiteLLM routing template
- `.env.example`: environment template for operator secrets
- `scripts/`: helper scripts for config generation, VRAM estimation, firewall setup

## Prerequisites

Before running deployment (in later packets), ensure:

1. A reachable Linux GPU VPS (Ubuntu 22.04+ recommended).
2. SSH key access with sudo privileges.
3. `uv` installed on your local machine (project convention).
4. Basic tools available locally: `bash`, `ssh`, `scp`.
5. GPU drivers available on VPS (`nvidia-smi` must work).
6. Hugging Face token for model pull (`HF_TOKEN`) when model requires authentication.

## Quick start (operator workflow)

1. Copy template env file:

   ```bash
   cp deploy/llm-server/.env.example deploy/llm-server/.env
   ```

2. Open `deploy/llm-server/.env` and set:
   - `HF_TOKEN`
   - `LITELLM_MASTER_KEY`

3. Confirm required files exist in this folder:
   - `deploy.sh`
   - `teardown.sh`
   - `healthcheck.sh`
   - `models.yaml`
   - `docker-compose.yml.j2`
   - `litellm_config.yaml.j2`
   - `scripts/generate_compose.py`
   - `scripts/estimate_vram.py`
   - `scripts/setup_firewall.sh`

4. Run deployment:

   ```bash
   ./deploy/llm-server/deploy.sh <VPS_IP>
   ```

   `deploy.sh` will auto-detect SSH key from:
   1) `DEPLOY_SSH_KEY_PATH` env var, 2) `~/.ssh/id_ed25519`, 3) `~/.ssh/id_rsa`.
   It also auto-detects remote user in order `ubuntu` then `root` unless `DEPLOY_SSH_USER` is set.

## Usage

```bash
./deploy.sh <VPS_IP> [SSH_KEY_PATH] [--env-file .env] [--models-file models.yaml]
./healthcheck.sh <VPS_IP> <API_KEY> [--model qwen3.6-27b]
./teardown.sh <VPS_IP> <SSH_KEY_PATH> [--prune-volumes]
```

## Key rotation quick procedure

When rotating LiteLLM auth key, update both server and pipeline sides in one maintenance window:

1. On VPS (`~/llm-server/.env`), set new `LITELLM_MASTER_KEY`.
2. Restart service so LiteLLM loads the new key:
   ```bash
   cd ~/llm-server && docker compose up -d
   ```
3. On pipeline host, update `SKG_LLM_API_KEY` to the same new value.
4. Verify end-to-end auth and inference:
   ```bash
   ./deploy/llm-server/healthcheck.sh <VPS_IP> <NEW_API_KEY>
   ```
5. Remove old key from any local secret stores or shell profiles.

## Troubleshooting basics

- **SSH fails**: verify VPS IP, key path, key permission (`chmod 600 <key>`), and security group rules.
- **GPU not detected**: run `nvidia-smi` on VPS; fix drivers before deployment.
- **Auth errors (401)**: ensure client key matches `LITELLM_MASTER_KEY` in VPS `.env`.
- **Port unreachable**: check firewall and whether LiteLLM container is up.
- **Model startup slow**: large models can take minutes for first download and load.

## Safety expectations

The deployment flow is expected to prioritize failure safety:

- keep SSH access safe while applying firewall rules,
- avoid printing full secrets in logs,
- rollback partial compose startup on health-check failure,
- support idempotent reruns after a failed attempt.

These safeguards are implemented in the current script baseline and should be validated on a real VPS before production use.
