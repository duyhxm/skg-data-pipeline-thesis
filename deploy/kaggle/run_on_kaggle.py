"""Self-contained Kaggle runner for the SKG pipeline (Stage 4 focus; supports ``run`` CLI).

Operator workflow:
    1. Open a new Kaggle Notebook (GPU T4x2 or P100, Internet ON).
    2. Add-ons → Secrets → create the 5 secrets listed in
       ``deploy/kaggle/README.md`` and ``docs/governance/operations/pdf-parsing-kaggle-runbook.md``.
    3. Paste the entire contents of THIS FILE into a single notebook cell.
    4. Edit the EDITABLE CONSTANTS block (JOB_ID, COMMAND ``run|continue|reprocess``, RUN_* for ``run``).
    5. Run All.

Design notes:
    - This script is intentionally **stdlib-only** for steps 1..2 so that it
      bootstraps before any third-party package is installed. Steps 3..8 may
      import third-party packages.
    - Steps are idempotent: re-running the cell after a Kaggle session timeout
      naturally resumes (mode-aware ``_build_query_filter`` skips papers that
      already have ``artifacts.markdown``).
    - The Google Drive OAuth preflight (``step_6_oauth_preflight``) runs in the
      **parent** process before ``step_8_run_pipeline`` spawns the
      ``ProcessPoolExecutor``. This is mandatory: ``manual_paste`` reads from
      stdin via ``input()``, which child workers cannot access in Kaggle.
"""

from __future__ import annotations

import base64
import csv
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

# ============================================================================
# EDITABLE CONSTANTS — operator tunes these per job.
# ============================================================================

GITHUB_REPO = "duyhxm/skg-data-pipeline"
GITHUB_BRANCH = "main"
JOB_ID = "neurips_collection_2022"
# COMMAND: "run" | "continue" | "reprocess"
# - run: same as ``scripts/ops/run_pipeline.py run`` (needs RUN_* below). Use when
#   the job exists in Mongo but has never been executed from a runner (no usable
#   checkpoint to ``continue`` from).
# - continue / reprocess: unchanged.
COMMAND = "run"
# Used only when COMMAND == "reprocess":
REPROCESS_FROM_MODULE = "PDF_PARSING"
# Used only when COMMAND == "run" (ModuleEnum names, lower-case values as in CLI):
RUN_MODULES: list[str] = ["PDF_PARSING"]
# Inline JSON for ``--collectors-config`` (must be a JSON object). Ignored if
# RUN_COLLECTORS_CONFIG_FILE is set.
RUN_COLLECTORS_CONFIG_JSON: str = "{}"
# If set, path relative to cloned repo root; file content overrides
# RUN_COLLECTORS_CONFIG_JSON (UTF-8).
RUN_COLLECTORS_CONFIG_FILE: str | None = None
# Force runtime MongoDB database name (overrides config/runtime/mongodb.yaml in step 7).
# Set this to the exact Atlas database that contains your target job_id.
MONGODB_DATABASE = "skg_pipeline_production"

# `pdf_parsing` config overrides patched into config/runtime/stages/artifact.yaml.
# Kaggle T4x2: use ``workers >= 2`` plus ``process_cuda_device_ids`` so each pool
# process pins to one physical GPU (CUDA_VISIBLE_DEVICES) before Docling loads torch.
PDF_PARSING_OVERRIDES: dict = {
    "workers": 2,
    "concurrency_batch_size": 30,
    "docling_concurrency_mode": "process_pool_safe",
    "docling_max_workers": 2,
    "process_cuda_device_ids": [0, 1],
    "process_start_method": "spawn",
    "process_task_timeout_seconds": 300,
    "shutdown_drain_timeout_seconds": 600,
    "accelerator_device": "cuda",
    "accelerator_num_threads": 6,
    "do_ocr": False,
    "do_table_structure": True,
}

# Object-storage backend forced via env (no YAML edit needed). "gdrive" is the
# only sensible value for Kaggle since local disk is ephemeral.
STORAGE_BACKEND = "gdrive"

# Log format for Kaggle UI ("plain" is easier to read; "json" for structured logs).
LOG_FORMAT = "plain"

# Working directory under Kaggle's writable root.
WORKDIR = "/kaggle/working"
REPO_DIR_NAME = "skg-data-pipeline"

# Benchmark mode:
# - "off"    : run once (production-style behavior)
# - "single" : run one candidate from grid-search catalog
# - "matrix" : run all retained grid candidates
BENCHMARK_MODE = "off"
BENCHMARK_SINGLE_CANDIDATE_INDEX = 0
BENCHMARK_REPEATS = 1
BENCHMARK_REPORT_DIR = "/kaggle/working/benchmark_reports"
BENCHMARK_NVIDIA_SAMPLE_INTERVAL_S = 5.0
BENCHMARK_MAX_GRID_RUNS = 24
BENCHMARK_GRID_WORKERS: list[int] = [1, 2, 3, 4]
BENCHMARK_GRID_DOCLING_MAX_WORKERS: list[int] = [1, 2]
BENCHMARK_GRID_ACCELERATOR_NUM_THREADS: list[int] = [4, 6, 8]
BENCHMARK_GRID_CONCURRENCY_BATCH_SIZE: list[int] = [2, 4, 8]

# ============================================================================
# Helpers
# ============================================================================


def _section(idx: int, total: int, title: str) -> None:
    bar = "=" * 70
    print(bar, flush=True)
    print(f"[{idx}/{total}] {title}", flush=True)
    print(bar, flush=True)


def _run(cmd: list[str], *, cwd: str | None = None, check: bool = True) -> int:
    """Run a subprocess inheriting stdio so logs stream live to the Kaggle UI."""
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=sys.stdout, stderr=sys.stderr)
    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        # Forward Ctrl+C / Kaggle Stop to the child for graceful shutdown.
        try:
            proc.send_signal(signal.SIGINT)
            rc = proc.wait(timeout=30)
        except Exception:
            proc.kill()
            rc = proc.wait()
        raise
    if check and rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")
    return rc


def _which(name: str) -> str | None:
    return shutil.which(name)


# ============================================================================
# Step 1 — install uv (preferred installer)
# ============================================================================


def step_1_install_uv() -> None:
    _section(1, 8, "Install uv")
    if _which("uv") is not None:
        print("uv already installed; skipping.", flush=True)
        return
    _run([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "uv"])


# ============================================================================
# Step 2 — clone or refresh the repo (idempotent)
# ============================================================================


def step_2_clone_repo(*, repo: str, branch: str, pat: str) -> Path:
    _section(2, 8, f"Clone repo {repo} @ {branch}")
    Path(WORKDIR).mkdir(parents=True, exist_ok=True)
    repo_dir = Path(WORKDIR) / REPO_DIR_NAME
    auth_url = f"https://x-access-token:{pat}@github.com/{repo}.git"

    if repo_dir.exists() and (repo_dir / ".git").exists():
        print(f"Repo already present at {repo_dir}; refreshing branch '{branch}'.", flush=True)
        _run(["git", "remote", "set-url", "origin", auth_url], cwd=str(repo_dir))
        _run(["git", "fetch", "--prune", "origin"], cwd=str(repo_dir))
        _run(["git", "checkout", branch], cwd=str(repo_dir))
        _run(["git", "reset", "--hard", f"origin/{branch}"], cwd=str(repo_dir))
    else:
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        _run(["git", "clone", "--branch", branch, "--depth", "1", auth_url, str(repo_dir)])

    # Strip credentials from the on-disk remote URL (leak guard).
    sanitized_url = f"https://github.com/{repo}.git"
    _run(["git", "remote", "set-url", "origin", sanitized_url], cwd=str(repo_dir), check=False)
    return repo_dir


# ============================================================================
# Step 3 — install dependencies into Kaggle's system Python
# ============================================================================


def step_3_install_deps(repo_dir: Path) -> None:
    _section(3, 8, "Install [kaggle-parser] extras (system Python)")
    extras_target = ".[kaggle-parser]"
    # Try uv first (fast, deterministic, respects existing torch CUDA wheel).
    uv_cmd = ["uv", "pip", "install", "--system", "-e", extras_target]
    pip_cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "-e", extras_target]

    rc = subprocess.call(uv_cmd, cwd=str(repo_dir), stdout=sys.stdout, stderr=sys.stderr)
    if rc != 0:
        print("uv install failed; falling back to pip.", flush=True)
        _run(pip_cmd, cwd=str(repo_dir))


# ============================================================================
# Step 4 — verify GPU availability
# ============================================================================


def step_4_verify_gpu(expected_device: str) -> None:
    _section(4, 8, f"Verify GPU (expected accelerator_device='{expected_device}')")
    try:
        _run(["nvidia-smi", "-L"], check=False)
    except FileNotFoundError:
        print("nvidia-smi not present; if expected_device='cuda' the pipeline will fail.", flush=True)

    if expected_device == "cuda":
        import torch

        cuda = bool(torch.cuda.is_available())
        device_count = torch.cuda.device_count() if cuda else 0
        print(f"torch.cuda.is_available()={cuda}, device_count={device_count}", flush=True)
        if not cuda:
            raise RuntimeError(
                "Kaggle Notebook accelerator is OFF. Settings → Accelerator → GPU T4×2 / P100, "
                "Save, then Run All again."
            )


# ============================================================================
# Step 5 — materialize secrets
# ============================================================================


def _decode_b64_to_file(*, b64: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(base64.b64decode(b64))
    target.chmod(0o600)


def step_5_materialize_secrets(*, repo_dir: Path, secrets: dict[str, str]) -> None:
    _section(5, 8, "Materialize secrets and configure environment")

    token_path = repo_dir / "checkpoints" / "gdrive" / "oauth_token.json"
    client_secret_path = repo_dir / "deploy" / "kaggle" / ".gdrive_client_secret.json"

    _decode_b64_to_file(b64=secrets["KAGGLE_GDRIVE_TOKEN_JSON_B64"], target=token_path)
    _decode_b64_to_file(b64=secrets["KAGGLE_GDRIVE_CLIENT_SECRET_JSON_B64"], target=client_secret_path)
    print(f"Wrote OAuth token to    {token_path}", flush=True)
    print(f"Wrote client secret to  {client_secret_path}", flush=True)

    env_overrides = {
        "SKG_OBJECT_STORAGE_BACKEND": STORAGE_BACKEND,
        "SKG_GDRIVE_FOLDER_ID": secrets["SKG_GDRIVE_FOLDER_ID"],
        "SKG_GDRIVE_TOKEN_PATH": str(token_path),
        "SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH": str(client_secret_path),
        "SKG_GDRIVE_ALLOW_INTERACTIVE_AUTH": "true",
        "SKG_GDRIVE_INTERACTIVE_AUTH_MODE": "manual_paste",
        "SKG_MONGODB_URI": secrets["SKG_MONGODB_URI"],
        "SKG_LOG_FORMAT": LOG_FORMAT,
    }
    for key, value in env_overrides.items():
        os.environ[key] = value
    print("Configured env vars:", sorted(env_overrides.keys()), flush=True)


# ============================================================================
# Step 6 — Google Drive OAuth preflight (must run in PARENT process)
# ============================================================================


def step_6_oauth_preflight(repo_dir: Path) -> None:
    _section(6, 8, "Google Drive OAuth preflight (parent process)")
    sys.path.insert(0, str(repo_dir / "src"))
    from skg_pipeline.infrastructure.storage.adapters.gdrive.gdrive_oauth_preflight import (
        ensure_gdrive_oauth_token_ready_for_process_pool,
    )

    meta = ensure_gdrive_oauth_token_ready_for_process_pool(
        token_path=os.environ["SKG_GDRIVE_TOKEN_PATH"],
        oauth_client_secret_path=os.environ["SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH"],
        allow_interactive_auth=True,
    )
    print("Preflight OK:", meta, flush=True)


# ============================================================================
# Step 7 — patch runtime YAMLs
# ============================================================================


def patch_artifact_yaml(*, repo_dir: Path, overrides: dict[str, Any]) -> None:
    import yaml

    artifact_yaml_path = repo_dir / "config" / "runtime" / "stages" / "artifact.yaml"
    raw_text = artifact_yaml_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text) or {}
    pdf_parsing_block = parsed.setdefault("pdf_parsing", {})
    pdf_parsing_block.update(overrides)
    artifact_yaml_path.write_text(
        yaml.safe_dump(parsed, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    print("Effective pdf_parsing overrides:", overrides, flush=True)


def patch_mongodb_yaml(*, repo_dir: Path, database_name: str) -> None:
    import yaml

    mongodb_yaml_path = repo_dir / "config" / "runtime" / "mongodb.yaml"
    mongodb_raw_text = mongodb_yaml_path.read_text(encoding="utf-8")
    mongodb_parsed = yaml.safe_load(mongodb_raw_text) or {}
    mongodb_parsed["database"] = database_name
    mongodb_yaml_path.write_text(
        yaml.safe_dump(mongodb_parsed, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    print(f"Forced MongoDB database in YAML: {database_name}", flush=True)


def step_7_patch_runtime_yaml(*, repo_dir: Path, overrides: dict[str, Any]) -> None:
    _section(7, 8, "Patch runtime YAMLs (artifact + mongodb)")
    patch_artifact_yaml(repo_dir=repo_dir, overrides=overrides)
    patch_mongodb_yaml(repo_dir=repo_dir, database_name=MONGODB_DATABASE)


# ============================================================================
# Step 8 — run the pipeline
# ============================================================================


def _resolved_run_collectors_config_json(*, repo_dir: Path) -> str:
    if RUN_COLLECTORS_CONFIG_FILE:
        path = repo_dir / RUN_COLLECTORS_CONFIG_FILE
        if not path.is_file():
            raise FileNotFoundError(
                f"RUN_COLLECTORS_CONFIG_FILE not found: {path} "
                f"(relative to repo root {repo_dir})"
            )
        raw = path.read_text(encoding="utf-8")
    else:
        raw = RUN_COLLECTORS_CONFIG_JSON
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"collectors config is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("collectors config JSON must be an object at the top level")
    return json.dumps(parsed, separators=(",", ":"))


def validate_command_for_kaggle(*, repo_dir: Path) -> None:
    """Raise if EDITABLE CONSTANTS are inconsistent before spawning run_pipeline."""
    cmd = COMMAND.strip().lower()
    if cmd not in {"run", "continue", "reprocess"}:
        raise ValueError(
            f"Unsupported COMMAND={COMMAND!r}; use 'run', 'continue', or 'reprocess'."
        )
    if cmd == "run":
        if not str(JOB_ID or "").strip():
            raise ValueError("COMMAND='run' requires a non-empty JOB_ID")
        if not any(str(m).strip() for m in RUN_MODULES):
            raise ValueError("COMMAND='run' requires non-empty RUN_MODULES")
        _resolved_run_collectors_config_json(repo_dir=repo_dir)


def _build_pipeline_command(*, repo_dir: Path, command: str, job_id: str) -> list[str]:
    cli = repo_dir / "scripts" / "ops" / "run_pipeline.py"
    cmd = command.strip().lower()
    if cmd == "continue":
        return [sys.executable, str(cli), "continue", "--job-id", job_id]
    if cmd == "reprocess":
        return [
            sys.executable,
            str(cli),
            "reprocess",
            "--job-id",
            job_id,
            "--from-module",
            REPROCESS_FROM_MODULE,
        ]
    if cmd == "run":
        collectors = _resolved_run_collectors_config_json(repo_dir=repo_dir)
        modules = [str(m).strip() for m in RUN_MODULES if str(m).strip()]
        return [
            sys.executable,
            str(cli),
            "run",
            "--job-id",
            job_id,
            "--modules",
            *modules,
            "--collectors-config",
            collectors,
        ]
    raise ValueError(
        f"Unsupported COMMAND={command!r}; use 'run', 'continue', or 'reprocess'."
    )


def step_8_run_pipeline(*, repo_dir: Path, command: str, job_id: str) -> int:
    _section(8, 8, f"Run pipeline ({command} job_id={job_id})")
    cmd = _build_pipeline_command(repo_dir=repo_dir, command=command, job_id=job_id)
    return _run(cmd, cwd=str(repo_dir), check=False)


def run_pipeline_capture(
    *,
    repo_dir: Path,
    command: str,
    job_id: str,
    log_path: Path,
    force_json_logs: bool,
) -> int:
    cmd = _build_pipeline_command(repo_dir=repo_dir, command=command, job_id=job_id)
    env = os.environ.copy()
    if force_json_logs:
        env["SKG_LOG_FORMAT"] = "json"
    print(f"$ {' '.join(cmd)}", flush=True)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=str(repo_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert proc.stdout is not None

        def _tee() -> None:
            for line in proc.stdout:
                sys.stdout.write(line)
                log_file.write(line)
            sys.stdout.flush()
            log_file.flush()

        tee_thread = threading.Thread(target=_tee, name="pipeline-log-tee", daemon=True)
        tee_thread.start()
        rc = proc.wait()
        tee_thread.join(timeout=5)
        return rc


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    rank = p * (len(values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(values[lo])
    return float(values[lo] + (values[hi] - values[lo]) * (rank - lo))


def parse_run_log(log_path: Path) -> dict[str, Any]:
    durations_ms: list[int] = []
    processed_count = 0
    failed_count = 0
    papers_total = 0
    parser_init_count = 0
    cuda_available: bool | None = None
    interrupted = False

    completed_plain_pattern = re.compile(
        r"(Completed|Interrupted)\s+pdf_parsing:\s+processed=(\d+),\s+failed=(\d+)"
    )
    duration_plain_pattern = re.compile(r"total_parse_duration_ms[=:]\s*(\d+)")

    def _get_field(payload: dict[str, Any], key: str) -> Any:
        if key in payload:
            return payload.get(key)
        extra = payload.get("extra")
        if isinstance(extra, dict) and key in extra:
            return extra.get(key)
        return None

    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except Exception:
            m_completed = completed_plain_pattern.search(line)
            if m_completed:
                processed_count = int(m_completed.group(2))
                failed_count = int(m_completed.group(3))
                if "Interrupted" in m_completed.group(1):
                    interrupted = True
            m_duration = duration_plain_pattern.search(line)
            if m_duration:
                durations_ms.append(int(m_duration.group(1)))
            continue
        event = str(_get_field(payload, "event") or "")
        if event == "stage4_pdf_parsing_accelerator_initialized":
            maybe_cuda = _get_field(payload, "cuda_available")
            if isinstance(maybe_cuda, bool):
                cuda_available = maybe_cuda
        elif event == "stage4_pdf_parsing_paper_completed":
            value = _get_field(payload, "total_parse_duration_ms")
            if isinstance(value, int):
                durations_ms.append(value)
        elif event == "stage4_pdf_parsing_completed":
            processed_count = int(_get_field(payload, "processed_count") or 0)
            failed_count = int(_get_field(payload, "failed_count") or 0)
            papers_total = int(_get_field(payload, "papers_total") or 0)
            parser_init_count = int(_get_field(payload, "parser_init_count") or 0)
        elif event == "stage4_pdf_parsing_interrupted":
            interrupted = True

    sorted_vals = sorted(float(x) for x in durations_ms)
    median_ms = float(statistics.median(sorted_vals)) if sorted_vals else 0.0
    p95_ms = _percentile(sorted_vals, 0.95)
    return {
        "processed_count": processed_count,
        "failed_count": failed_count,
        "papers_total": papers_total,
        "parser_init_count": parser_init_count,
        "cuda_available": cuda_available,
        "interrupted": interrupted,
        "parse_median_ms": round(median_ms, 3),
        "parse_p95_ms": round(p95_ms, 3),
        "metrics_parser_warning": bool(processed_count > 0 and not sorted_vals),
    }


def start_nvidia_sampler(*, out_path: Path, interval_s: float) -> subprocess.Popen[str] | None:
    if interval_s <= 0 or _which("nvidia-smi") is None:
        return None
    interval = max(1, int(interval_s))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handle = out_path.open("w", encoding="utf-8")
    cmd = [
        "nvidia-smi",
        "--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used",
        "--format=csv,noheader,nounits",
        "-l",
        str(interval),
    ]
    return subprocess.Popen(cmd, stdout=handle, stderr=subprocess.DEVNULL, text=True)


def read_nvidia_summary(csv_path: Path) -> dict[str, Any]:
    if not csv_path.exists():
        return {"gpu_util_mean_pct": {}, "gpu_mem_peak_mb": {}, "gpu_balance_ratio": 0.0}
    utils: dict[int, list[float]] = {}
    peaks: dict[int, float] = {}
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 5:
                continue
            try:
                gpu_idx = int(row[1].strip())
                util_gpu = float(row[2].strip())
                mem_used = float(row[4].strip())
            except Exception:
                continue
            utils.setdefault(gpu_idx, []).append(util_gpu)
            peaks[gpu_idx] = max(peaks.get(gpu_idx, 0.0), mem_used)
    means = {
        gpu: round(sum(samples) / max(len(samples), 1), 3)
        for gpu, samples in sorted(utils.items())
    }
    peak_map = {gpu: round(val, 3) for gpu, val in sorted(peaks.items())}
    ratio = 0.0
    if len(means) >= 2:
        vals = list(means.values())
        ratio = min(vals) / max(vals) if max(vals) > 0 else 0.0
    return {
        "gpu_util_mean_pct": means,
        "gpu_mem_peak_mb": peak_map,
        "gpu_balance_ratio": round(ratio, 3),
    }


def _prune_grid_candidate(candidate: dict[str, int]) -> str | None:
    workers = int(candidate["workers"])
    docling_workers = int(candidate["docling_max_workers"])
    threads = int(candidate["accelerator_num_threads"])
    batch_size = int(candidate["concurrency_batch_size"])

    # Hard safety checks (likely to be unstable or too expensive on Kaggle T4x2).
    if workers * docling_workers > 4:
        return "too_many_parallel_parsers"
    if workers >= 4 and threads >= 8:
        return "extreme_cpu_oversubscription"
    if workers >= 3 and docling_workers >= 2:
        return "worker_docling_oversubscription"
    if docling_workers >= 2 and threads >= 8 and batch_size >= 8:
        return "high_thread_high_batch_risk"
    if workers == 1 and docling_workers == 1 and batch_size >= 8:
        return "single_worker_large_queue_low_value"
    return None


def _build_grid_preset_catalog() -> tuple[dict[str, dict[str, Any]], list[str]]:
    catalog: dict[str, dict[str, Any]] = {}
    kept_ids: list[str] = []
    pruned_count = 0
    seq = 1
    for workers in BENCHMARK_GRID_WORKERS:
        for docling_workers in BENCHMARK_GRID_DOCLING_MAX_WORKERS:
            for threads in BENCHMARK_GRID_ACCELERATOR_NUM_THREADS:
                for batch_size in BENCHMARK_GRID_CONCURRENCY_BATCH_SIZE:
                    candidate = {
                        "workers": int(workers),
                        "docling_max_workers": int(docling_workers),
                        "accelerator_num_threads": int(threads),
                        "concurrency_batch_size": int(batch_size),
                    }
                    reason = _prune_grid_candidate(candidate)
                    if reason is not None:
                        pruned_count += 1
                        continue
                    preset_id = f"G{seq:03d}"
                    seq += 1
                    catalog[preset_id] = {
                        "_desc": (
                            f"grid w={candidate['workers']} d={candidate['docling_max_workers']} "
                            f"t={candidate['accelerator_num_threads']} b={candidate['concurrency_batch_size']}"
                        ),
                        **candidate,
                    }
                    kept_ids.append(preset_id)
    # Prioritize candidates likely to saturate 2 GPU first.
    kept_ids.sort(
        key=lambda pid: (
            abs(int(catalog[pid]["workers"]) - 2),
            abs(int(catalog[pid]["docling_max_workers"]) - 1),
            abs(int(catalog[pid]["accelerator_num_threads"]) - 6),
            abs(int(catalog[pid]["concurrency_batch_size"]) - 4),
        )
    )
    if BENCHMARK_MAX_GRID_RUNS > 0:
        kept_ids = kept_ids[: BENCHMARK_MAX_GRID_RUNS]
    print(
        "Grid search catalog prepared: "
        f"kept={len(kept_ids)} pruned={pruned_count} "
        f"(max_runs={BENCHMARK_MAX_GRID_RUNS})",
        flush=True,
    )
    return catalog, kept_ids


def run_one_benchmark(
    *,
    repo_dir: Path,
    job_id: str,
    preset_id: str,
    run_idx: int,
    report_dir: Path,
    preset_catalog: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if preset_id not in preset_catalog:
        raise ValueError(f"Unknown benchmark preset: {preset_id}")
    delta = {k: v for k, v in preset_catalog[preset_id].items() if not k.startswith("_")}
    overrides = dict(PDF_PARSING_OVERRIDES)
    overrides.update(delta)
    patch_artifact_yaml(repo_dir=repo_dir, overrides=overrides)
    log_path = report_dir / f"{preset_id}_run{run_idx}.log"
    smi_path = report_dir / f"{preset_id}_run{run_idx}.nvidia.csv"
    sampler = start_nvidia_sampler(
        out_path=smi_path,
        interval_s=BENCHMARK_NVIDIA_SAMPLE_INTERVAL_S,
    )
    started = time.perf_counter()
    try:
        rc = run_pipeline_capture(
            repo_dir=repo_dir,
            command="reprocess",
            job_id=job_id,
            log_path=log_path,
            force_json_logs=True,
        )
    finally:
        if sampler is not None:
            sampler.terminate()
            try:
                sampler.wait(timeout=5)
            except Exception:
                sampler.kill()
    wall_seconds = time.perf_counter() - started
    metrics = parse_run_log(log_path)
    gpu = read_nvidia_summary(smi_path)
    processed = int(metrics["processed_count"])
    failed = int(metrics["failed_count"])
    attempted = processed + failed
    minutes = max(wall_seconds / 60.0, 1e-9)
    goodput_ppm = processed / minutes
    throughput_ppm = attempted / minutes
    failure_rate = (failed / attempted) if attempted > 0 else 0.0
    gpu_mem_peak_max = max(gpu["gpu_mem_peak_mb"].values()) if gpu["gpu_mem_peak_mb"] else 0.0
    return {
        "preset": preset_id,
        "run_idx": run_idx,
        "exit_code": rc,
        "wall_seconds": round(wall_seconds, 3),
        "papers_total": int(metrics["papers_total"]),
        "processed_count": processed,
        "failed_count": failed,
        "failure_rate": round(failure_rate, 4),
        "goodput_ppm": round(goodput_ppm, 3),
        "throughput_ppm": round(throughput_ppm, 3),
        "parse_median_ms": float(metrics["parse_median_ms"]),
        "parse_p95_ms": float(metrics["parse_p95_ms"]),
        "cuda_available": metrics["cuda_available"],
        "parser_init_count": int(metrics["parser_init_count"]),
        "interrupted": bool(metrics["interrupted"]),
        "metrics_parser_warning": bool(metrics.get("metrics_parser_warning")),
        "gpu_util_mean_pct": gpu["gpu_util_mean_pct"],
        "gpu_mem_peak_mb": gpu["gpu_mem_peak_mb"],
        "gpu_mem_peak_mb_max": round(float(gpu_mem_peak_max), 3),
        "gpu_balance_ratio": float(gpu["gpu_balance_ratio"]),
        "log_path": str(log_path),
        "nvidia_csv_path": str(smi_path),
        "overrides": overrides,
    }


def _is_eligible(row: dict[str, Any]) -> bool:
    """Hard filter for ranking eligibility (per benchmark KPI plan).

    Drop a run only if it crashed, fell back to CPU, was interrupted,
    or the metrics parser flagged the log as untrustworthy. A non-zero
    ``failed_count`` does NOT disqualify a run; it is captured via
    ``failure_rate`` in the sort tuple instead.
    """
    if int(row.get("exit_code", -1)) != 0:
        return False
    if row.get("cuda_available") is not True:
        return False
    if bool(row.get("interrupted")):
        return False
    if bool(row.get("metrics_parser_warning")):
        return False
    return True


def _rank_tuple(row: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Sort key for ranking eligible runs (descending sort).

    Order follows the benchmark KPI plan:
      1) goodput_ppm              -> higher is better
      2) failure_rate             -> lower is better  (negate)
      3) parse_p95_ms             -> lower is better  (negate)
      4) gpu_balance_ratio        -> higher is better
      5) gpu_mem_peak_mb_max      -> lower is better  (negate, safety margin)
    """
    return (
        float(row.get("goodput_ppm") or 0.0),
        -float(row.get("failure_rate") or 0.0),
        -float(row.get("parse_p95_ms") or 0.0),
        float(row.get("gpu_balance_ratio") or 0.0),
        -float(row.get("gpu_mem_peak_mb_max") or 0.0),
    )


def _winner_block(winner: dict[str, Any]) -> str:
    overrides = winner.get("overrides") or {}
    return (
        "============================================================\n"
        f"BENCHMARK WINNER: preset {winner['preset']}\n"
        f"  goodput_ppm        = {winner.get('goodput_ppm')}\n"
        f"  throughput_ppm     = {winner.get('throughput_ppm')}\n"
        f"  failure_rate       = {winner.get('failure_rate')} "
        f"(processed={winner.get('processed_count')}, failed={winner.get('failed_count')})\n"
        f"  parse_median_ms    = {winner.get('parse_median_ms')}\n"
        f"  parse_p95_ms       = {winner.get('parse_p95_ms')}\n"
        f"  gpu_balance_ratio  = {winner.get('gpu_balance_ratio', 0.0)}\n"
        f"  gpu_mem_peak_mb    = {winner.get('gpu_mem_peak_mb_max', 0.0)} (max across GPUs)\n"
        f"  cuda_available     = {winner.get('cuda_available')}\n"
        "\n"
        "To promote to production:\n"
        "  1) Copy these lines into PDF_PARSING_OVERRIDES:\n"
        f"     \"workers\": {overrides.get('workers')},\n"
        f"     \"docling_max_workers\": {overrides.get('docling_max_workers')},\n"
        f"     \"accelerator_num_threads\": {overrides.get('accelerator_num_threads')},\n"
        f"     \"concurrency_batch_size\": {overrides.get('concurrency_batch_size')},\n"
        "  2) Set BENCHMARK_MODE = \"off\"\n"
        "  3) Set JOB_ID, MONGODB_DATABASE for production\n"
        "  4) Set COMMAND = \"continue\"\n"
        "  5) Run All\n"
        "============================================================"
    )


def write_benchmark_reports(*, report_dir: Path, rows: list[dict[str, Any]]) -> tuple[Path, Path]:
    """Write summary.csv + summary.md and print the winner block.

    Per benchmark KPI plan:
      - eligibility is enforced via :func:`_is_eligible` (hard filter),
      - eligible runs are ranked by :func:`_rank_tuple`,
      - both CSV and MD now expose `failure_rate`, `goodput_ppm`,
        `gpu_mem_peak_mb_max`, and the validity flags.
    """
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "summary.csv"
    md_path = report_dir / "summary.md"
    fields = [
        "preset",
        "run_idx",
        "exit_code",
        "eligible",
        "wall_seconds",
        "papers_total",
        "processed_count",
        "failed_count",
        "failure_rate",
        "goodput_ppm",
        "throughput_ppm",
        "parse_median_ms",
        "parse_p95_ms",
        "cuda_available",
        "interrupted",
        "metrics_parser_warning",
        "parser_init_count",
        "gpu_balance_ratio",
        "gpu_mem_peak_mb_max",
        "log_path",
        "nvidia_csv_path",
    ]
    enriched = [dict(row, eligible=_is_eligible(row)) for row in rows]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in enriched:
            writer.writerow({k: row.get(k) for k in fields})

    eligible_rows = [r for r in enriched if r["eligible"]]
    ranked = sorted(eligible_rows, key=_rank_tuple, reverse=True)
    winner = ranked[0] if ranked else None

    md_lines = [
        "# Kaggle Benchmark Summary",
        "",
        f"- Generated at: {datetime.now(UTC).isoformat()}",
        f"- Rows: {len(enriched)} (eligible: {len(eligible_rows)})",
        "",
        "Sort key (descending): goodput_ppm, -failure_rate, -parse_p95_ms, "
        "gpu_balance_ratio, -gpu_mem_peak_mb_max.",
        "Eligibility drops runs with exit_code != 0, cuda_available != True, "
        "interrupted == True, or metrics_parser_warning == True.",
        "",
        "| preset | run | elig | exit | wall_s | proc | fail | fail_rate | "
        "goodput_ppm | thru_ppm | median_ms | p95_ms | cuda | gpu_bal | gpu_mem_peak_mb |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|",
    ]
    for row in enriched:
        md_lines.append(
            "| {preset} | {run_idx} | {elig} | {exit_code} | {wall_seconds} | "
            "{processed_count} | {failed_count} | {failure_rate} | {goodput_ppm} | "
            "{throughput_ppm} | {parse_median_ms} | {parse_p95_ms} | {cuda_available} | "
            "{gpu_balance_ratio} | {gpu_mem_peak_mb_max} |".format(
                elig="Y" if row.get("eligible") else "N",
                **{k: v for k, v in row.items() if k != "eligible"},
            )
        )

    if winner is not None:
        md_lines.extend(["", "## Winner", "", "```text", _winner_block(winner), "```", ""])
    else:
        md_lines.extend([
            "",
            "## Winner",
            "",
            "_No eligible run. Inspect `eligible=N` rows above and the per-run logs.",
            "",
        ])

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    if winner is not None:
        print(_winner_block(winner), flush=True)
    else:
        print(
            "BENCHMARK WINNER: <none> (no eligible run; see summary.md)",
            flush=True,
        )
    print(f"Benchmark summary CSV: {csv_path}", flush=True)
    print(f"Benchmark summary MD:  {md_path}", flush=True)
    return csv_path, md_path


def run_benchmark_matrix(
    *,
    repo_dir: Path,
    job_id: str,
    presets: list[str],
    repeats: int,
    preset_catalog: dict[str, dict[str, Any]],
) -> int:
    _section(8, 8, f"Run benchmark mode ({BENCHMARK_MODE})")
    if repeats < 1:
        raise ValueError("BENCHMARK_REPEATS must be >= 1")
    if not presets:
        raise ValueError("No benchmark preset selected.")
    report_dir = Path(BENCHMARK_REPORT_DIR)
    rows: list[dict[str, Any]] = []
    any_failure = False
    for preset in presets:
        if preset not in preset_catalog:
            raise ValueError(f"Unknown preset '{preset}'. Available: {sorted(preset_catalog)}")
        desc = preset_catalog[preset].get("_desc", "")
        print(f"\n--- Benchmark preset {preset}: {desc}", flush=True)
        for run_idx in range(1, repeats + 1):
            print(f"Running preset={preset} run={run_idx}/{repeats}", flush=True)
            row = run_one_benchmark(
                repo_dir=repo_dir,
                job_id=job_id,
                preset_id=preset,
                run_idx=run_idx,
                report_dir=report_dir,
                preset_catalog=preset_catalog,
            )
            rows.append(row)
            if int(row["exit_code"]) != 0:
                any_failure = True
            print(
                f"Result preset={preset} run={run_idx}: "
                f"exit={row['exit_code']} "
                f"goodput_ppm={row['goodput_ppm']} "
                f"throughput_ppm={row['throughput_ppm']} "
                f"failure_rate={row['failure_rate']} "
                f"p95_ms={row['parse_p95_ms']} "
                f"gpu_balance={row['gpu_balance_ratio']} "
                f"cuda={row['cuda_available']} "
                f"interrupted={row['interrupted']} "
                f"parser_warn={row['metrics_parser_warning']}",
                flush=True,
            )
    write_benchmark_reports(report_dir=report_dir, rows=rows)
    return 1 if any_failure else 0


# ============================================================================
# Secrets loader
# ============================================================================


_REQUIRED_SECRETS: tuple[str, ...] = (
    "GH_PAT",
    "SKG_MONGODB_URI",
    "SKG_GDRIVE_FOLDER_ID",
    "KAGGLE_GDRIVE_TOKEN_JSON_B64",
    "KAGGLE_GDRIVE_CLIENT_SECRET_JSON_B64",
)


def load_secrets() -> dict[str, str]:
    """Return Kaggle secrets, falling back to environment variables for local testing."""
    fetch: Callable[[str], str]
    try:
        from kaggle_secrets import UserSecretsClient

        client = UserSecretsClient()
        fetch = client.get_secret  # type: ignore[assignment]
    except Exception:
        print("kaggle_secrets not available; reading from os.environ instead.", flush=True)

        def fetch(key: str) -> str:
            return os.environ[key]

    secrets: dict[str, str] = {}
    missing: list[str] = []
    for key in _REQUIRED_SECRETS:
        try:
            secrets[key] = fetch(key)
        except Exception:
            missing.append(key)
    if missing:
        raise RuntimeError(
            "Missing required Kaggle Secrets / env vars: "
            + ", ".join(missing)
            + ". See deploy/kaggle/README.md."
        )
    return secrets


# ============================================================================
# Main
# ============================================================================


def main() -> int:
    secrets = load_secrets()
    step_1_install_uv()
    repo_dir = step_2_clone_repo(repo=GITHUB_REPO, branch=GITHUB_BRANCH, pat=secrets["GH_PAT"])
    step_3_install_deps(repo_dir)
    step_4_verify_gpu(PDF_PARSING_OVERRIDES.get("accelerator_device", "cpu"))
    step_5_materialize_secrets(repo_dir=repo_dir, secrets=secrets)
    step_6_oauth_preflight(repo_dir)

    _section(7, 8, "Patch MongoDB runtime YAML")
    patch_mongodb_yaml(repo_dir=repo_dir, database_name=MONGODB_DATABASE)

    mode = BENCHMARK_MODE.strip().lower()
    if mode == "off":
        validate_command_for_kaggle(repo_dir=repo_dir)
        patch_artifact_yaml(repo_dir=repo_dir, overrides=PDF_PARSING_OVERRIDES)
        rc = step_8_run_pipeline(repo_dir=repo_dir, command=COMMAND, job_id=JOB_ID)
    elif mode in {"single", "matrix"}:
        if COMMAND.strip().lower() != "reprocess":
            print(
                "Benchmark mode detected; forcing command='reprocess' "
                "(COMMAND is ignored in this mode; use BENCHMARK_MODE='off' for run/continue).",
                flush=True,
            )
        preset_catalog, grid_presets = _build_grid_preset_catalog()
        if not grid_presets:
            raise ValueError("Grid search produced zero runnable candidates after pruning.")
        if mode == "single":
            idx = max(0, int(BENCHMARK_SINGLE_CANDIDATE_INDEX))
            idx = min(idx, len(grid_presets) - 1)
            presets = [grid_presets[idx]]
            print(
                f"Grid single mode: using candidate index={idx} id={presets[0]}",
                flush=True,
            )
        else:
            presets = grid_presets
        rc = run_benchmark_matrix(
            repo_dir=repo_dir,
            job_id=JOB_ID,
            presets=presets,
            repeats=BENCHMARK_REPEATS,
            preset_catalog=preset_catalog,
        )
    else:
        raise ValueError("BENCHMARK_MODE must be one of: off, single, matrix.")

    print(f"\nPipeline exit code: {rc}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
