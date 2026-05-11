# Kaggle Deployment Kit — `pdf_parsing` (GPU + Atlas live)

A single self-contained Python script (`run_on_kaggle.py`) that turns a fresh Kaggle GPU notebook into a remote runner for the `pdf_parsing` module against MongoDB Atlas + Google Drive.

> **Operations runbook** (full procedure, troubleshooting, manual-paste OAuth, resume): [`docs/governance/operations/pdf-parsing-kaggle-runbook.md`](../../docs/governance/operations/pdf-parsing-kaggle-runbook.md).

## TL;DR

1. New Kaggle Notebook — Settings → Accelerator: **GPU T4×2** (or P100), Internet **ON**.
2. Add-ons → **Secrets** → create the 5 entries below.
3. Paste the entire `run_on_kaggle.py` into one cell, edit constants at the top, hit **Run All**.
4. If a session times out, **Run All** again — the pipeline naturally resumes.

## Required Kaggle Secrets

| Secret name | How to produce it |
|---|---|
| `GH_PAT` | GitHub PAT with `repo` scope (read is enough). Revoke after thesis. |
| `SKG_MONGODB_URI` | `mongodb+srv://<user>:<pass>@<cluster>/<database>?retryWrites=true&w=majority&tls=true`. Database name **must match** the local one (`storage_path_template` includes `{database_name}`). |
| `SKG_GDRIVE_FOLDER_ID` | Drive folder ID (plain string). |
| `KAGGLE_GDRIVE_TOKEN_JSON_B64` | `base64 -w0 < checkpoints/gdrive/oauth_token.json` after a successful local run that pre-refreshed the token. |
| `KAGGLE_GDRIVE_CLIENT_SECRET_JSON_B64` | `base64 -w0 < <client_secret.json>`. Required for refresh + `manual_paste` fallback. |

The script automatically sets the rest (do **not** add to Secrets):

- `SKG_OBJECT_STORAGE_BACKEND=gdrive`
- `SKG_GDRIVE_TOKEN_PATH=checkpoints/gdrive/oauth_token.json`
- `SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH=deploy/kaggle/.gdrive_client_secret.json`
- `SKG_GDRIVE_ALLOW_INTERACTIVE_AUTH=true`
- `SKG_GDRIVE_INTERACTIVE_AUTH_MODE=manual_paste`
- `SKG_LOG_FORMAT=plain`

## Editable constants in `run_on_kaggle.py`

```python
GITHUB_REPO = "duyhxm/skg-data-pipeline"
GITHUB_BRANCH = "main"
JOB_ID = "neurips_21_conference"
COMMAND = "continue"          # "run" | "continue" | "reprocess"
MONGODB_DATABASE = "skg_pipeline_test_pdf_download"
# When COMMAND == "run" (first execution for a job already registered in Mongo):
RUN_MODULES = ["PDF_PARSING"]
RUN_COLLECTORS_CONFIG_JSON = '{"pdf_parsing": {}}'   # or set RUN_COLLECTORS_CONFIG_FILE
RUN_COLLECTORS_CONFIG_FILE = None                    # e.g. "config/kaggle/my_collectors.json"
PDF_PARSING_OVERRIDES = {
    "workers": 2,
    "concurrency_batch_size": 4,
    "docling_concurrency_mode": "process_pool_safe",
    "docling_max_workers": 2,
    "process_cuda_device_ids": [0, 1],
    "process_task_timeout_seconds": 300,
    "shutdown_drain_timeout_seconds": 600,
    "accelerator_device": "cuda",
    "accelerator_num_threads": 4,
    "do_table_structure": True,
    "do_ocr": False,
}
```

### `COMMAND="run"`

Use **`run`** when the job row exists in `pipeline_jobs` but you have **never** started (or cannot resume) a run via **`continue`**—for example jobs created or seeded only on Atlas. This invokes the same CLI as local:

`python scripts/ops/run_pipeline.py run --job-id … --modules … --collectors-config …`

Set **`RUN_MODULES`** to `ModuleEnum` names (same strings as local CLI). Provide collectors as inline JSON (**`RUN_COLLECTORS_CONFIG_JSON`**) or a repo-relative file (**`RUN_COLLECTORS_CONFIG_FILE`**). After a successful first run, prefer **`continue`** for follow-up sessions.

## Benchmark mode (single file, no extra scripts)

The runner now supports a built-in **grid-search benchmark** wrapper:

```python
BENCHMARK_MODE = "off"      # "off" | "single" | "matrix"
BENCHMARK_SINGLE_CANDIDATE_INDEX = 0
BENCHMARK_REPEATS = 1
BENCHMARK_REPORT_DIR = "/kaggle/working/benchmark_reports"
BENCHMARK_MAX_GRID_RUNS = 24
```

Grid search sweeps four axes:

- `workers`: `1`, `2`, `3` (includes oversubscribe probes for T4x2).
- `docling_max_workers`: `1`, `2`.
- `accelerator_num_threads`: `4`, `6`, `8`.
- `concurrency_batch_size`: `2`, `4`, `8`.

Behavior by mode:

- `off`:
  - keeps legacy one-shot behavior,
  - respects `COMMAND` exactly (`"run"`, `"continue"`, or `"reprocess"`).
- `single` / `matrix`:
  - forces pipeline command to `reprocess --from-module PDF_PARSING`,
  - forces subprocess log format to JSON for metric parsing,
  - builds candidate catalog from the grid space, prunes risky combinations, sorts by 2-GPU saturation heuristic, then runs selected candidates,
  - writes reports to `BENCHMARK_REPORT_DIR`:
    - `summary.csv` (one row per `(candidate, run_idx)` with full KPI columns + `eligible` flag),
    - `summary.md` (table + sort-key explanation + winner block),
    - `<candidate>_run<k>.log` (raw JSON lines),
    - `<candidate>_run<k>.nvidia.csv` (GPU samples).

### KPIs and winner selection

The wrapper computes the KPI set defined in `.cursor/plans/benchmark_kpi_plan_7b05217d.plan.md`:

- **Outcome** — `processed_count`, `failed_count`, `failure_rate = failed / max(processed + failed, 1)`.
- **Speed** — `wall_seconds` (perf_counter), `goodput_ppm = processed / (wall_seconds/60)` (KPI #1), `throughput_ppm = (processed + failed) / (wall_seconds/60)`.
- **Latency stability** — `parse_median_ms`, `parse_p95_ms` over `total_parse_duration_ms` from `stage4_pdf_parsing_paper_completed`.
- **GPU utilization** — `gpu_util_mean_pct` per GPU, `gpu_balance_ratio = min/max`, `gpu_mem_peak_mb_max` (max VRAM peak across GPUs).
- **Validity flags** — `cuda_available`, `interrupted`, `metrics_parser_warning`.

Eligibility (hard filter — drops the run before ranking) requires **all** of:

- `exit_code == 0`,
- `cuda_available is True`,
- `interrupted is False`,
- `metrics_parser_warning is False`.

A non-zero `failed_count` does **not** disqualify a run; failures from corrupt PDFs are normal and are captured by `failure_rate`.

Eligible runs are sorted by (descending):

1. `goodput_ppm` (primary — successful papers per minute)
2. `failure_rate` (lower is better)
3. `parse_p95_ms` (lower is better — latency stability)
4. `gpu_balance_ratio` (higher is better — uses both GPUs)
5. `gpu_mem_peak_mb_max` (lower is better — VRAM safety margin)

Top-1 after sort is the winner.

Mode details:

- `single`: run exactly one grid candidate at index `BENCHMARK_SINGLE_CANDIDATE_INDEX` after sorting.
- `matrix`: run all retained candidates (up to `BENCHMARK_MAX_GRID_RUNS`).

Winner promotion flow:

1. Run benchmark (`single` or `matrix`) on test DB/job.
2. Read the `BENCHMARK WINNER` block printed at the end (also appended to `summary.md`).
   The block now includes `goodput_ppm`, `failure_rate`, `parse_p95_ms`, `gpu_balance_ratio`, and `gpu_mem_peak_mb`.
3. Copy the 4 winner fields into `PDF_PARSING_OVERRIDES`:
   - `workers`
   - `docling_max_workers`
   - `accelerator_num_threads`
   - `concurrency_batch_size`
4. Set `BENCHMARK_MODE="off"`.
5. Switch `JOB_ID` + `MONGODB_DATABASE` to production.
6. Set `COMMAND="continue"` and run again.

Note: every benchmark `reprocess` run creates one extra `JobVersion` in MongoDB. On matrix mode, total extra versions = `retained_grid_candidates * BENCHMARK_REPEATS`.

## What each step does

| Step | Action | Notes |
|---|---|---|
| 1 | `pip install uv` | Idempotent. |
| 2 | `git clone` (or `git fetch && reset --hard`) | Idempotent. Strips PAT from the on-disk remote URL. |
| 3 | `uv pip install --system -e ".[kaggle-parser]"` (fallback: `pip`) | Installs into Kaggle's system Python so the pre-installed PyTorch CUDA wheel is reused (no multi-GB download). |
| 4 | `nvidia-smi -L` + `torch.cuda.is_available()` | Hard-fails when `accelerator_device='cuda'` is requested but no CUDA. |
| 5 | Decode b64 secrets → token + client secret on disk; export env vars | OAuth flag set to `manual_paste`. |
| 6 | `ensure_gdrive_oauth_token_ready_for_process_pool(...)` | **Runs in parent.** If the token cannot be refreshed, prints the auth URL and reads the redirect URL via `input()`. |
| 7 | Patch runtime YAMLs in-place | Always forces `config/runtime/mongodb.yaml.database = MONGODB_DATABASE`; `artifact.yaml` is patched with baseline overrides (`off`) or grid-candidate overrides (benchmark). |
| 8 | Run pipeline / benchmark driver | `off`: one-shot `{continue|reprocess}`. `single|matrix`: benchmark loop with forced `reprocess`, JSON-log capture, summary generation, winner printout. |

## Resume after a Kaggle session timeout

Simply **Run All** again. The mode-aware query in `_build_query_filter` skips papers whose `artifacts.markdown` already exists. No Mongo or GDrive cleanup is required.

## Headless OAuth (`manual_paste`)

If step 6 cannot refresh the token, the script prints:

```
GDrive OAuth required — open this URL in YOUR browser:
https://accounts.google.com/o/oauth2/auth?...
After granting access, the browser will be redirected to http://localhost:8080/?...
That page will FAIL to load (no localhost server here). That is expected.
Copy the FULL URL from the browser address bar (with ?state=...&code=...) and paste:
======================================================================
Redirect URL: _
```

Open the URL in your personal browser, complete the grant, copy the redirect URL from the address bar (load failure is expected), paste it back into the Kaggle prompt. Token is persisted to `oauth_token.json` and the pipeline proceeds.

## Why one self-contained file (no notebook, no kit)

- Zero "stale cell state" risk: the cell is the source of truth.
- No external Kaggle Dataset upload or auxiliary files to maintain.
- Re-running is the resume mechanism (`git fetch`, deps already installed, mode-aware query).

## See also

- Design spec: [`docs/designs/pipelines/04-artifact-processing/modules/pdf-parsing.md`](../../docs/designs/pipelines/04-artifact-processing/modules/pdf-parsing.md) (§10.3, §10.4)
- Operations runbook: [`docs/governance/operations/pdf-parsing-kaggle-runbook.md`](../../docs/governance/operations/pdf-parsing-kaggle-runbook.md)
- GDrive multiprocess runbook: [`docs/governance/operations/pdf-parsing-gdrive-multiprocess-runbook.md`](../../docs/governance/operations/pdf-parsing-gdrive-multiprocess-runbook.md)
