"""Tests for ``deploy/kaggle/run_on_kaggle.py`` CLI construction (no Kaggle runtime)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load_run_on_kaggle():
    repo_root = Path(__file__).resolve().parents[3]
    path = repo_root / "deploy" / "kaggle" / "run_on_kaggle.py"
    spec = importlib.util.spec_from_file_location("run_on_kaggle_script", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_on_kaggle_script"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_build_pipeline_command_run_matches_run_pipeline_argv_order():
    mod = _load_run_on_kaggle()
    mod.RUN_MODULES = ["PDF_PARSING", "openreview_collection"]
    mod.RUN_COLLECTORS_CONFIG_JSON = '{"pdf_parsing": {}, "openreview_collection": {}}'
    mod.RUN_COLLECTORS_CONFIG_FILE = None
    mod.REPROCESS_FROM_MODULE = "PDF_PARSING"

    repo_dir = Path(__file__).resolve().parents[3]
    cmd = mod._build_pipeline_command(
        repo_dir=repo_dir,
        command="run",
        job_id="neurips_test",
    )
    cli = str(repo_dir / "scripts" / "ops" / "run_pipeline.py")
    assert cmd[:2] == [sys.executable, cli]
    assert cmd[2:8] == [
        "run",
        "--job-id",
        "neurips_test",
        "--modules",
        "PDF_PARSING",
        "openreview_collection",
    ]
    assert cmd[8] == "--collectors-config"
    cfg = json.loads(cmd[9])
    assert cfg == {"pdf_parsing": {}, "openreview_collection": {}}


def test_resolved_collectors_config_from_file(tmp_path: Path):
    mod = _load_run_on_kaggle()
    repo = tmp_path / "repo"
    repo.mkdir()
    cfg_path = repo / "cfg.json"
    cfg_path.write_text('{"a": 1}\n', encoding="utf-8")
    mod.RUN_COLLECTORS_CONFIG_FILE = "cfg.json"
    mod.RUN_COLLECTORS_CONFIG_JSON = "{}"
    out = mod._resolved_run_collectors_config_json(repo_dir=repo)
    assert json.loads(out) == {"a": 1}


def test_validate_command_run_requires_modules():
    mod = _load_run_on_kaggle()
    mod.COMMAND = "run"
    mod.JOB_ID = "j1"
    mod.RUN_MODULES = []
    mod.RUN_COLLECTORS_CONFIG_JSON = "{}"
    mod.RUN_COLLECTORS_CONFIG_FILE = None
    repo = Path(__file__).resolve().parents[3]
    try:
        mod.validate_command_for_kaggle(repo_dir=repo)
    except ValueError as exc:
        assert "RUN_MODULES" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
