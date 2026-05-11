from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from skg_pipeline.app.orchestrators.error_taxonomy import FatalPipelineError
from skg_pipeline.contracts.models.enums import ModuleEnum

_RUN_PIPELINE_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "ops" / "run_pipeline.py"
)
_MODULE_SPEC = importlib.util.spec_from_file_location(
    "scripts.ops.run_pipeline", _RUN_PIPELINE_PATH
)
if _MODULE_SPEC is None or _MODULE_SPEC.loader is None:
    raise RuntimeError("Failed to load scripts/ops/run_pipeline.py")
run_pipeline = importlib.util.module_from_spec(_MODULE_SPEC)
_MODULE_SPEC.loader.exec_module(run_pipeline)


def _install_bootstrap(monkeypatch, job_ids: list[str]) -> None:
    context = SimpleNamespace(
        job_repo=SimpleNamespace(get_all_job_ids=lambda: list(job_ids))
    )
    monkeypatch.setattr(
        run_pipeline.PipelineBootstrapper,
        "bootstrap",
        lambda config_path, shutdown=None: context,
    )


def test_run_with_job_id_still_works(monkeypatch) -> None:
    calls: list[tuple[str, list[ModuleEnum], dict[str, str]]] = []

    class _FakeEngine:
        def __init__(self, context) -> None:
            self.context = context

        def run_job(self, job_id, target_modules, collectors_config) -> int:
            calls.append((job_id, target_modules, collectors_config))
            return 0

    _install_bootstrap(monkeypatch, ["job-a", "job-b"])
    monkeypatch.setattr(run_pipeline, "PipelineEngine", _FakeEngine)
    monkeypatch.setattr(
        run_pipeline.sys,
        "argv",
        [
            "run_pipeline.py",
            "run",
            "--job-id",
            "job-123",
            "--modules",
            "OPENREVIEW_COLLECTION",
            "--collectors-config",
            '{"openreview":{"enabled":true}}',
        ],
    )

    exit_code = run_pipeline.main()

    assert exit_code == 0
    assert [call[0] for call in calls] == ["job-123"]
    assert calls[0][1] == [ModuleEnum.OPENREVIEW_COLLECTION]
    assert calls[0][2] == {"openreview": {"enabled": True}}


def test_run_all_jobs_loops_over_all_ids(monkeypatch) -> None:
    calls: list[str] = []

    class _FakeEngine:
        def __init__(self, context) -> None:
            self.context = context

        def run_job(self, job_id, target_modules, collectors_config) -> int:
            del target_modules
            del collectors_config
            calls.append(job_id)
            return 0

    _install_bootstrap(monkeypatch, ["job-1", "job-2", "job-3"])
    monkeypatch.setattr(run_pipeline, "PipelineEngine", _FakeEngine)
    monkeypatch.setattr(
        run_pipeline.sys,
        "argv",
        [
            "run_pipeline.py",
            "run",
            "--all-jobs",
            "--modules",
            "OPENREVIEW_COLLECTION",
            "--collectors-config",
            "{}",
        ],
    )

    exit_code = run_pipeline.main()

    assert exit_code == 0
    assert calls == ["job-1", "job-2", "job-3"]


def test_run_rejects_missing_job_selector(monkeypatch) -> None:
    calls: list[str] = []

    class _FakeEngine:
        def __init__(self, context) -> None:
            self.context = context

        def run_job(self, job_id, target_modules, collectors_config) -> int:
            del target_modules
            del collectors_config
            calls.append(job_id)
            return 0

    _install_bootstrap(monkeypatch, ["job-a"])
    monkeypatch.setattr(run_pipeline, "PipelineEngine", _FakeEngine)
    monkeypatch.setattr(
        run_pipeline.sys,
        "argv",
        [
            "run_pipeline.py",
            "run",
            "--modules",
            "OPENREVIEW_COLLECTION",
            "--collectors-config",
            "{}",
        ],
    )

    exit_code = run_pipeline.main()

    assert exit_code == 2
    assert calls == []


def test_run_rejects_both_job_id_and_all_jobs(monkeypatch) -> None:
    calls: list[str] = []

    class _FakeEngine:
        def __init__(self, context) -> None:
            self.context = context

        def run_job(self, job_id, target_modules, collectors_config) -> int:
            del target_modules
            del collectors_config
            calls.append(job_id)
            return 0

    _install_bootstrap(monkeypatch, ["job-a"])
    monkeypatch.setattr(run_pipeline, "PipelineEngine", _FakeEngine)
    monkeypatch.setattr(
        run_pipeline.sys,
        "argv",
        [
            "run_pipeline.py",
            "run",
            "--job-id",
            "job-1",
            "--all-jobs",
            "--modules",
            "OPENREVIEW_COLLECTION",
            "--collectors-config",
            "{}",
        ],
    )

    exit_code = run_pipeline.main()

    assert exit_code == 2
    assert calls == []


def test_run_all_jobs_continues_after_failure_and_returns_nonzero(monkeypatch) -> None:
    calls: list[str] = []

    class _FakeEngine:
        def __init__(self, context) -> None:
            self.context = context

        def run_job(self, job_id, target_modules, collectors_config) -> int:
            del target_modules
            del collectors_config
            calls.append(job_id)
            if job_id == "job-2":
                raise FatalPipelineError("RUN_FAILED", "job-2 failed")
            return 0

    _install_bootstrap(monkeypatch, ["job-1", "job-2", "job-3"])
    monkeypatch.setattr(run_pipeline, "PipelineEngine", _FakeEngine)
    monkeypatch.setattr(
        run_pipeline.sys,
        "argv",
        [
            "run_pipeline.py",
            "run",
            "--all-jobs",
            "--modules",
            "OPENREVIEW_COLLECTION",
            "--collectors-config",
            "{}",
        ],
    )

    exit_code = run_pipeline.main()

    assert calls == ["job-1", "job-2", "job-3"]
    assert exit_code == 1


def test_run_all_jobs_stops_and_propagates_sigint_exit_code(monkeypatch) -> None:
    calls: list[str] = []

    class _FakeEngine:
        def __init__(self, context) -> None:
            self.context = context

        def run_job(self, job_id, target_modules, collectors_config) -> int:
            del target_modules
            del collectors_config
            calls.append(job_id)
            if job_id == "job-2":
                return run_pipeline.ShutdownCoordinator.EXIT_SIGINT_DEFAULT
            return 0

    _install_bootstrap(monkeypatch, ["job-1", "job-2", "job-3"])
    monkeypatch.setattr(run_pipeline, "PipelineEngine", _FakeEngine)
    monkeypatch.setattr(
        run_pipeline.sys,
        "argv",
        [
            "run_pipeline.py",
            "run",
            "--all-jobs",
            "--modules",
            "OPENREVIEW_COLLECTION",
            "--collectors-config",
            "{}",
        ],
    )

    exit_code = run_pipeline.main()
    assert exit_code == run_pipeline.ShutdownCoordinator.EXIT_SIGINT_DEFAULT
    assert calls == ["job-1", "job-2"]


def test_run_all_jobs_stops_and_propagates_sigterm_exit_code(monkeypatch) -> None:
    calls: list[str] = []

    class _FakeEngine:
        def __init__(self, context) -> None:
            self.context = context

        def run_job(self, job_id, target_modules, collectors_config) -> int:
            del target_modules
            del collectors_config
            calls.append(job_id)
            if job_id == "job-1":
                return run_pipeline.ShutdownCoordinator.EXIT_SIGTERM_DEFAULT
            return 0

    _install_bootstrap(monkeypatch, ["job-1", "job-2"])
    monkeypatch.setattr(run_pipeline, "PipelineEngine", _FakeEngine)
    monkeypatch.setattr(
        run_pipeline.sys,
        "argv",
        [
            "run_pipeline.py",
            "run",
            "--all-jobs",
            "--modules",
            "OPENREVIEW_COLLECTION",
            "--collectors-config",
            "{}",
        ],
    )

    exit_code = run_pipeline.main()
    assert exit_code == run_pipeline.ShutdownCoordinator.EXIT_SIGTERM_DEFAULT
    assert calls == ["job-1"]
