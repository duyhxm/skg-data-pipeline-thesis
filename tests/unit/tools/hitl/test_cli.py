from __future__ import annotations

import io
from contextlib import redirect_stdout

import pytest

from skg_pipeline.tools.hitl.cli import build_parser, run


def test_export_parser_requires_expected_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "export",
            "--profile",
            "dev",
            "--format",
            "csv",
            "--out",
            "/tmp/out.csv",
        ]
    )

    assert args.command == "export"
    assert args.profile == "dev"
    assert args.format == "csv"
    assert args.job_id is None
    assert args.run_id is None
    assert args.out == "/tmp/out.csv"


def test_export_parser_enforces_required_flags() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "export",
                "--job-id",
                "job-1",
            ]
        )


def test_import_parser_requires_expected_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "import",
            "--profile",
            "dev",
            "--format",
            "csv",
            "--in",
            "/tmp/reviewed.csv",
            "--reviewer",
            "alice",
        ]
    )

    assert args.command == "import"
    assert args.profile == "dev"
    assert args.format == "csv"
    assert args.in_path == "/tmp/reviewed.csv"
    assert args.reviewer == "alice"
    assert args.run_id is None


def test_import_parser_enforces_required_flags() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "import",
                "--reviewer",
                "alice",
            ]
        )


def test_run_export_passes_out_override_to_engine(monkeypatch) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "export",
            "--profile",
            "dev",
            "--job-id",
            "job-1",
            "--format",
            "jsonl",
            "--run-id",
            "hitl_20260427_090000_deadbeef",
            "--out",
            "/tmp/out.jsonl",
        ]
    )

    calls: list[tuple[str, dict[str, object]]] = []

    class _FakeEngine:
        def run_export(self, **kwargs):
            calls.append(("export", kwargs))
            return {
                "exported_count": 1,
                "total_count": 3,
                "file_format": "jsonl",
                "export_path": "/tmp/out.jsonl",
                "review_path": "/tmp/reviewed.jsonl",
                "run_id": "hitl_20260427_090000_deadbeef",
            }

        def run_import(self, **kwargs):
            del kwargs
            raise AssertionError("run_import should not be called")

    monkeypatch.setattr("skg_pipeline.tools.hitl.cli._build_engine", lambda: _FakeEngine())

    stdout = io.StringIO()
    with redirect_stdout(stdout):
        assert run(args) == 0
    output = stdout.getvalue()
    assert "HITL export summary: 1/3 papers in QUARANTINED state." in output
    assert calls == [
        (
            "export",
            {
                "profile": "dev",
                "job_id": "job-1",
                "run_id": "hitl_20260427_090000_deadbeef",
                "out": "/tmp/out.jsonl",
                "file_format": "jsonl",
            },
        )
    ]


def test_run_import_passes_in_path_to_engine(monkeypatch) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "import",
            "--profile",
            "dev",
            "--format",
            "csv",
            "--in",
            "/tmp/reviewed.csv",
            "--reviewer",
            "alice",
            "--run-id",
            "hitl_20260427_090000_deadbeef",
        ]
    )

    calls: list[tuple[str, dict[str, object]]] = []

    class _FakeEngine:
        def run_export(self, **kwargs):
            del kwargs
            raise AssertionError("run_export should not be called")

        def run_import(self, **kwargs):
            calls.append(("import", kwargs))
            return {"patched_count": 1}

    monkeypatch.setattr("skg_pipeline.tools.hitl.cli._build_engine", lambda: _FakeEngine())

    assert run(args) == 0
    assert calls == [
        (
            "import",
            {
                "profile": "dev",
                "reviewer": "alice",
                "run_id": "hitl_20260427_090000_deadbeef",
                "input_path": "/tmp/reviewed.csv",
                "file_format": "csv",
            },
        )
    ]


def test_run_export_prints_zero_quarantined_hint(monkeypatch) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "export",
            "--profile",
            "dev",
            "--format",
            "csv",
        ]
    )

    class _FakeEngine:
        def run_export(self, **kwargs):
            del kwargs
            return {
                "exported_count": 0,
                "total_count": 10,
                "file_format": "csv",
                "export_path": "/tmp/quarantined.csv",
                "review_path": "/tmp/reviewed.csv",
                "run_id": "hitl_20260427_090000_deadbeef",
            }

        def run_import(self, **kwargs):
            del kwargs
            raise AssertionError("run_import should not be called")

    monkeypatch.setattr("skg_pipeline.tools.hitl.cli._build_engine", lambda: _FakeEngine())

    stdout = io.StringIO()
    with redirect_stdout(stdout):
        assert run(args) == 0
    output = stdout.getvalue()
    assert "No QUARANTINED papers found." in output
