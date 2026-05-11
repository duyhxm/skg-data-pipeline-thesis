from __future__ import annotations

import logging
from concurrent.futures import TimeoutError
from concurrent.futures.process import BrokenProcessPool
from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow import (
    PdfParsingWorkflow,
    ProcessTimeoutError,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_parsing.errors import (
    MarkdownStorageUploadError,
    PdfParseEmptyResultError,
    PdfParseEngineError,
    PdfStorageReadError,
)


def _runtime_config() -> MagicMock:
    runtime_config = MagicMock()
    runtime_config.storage.backend = "local"
    runtime_config.storage.local.root_dir = "data/02_interim/object_storage"
    runtime_config.stages.artifact.pdf_parsing.model_dump.return_value = {
        "batch_size": 25,
        "workers": 1,
        "concurrency_batch_size": 10,
        "docling_concurrency_mode": "safe_thread_local",
        "docling_max_workers": 4,
        "process_start_method": "spawn",
        "process_task_timeout_seconds": 180.0,
        "parse_parts": ["p1", "rest"],
        "parser_engine": "docling",
        "do_ocr": False,
        "do_table_structure": True,
        "storage_path_template": (
            "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}"
        ),
    }
    runtime_config.mongodb.database = "skg_pipeline"
    return runtime_config


def _paper_projection(paper_id: str = "paper_1", split_mode: str = "multi_page") -> dict:
    return {
        "paper_id": paper_id,
        "core": {
            "primary_source": "openreview",
            "venue": {"name": "NeurIPS", "track": "main"},
            "publication_year": 2025,
        },
        "artifacts": {"pdf": {"metadata": {"split_mode": split_mode}}},
    }


def _page_rows(*paper_docs: dict, id_prefix: str = "oid") -> list[dict]:
    """Projection rows as returned by `find_projection_page` (require `_id` for paging)."""

    return [{**doc, "_id": f"{id_prefix}_{index}"} for index, doc in enumerate(paper_docs)]


def _paged_side_effect(*pages: list[dict]) -> list[list[dict]]:
    """Sequence of pages for `find_projection_page` side_effect; ends with empty page."""

    return [*pages, []]


@pytest.mark.parametrize("execution_mode", ["run", "continue"])
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.PdfParsingWorker"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.DoclingPdfParserAdapter"
)
def test_pdf_parsing_flow_run_continue_use_strict_filter_and_patch_dot_paths(
    _mock_parser_cls: MagicMock,
    mock_worker_cls: MagicMock,
    execution_mode: str,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection()),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {
        "artifact_id": "markdown_paper_1",
        "artifact_type": "markdown",
        "storage_location": "storage://md/p1.md",
    }
    mock_worker = mock_worker_cls.return_value
    mock_worker.process_paper.return_value = (
        fake_artifact,
        {"effective_parts": ["p1", "rest"], "total_parse_duration_ms": 11},
    )

    result = workflow.execute(
        job_id="job_1",
        run_id="run_1",
        config={"execution_mode": execution_mode},
    )

    first_find = paper_repo.find_projection_page.call_args_list[0]
    find_kwargs = first_find.kwargs
    assert find_kwargs["page_size"] == 25
    assert find_kwargs["last_seen_id"] is None
    assert find_kwargs["query_filter"] == {
        "audit.job_id": "job_1",
        "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
        "artifacts.pdf": {"$exists": True},
        "governance.module_completion.pdf_parsing": {"$ne": True},
        "governance.module_failures.pdf_parsing.error_type": {"$ne": "TERMINAL"},
    }
    assert find_kwargs["fields"] == [
        "paper_id",
        "core.primary_source",
        "core.venue.name",
        "core.venue.track",
        "core.publication_year",
        "artifacts.pdf.metadata.split_mode",
        "governance.module_completion.pdf_parsing",
        "governance.module_failures.pdf_parsing",
        "governance.module_failures.quality_gate.error_type",
    ]

    raw_doc = raw_repo.insert_responses.call_args.args[0][0]
    assert raw_doc.response_id.startswith("pdf_parsing_job_1_")
    assert raw_doc.source_type == "local_model"
    assert raw_doc.source_name == "docling"
    assert raw_doc.is_success is True

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["paper_id"] == "paper_1"
    assert patch_payload["blocks"]["artifacts.markdown"]["artifact_type"] == "markdown"
    assert patch_payload["blocks"]["artifacts.raw_references.pdf_parsing"] == raw_doc.response_id
    assert "artifacts" not in patch_payload["blocks"]
    worker_payload = mock_worker.process_paper.call_args.args[0]
    assert worker_payload["database_name"] == "skg_pipeline"
    assert result["processed_count"] == 1
    assert result["failed_count"] == 0


def test_pdf_parsing_flow_reprocess_mode_uses_rollback_safe_filter_only():
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.return_value = []
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    result = workflow.execute(
        job_id="job_1",
        run_id="run_1",
        config={"execution_mode": "reprocess"},
    )

    find_kwargs = paper_repo.find_projection_page.call_args_list[0].kwargs
    assert find_kwargs["page_size"] == 25
    assert find_kwargs["last_seen_id"] is None
    assert find_kwargs["query_filter"] == {
        "audit.job_id": "job_1",
        "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
        "artifacts.pdf": {"$exists": True},
    }
    assert "artifacts.markdown" not in find_kwargs["query_filter"]
    assert "artifacts.raw_references.pdf_parsing" not in find_kwargs["query_filter"]
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0


def test_pdf_parsing_flow_disabled_by_config_returns_immediately_with_zero_counts():
    """enabled=False must short-circuit before any DB/parser/storage access."""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    result = workflow.execute(
        job_id="job_disabled",
        run_id="run_disabled",
        config={"enabled": False},
    )

    assert result["processed_count"] == 0
    assert result["failed_count"] == 0
    assert result["message"] == "skipped: disabled by config"

    paper_repo.find_projection_page.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()
    raw_repo.insert_responses.assert_not_called()


def test_pdf_parsing_flow_projection_flattening():
    projection_payload = PdfParsingWorkflow._projection_to_worker_payload(_paper_projection())
    assert projection_payload["venue_name"] == "NeurIPS"
    assert projection_payload["venue_track"] == "main"
    assert projection_payload["split_mode"] == "multi_page"


def test_pdf_parsing_flow_rejects_unsupported_parser_engine_override():
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    with pytest.raises(ValueError, match="parser_engine currently supports only 'docling'"):
        workflow.execute(
            job_id="job_invalid_engine",
            run_id="run_invalid_engine",
            config={"parser_engine": "marker"},
        )


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.PdfParsingWorker"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.DoclingPdfParserAdapter"
)
def test_pdf_parsing_flow_applies_governance_promotion_only_on_success(
    _mock_parser_cls: MagicMock,
    mock_worker_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_ok"), _paper_projection("paper_fail")),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "markdown_paper_ok"}
    mock_worker = mock_worker_cls.return_value
    mock_worker.process_paper.side_effect = [
        (fake_artifact, {"effective_parts": ["p1"]}),
        RuntimeError("parse boom"),
    ]

    result = workflow.execute(
        job_id="job_2",
        run_id="run_2",
        config={
            "workers": 2,
            "concurrency_batch_size": 2,
        },
    )

    assert result["processed_count"] == 1
    assert result["failed_count"] == 1

    assert paper_repo.bulk_patch_blocks.call_count == 1
    patch_batch = paper_repo.bulk_patch_blocks.call_args.args[0]
    patches_by_paper = {entry["paper_id"]: entry for entry in patch_batch}

    ok_patch = patches_by_paper["paper_ok"]
    fail_patch = patches_by_paper["paper_fail"]

    # T-08: governance.state must NOT be set by workflow (engine bulk update)
    assert "governance.state" not in ok_patch["blocks"]
    assert "artifacts.markdown" in ok_patch["blocks"]

    assert "artifacts.markdown" not in fail_patch["blocks"]
    assert "artifacts.raw_references.pdf_parsing" in fail_patch["blocks"]

    assert raw_repo.insert_responses.call_count == 1
    raw_batch = raw_repo.insert_responses.call_args.args[0]
    raw_by_success = {doc.is_success: doc for doc in raw_batch}
    assert raw_by_success[True].is_success is True
    assert raw_by_success[False].is_success is False
    assert raw_by_success[False].error_details is not None


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.PdfParsingWorker"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.DoclingPdfParserAdapter"
)
def test_pdf_parsing_flow_rerun_overwrites_same_deterministic_response_id(
    _mock_parser_cls: MagicMock,
    mock_worker_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = [
        *_paged_side_effect(_page_rows(_paper_projection("paper_stable"))),
        *_paged_side_effect(_page_rows(_paper_projection("paper_stable"))),
    ]
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "markdown_paper_stable"}
    mock_worker = mock_worker_cls.return_value
    mock_worker.process_paper.return_value = (
        fake_artifact,
        {"effective_parts": ["p1"], "total_parse_duration_ms": 5},
    )

    workflow.execute(
        job_id="job_3",
        run_id="run_1",
        config={"workers": 2, "concurrency_batch_size": 1},
    )
    workflow.execute(
        job_id="job_3",
        run_id="run_2",
        config={"workers": 2, "concurrency_batch_size": 1},
    )

    first_doc = raw_repo.insert_responses.call_args_list[0].args[0][0]
    second_doc = raw_repo.insert_responses.call_args_list[1].args[0][0]
    assert first_doc.response_id == second_doc.response_id
    assert first_doc.run_id == "run_1"
    assert second_doc.run_id == "run_2"

    first_patch = paper_repo.bulk_patch_blocks.call_args_list[0].args[0][0]
    second_patch = paper_repo.bulk_patch_blocks.call_args_list[1].args[0][0]
    assert (
        first_patch["blocks"]["artifacts.raw_references.pdf_parsing"]
        == second_patch["blocks"]["artifacts.raw_references.pdf_parsing"]
    )


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow._SystemCpuPeakTracker"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.PdfParsingWorker"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.DoclingPdfParserAdapter"
)
def test_pdf_parsing_flow_logs_structured_events_and_failure_fields(
    _mock_parser_cls: MagicMock,
    mock_worker_cls: MagicMock,
    mock_cpu_tracker_cls: MagicMock,
    caplog: pytest.LogCaptureFixture,
):
    mock_cpu = MagicMock()
    mock_cpu.stop_and_collect.return_value = {
        "cpu_peak_system_wide_pct": 77.5,
        "logical_cpu_count": 8,
        "sampling_basis": "peak_over_interval_samples_system_wide",
        "sample_interval_s": 0.35,
    }
    mock_cpu_tracker_cls.return_value = mock_cpu

    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_ok"), _paper_projection("paper_fail")),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {
        "artifact_id": "markdown_paper_ok",
        "artifact_type": "markdown",
    }
    mock_worker = mock_worker_cls.return_value
    mock_worker.process_paper.side_effect = [
        (fake_artifact, {"effective_parts": ["p1"], "total_parse_duration_ms": 7}),
        RuntimeError("parse boom"),
    ]

    caplog.set_level(
        logging.INFO,
        logger="skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow",
    )
    result = workflow.execute(
        job_id="job_logging",
        run_id="run_logging",
        config={"execution_mode": "run"},
    )

    assert result["processed_count"] == 1
    assert result["failed_count"] == 1

    events = [getattr(record, "event", None) for record in caplog.records]
    assert "stage4_pdf_parsing_started" in events
    assert "stage4_pdf_parsing_paper_started" in events
    assert "stage4_pdf_parsing_paper_completed" in events
    assert "stage4_pdf_parsing_paper_failed" in events
    assert "stage4_pdf_parsing_completed" in events

    started_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_parsing_started"
    )
    assert getattr(started_event, "workers", None) == 1
    assert getattr(started_event, "batch_index", None) == 0
    assert getattr(started_event, "submitted_count", None) == 0
    assert getattr(started_event, "completed_count", None) == 0

    paper_started_events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_parsing_paper_started"
    ]
    assert [getattr(record, "paper_index", None) for record in paper_started_events] == [1, 2]
    assert [getattr(record, "papers_total", None) for record in paper_started_events] == [1, 2]

    failed_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_parsing_paper_failed"
    )
    assert getattr(failed_event, "error_class", None) == "RuntimeError"
    assert getattr(failed_event, "error_message", None) == "parse boom"

    completed_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_parsing_completed"
    )
    assert getattr(completed_event, "workers", None) == 1
    assert getattr(completed_event, "submitted_count", None) == 2
    assert getattr(completed_event, "completed_count", None) == 2
    assert getattr(completed_event, "batch_index", None) == 1
    assert getattr(completed_event, "wall_seconds", None) is not None
    assert getattr(completed_event, "goodput_ppm", None) is not None
    assert getattr(completed_event, "throughput_ppm", None) is not None
    assert getattr(completed_event, "cpu_peak_system_wide_pct", None) == 77.5
    assert getattr(completed_event, "logical_cpu_count", None) == 8
    assert "goodput_ppm=" in (completed_event.getMessage() or "")
    assert "cpu_peak_system_wide_pct=77.5" in (completed_event.getMessage() or "")
    mock_cpu.start.assert_called_once()
    mock_cpu.stop_and_collect.assert_called_once()


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.PdfParsingWorker"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.DoclingPdfParserAdapter"
)
def test_pdf_parsing_flow_safe_thread_local_workers_gt1_forces_single_worker(
    _mock_parser_cls: MagicMock,
    mock_worker_cls: MagicMock,
    caplog: pytest.LogCaptureFixture,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(
            _paper_projection("paper_slow"),
            _paper_projection("paper_fast"),
            _paper_projection("paper_fail"),
        ),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "markdown"}
    def _side_effect(payload: dict):
        if payload["paper_id"] == "paper_fail":
            raise RuntimeError("boom")
        return fake_artifact, {"effective_parts": ["p1"], "total_parse_duration_ms": 1}

    mock_worker = mock_worker_cls.return_value
    mock_worker.process_paper.side_effect = _side_effect

    caplog.set_level(
        logging.INFO,
        logger="skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow",
    )
    result = workflow.execute(
        job_id="job_conc",
        run_id="run_conc",
        config={
            "workers": 3,
            "concurrency_batch_size": 3,
            "docling_concurrency_mode": "safe_thread_local",
        },
    )

    assert result["processed_count"] == 2
    assert result["failed_count"] == 1
    assert raw_repo.insert_responses.call_count == 1
    assert paper_repo.bulk_patch_blocks.call_count == 1
    assert len(raw_repo.insert_responses.call_args.args[0]) == 3
    assert len(paper_repo.bulk_patch_blocks.call_args.args[0]) == 3
    raw_docs = raw_repo.insert_responses.call_args.args[0]
    patch_batch = paper_repo.bulk_patch_blocks.call_args.args[0]
    assert all(doc.response_id.startswith("pdf_parsing_job_conc_") for doc in raw_docs)

    patches_by_paper = {entry["paper_id"]: entry["blocks"] for entry in patch_batch}
    response_by_paper = {
        "paper_slow": workflow._response_id(job_id="job_conc", paper_id="paper_slow"),
        "paper_fast": workflow._response_id(job_id="job_conc", paper_id="paper_fast"),
        "paper_fail": workflow._response_id(job_id="job_conc", paper_id="paper_fail"),
    }
    for paper_id, expected_response_id in response_by_paper.items():
        blocks = patches_by_paper[paper_id]
        assert blocks["artifacts.raw_references.pdf_parsing"] == expected_response_id
        assert "artifacts" not in blocks
    assert "artifacts.markdown" in patches_by_paper["paper_slow"]
    assert "artifacts.markdown" in patches_by_paper["paper_fast"]
    assert "artifacts.markdown" not in patches_by_paper["paper_fail"]

    adjusted_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_parsing_concurrency_adjusted"
    )
    assert getattr(adjusted_event, "configured_workers", None) == 3
    assert getattr(adjusted_event, "effective_workers", None) == 1
    deprecation_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_parsing_thread_mode_deprecated"
    )
    assert getattr(deprecation_event, "configured_workers", None) == 3
    assert getattr(deprecation_event, "effective_workers", None) == 1


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.PdfParsingWorker"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.DoclingPdfParserAdapter"
)
def test_pdf_parsing_flow_concurrent_logs_include_coherent_concurrency_fields(
    _mock_parser_cls: MagicMock,
    mock_worker_cls: MagicMock,
    caplog: pytest.LogCaptureFixture,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(
            _paper_projection("paper_1"),
            _paper_projection("paper_2"),
            _paper_projection("paper_3"),
        ),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "md"}
    mock_worker = mock_worker_cls.return_value
    mock_worker.process_paper.side_effect = [
        (fake_artifact, {"effective_parts": ["p1"], "total_parse_duration_ms": 3}),
        RuntimeError("parse 2 failed"),
        (fake_artifact, {"effective_parts": ["rest"], "total_parse_duration_ms": 5}),
    ]

    caplog.set_level(
        logging.INFO,
        logger="skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow",
    )
    result = workflow.execute(
        job_id="job_log_conc",
        run_id="run_log_conc",
        config={"workers": 2, "concurrency_batch_size": 2},
    )
    assert result["processed_count"] == 2
    assert result["failed_count"] == 1

    paper_completion_events = [
        record
        for record in caplog.records
        if getattr(record, "event", None)
        in {"stage4_pdf_parsing_paper_completed", "stage4_pdf_parsing_paper_failed"}
    ]
    assert len(paper_completion_events) == 3
    assert all(getattr(record, "workers", None) == 1 for record in paper_completion_events)
    assert all(getattr(record, "batch_index", None) in {1, 2} for record in paper_completion_events)
    assert all(
        isinstance(getattr(record, "submitted_count", None), int)
        for record in paper_completion_events
    )
    completion_counts = [
        getattr(record, "completed_count", None) for record in paper_completion_events
    ]
    assert sorted(completion_counts) == [1, 2, 3]
    assert max(getattr(record, "submitted_count", None) for record in paper_completion_events) == 3

    failure_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_parsing_paper_failed"
    )
    assert getattr(failure_event, "error_class", None) == "RuntimeError"
    assert getattr(failure_event, "error_message", None) == "parse 2 failed"
    assert getattr(failure_event, "paper_index", None) in {1, 2, 3}
    assert getattr(failure_event, "papers_total", None) in {2, 3}

    final_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_parsing_completed"
    )
    assert getattr(final_event, "workers", None) == 1
    assert getattr(final_event, "submitted_count", None) == 3
    assert getattr(final_event, "completed_count", None) == 3
    assert getattr(final_event, "batch_index", None) == 2


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.PdfParsingWorker"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.DoclingPdfParserAdapter"
)
def test_pdf_parsing_flow_streams_cursor_without_full_materialization(
    _mock_parser_cls: MagicMock,
    mock_worker_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    records = [_paper_projection(f"paper_{index}") for index in range(5)]
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(records[0], records[1], id_prefix="p0"),
        _page_rows(records[2], records[3], id_prefix="p1"),
        _page_rows(records[4], id_prefix="p2"),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "md"}
    mock_worker = mock_worker_cls.return_value
    mock_worker.process_paper.return_value = (fake_artifact, {"effective_parts": ["p1"]})

    result = workflow.execute(
        job_id="job_stream",
        run_id="run_stream",
        config={"workers": 2, "concurrency_batch_size": 2},
    )

    assert result["processed_count"] == 5
    assert result["failed_count"] == 0
    assert paper_repo.find_projection_page.call_count == 4
    assert raw_repo.insert_responses.call_count == 3
    assert paper_repo.bulk_patch_blocks.call_count == 3
    assert [len(call.args[0]) for call in raw_repo.insert_responses.call_args_list] == [2, 2, 1]
    assert [len(call.args[0]) for call in paper_repo.bulk_patch_blocks.call_args_list] == [2, 2, 1]


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.PdfParsingWorker"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.DoclingPdfParserAdapter"
)
def test_pdf_parsing_flow_safe_thread_local_reuses_single_fallback_worker(
    mock_parser_cls: MagicMock,
    mock_worker_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(
            _paper_projection("paper_1"),
            _paper_projection("paper_2"),
            _paper_projection("paper_3"),
            _paper_projection("paper_4"),
            _paper_projection("paper_5"),
        ),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "md"}

    parser_instances: list[MagicMock] = []
    worker_instances: list[MagicMock] = []

    def _new_parser(*args, **kwargs):
        parser = MagicMock()
        parser_instances.append(parser)
        return parser

    def _new_worker(*args, **kwargs):
        worker = MagicMock()
        worker.parser = kwargs["parser"]
        worker.process_paper.return_value = (
            fake_artifact,
            {"effective_parts": ["p1"], "total_parse_duration_ms": 1},
        )
        worker_instances.append(worker)
        return worker

    mock_parser_cls.side_effect = _new_parser
    mock_worker_cls.side_effect = _new_worker

    result = workflow.execute(
        job_id="job_safety",
        run_id="run_safety",
        config={
            "workers": 2,
            "concurrency_batch_size": 5,
            "docling_concurrency_mode": "safe_thread_local",
        },
    )

    assert result["processed_count"] == 5
    assert result["failed_count"] == 0
    assert mock_parser_cls.call_count == 1
    assert mock_worker_cls.call_count == 1
    assert len({id(instance) for instance in parser_instances}) == mock_parser_cls.call_count
    assert len({id(instance) for instance in worker_instances}) == mock_worker_cls.call_count


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.PdfParsingWorker"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.DoclingPdfParserAdapter"
)
def test_pdf_parsing_flow_serial_mode_forces_one_worker(
    _mock_parser_cls: MagicMock,
    mock_worker_cls: MagicMock,
    caplog: pytest.LogCaptureFixture,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_1"), _paper_projection("paper_2")),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "md"}
    mock_worker = mock_worker_cls.return_value
    mock_worker.process_paper.return_value = (
        fake_artifact,
        {"effective_parts": ["p1"], "total_parse_duration_ms": 1},
    )

    caplog.set_level(
        logging.INFO,
        logger="skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow",
    )
    result = workflow.execute(
        job_id="job_serial",
        run_id="run_serial",
        config={
            "workers": 3,
            "docling_concurrency_mode": "serial_safe",
            "concurrency_batch_size": 2,
        },
    )

    assert result["processed_count"] == 2
    adjusted_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_parsing_concurrency_adjusted"
    )
    assert getattr(adjusted_event, "configured_workers", None) == 3
    assert getattr(adjusted_event, "effective_workers", None) == 1


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
def test_pdf_parsing_flow_process_pool_mode_dispatches_and_persists_from_parent(
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_1"), _paper_projection("paper_2")),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    result_payloads = [
        {
            "paper_id": "paper_1",
            "projection": workflow._projection_to_worker_payload(_paper_projection("paper_1")),
            "response_id": workflow._response_id(job_id="job_proc", paper_id="paper_1"),
            "is_success": True,
            "artifact_payload": {"artifact_id": "markdown_paper_1", "artifact_type": "markdown"},
            "raw_payload": {"effective_parts": ["p1"], "total_parse_duration_ms": 5},
            "error_details": None,
        },
        {
            "paper_id": "paper_2",
            "projection": workflow._projection_to_worker_payload(_paper_projection("paper_2")),
            "response_id": workflow._response_id(job_id="job_proc", paper_id="paper_2"),
            "is_success": False,
            "artifact_payload": None,
            "raw_payload": None,
            "error_details": "RuntimeError: parse failed",
        },
    ]
    futures: list[MagicMock] = []
    for payload in result_payloads:
        future = MagicMock()
        future.result.return_value = payload
        future.done.return_value = True
        futures.append(future)
    executor.submit.side_effect = futures

    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.as_completed",
        return_value=futures,
    ):
        result = workflow.execute(
            job_id="job_proc",
            run_id="run_proc",
            config={
                "workers": 3,
                "docling_concurrency_mode": "process_pool_safe",
                "concurrency_batch_size": 2,
            },
        )

    assert result["processed_count"] == 1
    assert result["failed_count"] == 1
    assert mock_process_pool_cls.call_count == 1
    assert executor.submit.call_count == 2
    submit_call = executor.submit.call_args
    assert submit_call.args[0] is _mock_process_task
    assert "storage" not in submit_call.kwargs
    assert submit_call.kwargs["storage_spec"] == {
        "backend": "local",
        "root_dir": "data/02_interim/object_storage",
    }

    persisted_raw = raw_repo.insert_responses.call_args.args[0]
    assert len(persisted_raw) == 2
    assert {doc.response_id for doc in persisted_raw} == {
        workflow._response_id(job_id="job_proc", paper_id="paper_1"),
        workflow._response_id(job_id="job_proc", paper_id="paper_2"),
    }

    persisted_patches = paper_repo.bulk_patch_blocks.call_args.args[0]
    patches_by_paper = {entry["paper_id"]: entry["blocks"] for entry in persisted_patches}
    assert "artifacts.markdown" in patches_by_paper["paper_1"]
    assert "artifacts.markdown" not in patches_by_paper["paper_2"]
    assert "artifacts.raw_references.pdf_parsing" in patches_by_paper["paper_1"]
    assert "artifacts.raw_references.pdf_parsing" in patches_by_paper["paper_2"]


@pytest.mark.parametrize(
    ("execution_mode", "expected_filter"),
    [
        (
            "run",
            {
                "audit.job_id": "job_proc_mode",
                "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
                "artifacts.pdf": {"$exists": True},
                "governance.module_completion.pdf_parsing": {"$ne": True},
                "governance.module_failures.pdf_parsing.error_type": {"$ne": "TERMINAL"},
            },
        ),
        (
            "continue",
            {
                "audit.job_id": "job_proc_mode",
                "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
                "artifacts.pdf": {"$exists": True},
                "governance.module_completion.pdf_parsing": {"$ne": True},
                "governance.module_failures.pdf_parsing.error_type": {"$ne": "TERMINAL"},
            },
        ),
        (
            "reprocess",
            {
                "audit.job_id": "job_proc_mode",
                "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
                "artifacts.pdf": {"$exists": True},
            },
        ),
    ],
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
def test_pdf_parsing_flow_process_mode_keeps_execution_mode_query_invariants(
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
    execution_mode: str,
    expected_filter: dict[str, object],
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.return_value = []
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    result = workflow.execute(
        job_id="job_proc_mode",
        run_id="run_proc_mode",
        config={
            "execution_mode": execution_mode,
            "docling_concurrency_mode": "process_pool_safe",
            "workers": 2,
            "concurrency_batch_size": 2,
        },
    )

    find_kwargs = paper_repo.find_projection_page.call_args_list[0].kwargs
    assert find_kwargs["page_size"] == 25
    assert find_kwargs["last_seen_id"] is None
    assert find_kwargs["query_filter"] == expected_filter
    assert "artifacts.raw_references.pdf_parsing" not in find_kwargs["query_filter"]
    if execution_mode == "reprocess":
        assert "artifacts.markdown" not in find_kwargs["query_filter"]
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
def test_pdf_parsing_flow_process_mode_rerun_keeps_deterministic_response_id(
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    first_projection = workflow._projection_to_worker_payload(
        _paper_projection("paper_proc_stable")
    )
    second_projection = workflow._projection_to_worker_payload(
        _paper_projection("paper_proc_stable")
    )
    stable_response_id = workflow._response_id(
        job_id="job_proc_stable",
        paper_id="paper_proc_stable",
    )

    first_result = {
        "paper_id": "paper_proc_stable",
        "projection": first_projection,
        "response_id": stable_response_id,
        "is_success": True,
        "artifact_payload": {"artifact_id": "markdown_proc"},
        "raw_payload": {"effective_parts": ["p1"], "total_parse_duration_ms": 4},
        "error_details": None,
    }
    second_result = {
        "paper_id": "paper_proc_stable",
        "projection": second_projection,
        "response_id": stable_response_id,
        "is_success": True,
        "artifact_payload": {"artifact_id": "markdown_proc"},
        "raw_payload": {"effective_parts": ["rest"], "total_parse_duration_ms": 6},
        "error_details": None,
    }

    paper_repo.find_projection_page.side_effect = [
        *_paged_side_effect(_page_rows(_paper_projection("paper_proc_stable"))),
        *_paged_side_effect(_page_rows(_paper_projection("paper_proc_stable"))),
    ]

    first_executor = MagicMock()
    first_executor_cm = MagicMock()
    first_executor_cm.__enter__.return_value = first_executor
    first_executor_cm.__exit__.return_value = None
    first_future = MagicMock()
    first_future.result.return_value = first_result
    first_future.done.return_value = True
    first_executor.submit.return_value = first_future

    second_executor = MagicMock()
    second_executor_cm = MagicMock()
    second_executor_cm.__enter__.return_value = second_executor
    second_executor_cm.__exit__.return_value = None
    second_future = MagicMock()
    second_future.result.return_value = second_result
    second_future.done.return_value = True
    second_executor.submit.return_value = second_future

    mock_process_pool_cls.side_effect = [first_executor_cm, second_executor_cm]

    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.as_completed",
        side_effect=[[first_future], [second_future]],
    ):
        workflow.execute(
            job_id="job_proc_stable",
            run_id="run_proc_1",
            config={
                "docling_concurrency_mode": "process_pool_safe",
                "workers": 2,
                "concurrency_batch_size": 1,
            },
        )
        workflow.execute(
            job_id="job_proc_stable",
            run_id="run_proc_2",
            config={
                "docling_concurrency_mode": "process_pool_safe",
                "workers": 2,
                "concurrency_batch_size": 1,
            },
        )

    first_doc = raw_repo.insert_responses.call_args_list[0].args[0][0]
    second_doc = raw_repo.insert_responses.call_args_list[1].args[0][0]
    assert first_doc.response_id == second_doc.response_id == stable_response_id
    assert first_doc.run_id == "run_proc_1"
    assert second_doc.run_id == "run_proc_2"

    first_patch = paper_repo.bulk_patch_blocks.call_args_list[0].args[0][0]
    second_patch = paper_repo.bulk_patch_blocks.call_args_list[1].args[0][0]
    assert (
        first_patch["blocks"]["artifacts.raw_references.pdf_parsing"]
        == second_patch["blocks"]["artifacts.raw_references.pdf_parsing"]
        == stable_response_id
    )


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.PdfParsingWorker"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.DoclingPdfParserAdapter"
)
def test_pdf_parsing_flow_process_pool_broken_degrades_to_serial_for_remaining(
    _mock_parser_cls: MagicMock,
    mock_worker_cls: MagicMock,
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_1"), _paper_projection("paper_2")),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    broken_future = MagicMock()
    broken_future.result.side_effect = BrokenProcessPool("pool died")
    broken_future.done.return_value = True

    pending_future = MagicMock()
    pending_future.done.return_value = False

    executor.submit.side_effect = [broken_future, pending_future]
    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "markdown_after_degrade"}
    mock_worker = mock_worker_cls.return_value
    mock_worker.process_paper.return_value = (
        fake_artifact,
        {"effective_parts": ["p1"], "total_parse_duration_ms": 2},
    )

    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.as_completed",
        return_value=[broken_future],
    ):
        result = workflow.execute(
            job_id="job_broken",
            run_id="run_broken",
            config={
                "workers": 2,
                "docling_concurrency_mode": "process_pool_safe",
                "concurrency_batch_size": 2,
                "allow_auto_degrade": True,
            },
        )

    assert result["processed_count"] == 2
    assert result["failed_count"] == 0
    raw_docs = raw_repo.insert_responses.call_args.args[0]
    assert len(raw_docs) == 2
    assert all(doc.is_success is True for doc in raw_docs)
    assert {doc.response_id for doc in raw_docs} == {
        workflow._response_id(job_id="job_broken", paper_id="paper_1"),
        workflow._response_id(job_id="job_broken", paper_id="paper_2"),
    }


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
def test_pdf_parsing_flow_process_task_timeout_records_failure(
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
    caplog: pytest.LogCaptureFixture,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_timeout")),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    timeout_future = MagicMock()
    timeout_future.result.side_effect = TimeoutError()
    timeout_future.done.return_value = True
    executor.submit.return_value = timeout_future

    caplog.set_level(
        logging.INFO,
        logger="skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow",
    )
    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.as_completed",
        return_value=[timeout_future],
    ):
        result = workflow.execute(
            job_id="job_timeout",
            run_id="run_timeout",
            config={
                "docling_concurrency_mode": "process_pool_safe",
                "workers": 1,
                "concurrency_batch_size": 1,
                "allow_auto_degrade": False,
                "process_task_timeout_seconds": 0.01,
            },
        )

    assert result["processed_count"] == 0
    assert result["failed_count"] == 1
    raw_doc = raw_repo.insert_responses.call_args.args[0][0]
    assert raw_doc.is_success is False
    assert "ProcessTimeoutError" in str(raw_doc.error_details)
    process_failure_events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_parsing_process_task_failed"
    ]
    assert len(process_failure_events) == 1


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
def test_pdf_parsing_flow_shutdown_drain_timeout_marks_pending_futures_failed(
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
    caplog: pytest.LogCaptureFixture,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_pending")),
    )
    shutdown = ShutdownCoordinator()
    shutdown.request_shutdown("SIGTERM")
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
        shutdown=shutdown,
    )

    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    pending_future = MagicMock()
    pending_future.cancel.return_value = True
    executor.submit.return_value = pending_future

    caplog.set_level(
        logging.INFO,
        logger="skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow",
    )
    shutdown_sequence = iter([False, False, False, False, False, True])
    with patch.object(
        workflow,
        "_shutdown_requested",
        side_effect=lambda: next(shutdown_sequence, True),
    ):
        with patch(
            "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.as_completed",
            side_effect=TimeoutError(),
        ):
            result = workflow.execute(
                job_id="job_shutdown_timeout",
                run_id="run_shutdown_timeout",
                config={
                    "docling_concurrency_mode": "process_pool_safe",
                    "workers": 1,
                    "concurrency_batch_size": 1,
                    "allow_auto_degrade": False,
                    "shutdown_drain_timeout_seconds": 0.01,
                },
            )

    assert result["failed_count"] == 1
    assert result["interrupted"] is True
    assert result["shutdown_reason"] == "SIGTERM"
    raw_doc = raw_repo.insert_responses.call_args.args[0][0]
    assert raw_doc.is_success is False
    assert "ProcessTimeoutError" in str(raw_doc.error_details)
    timeout_events = [
        record
        for record in caplog.records
        if getattr(record, "event", None)
        == "stage4_pdf_parsing_shutdown_drain_future_timeout"
    ]
    assert len(timeout_events) >= 1
    assert getattr(timeout_events[0], "paper_id", None) == "paper_pending"
    assert (
        getattr(timeout_events[0], "shutdown_drain_timeout_seconds", None) == 0.01
    )
    pending_future.cancel.assert_called_once()


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
def test_pdf_parsing_flow_poll_timeout_without_shutdown_does_not_fail_pending_futures(
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_poll_ok")),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    projection = workflow._projection_to_worker_payload(_paper_projection("paper_poll_ok"))
    projection["database_name"] = "skg_pipeline"
    response_id = workflow._response_id(job_id="job_poll_ok", paper_id="paper_poll_ok")
    pending_future = MagicMock()
    pending_future.result.return_value = {
        "paper_id": "paper_poll_ok",
        "projection": projection,
        "response_id": response_id,
        "is_success": True,
        "artifact_payload": {"artifact_id": "markdown_poll_ok", "artifact_type": "markdown"},
        "raw_payload": {"effective_parts": ["p1"], "total_parse_duration_ms": 3},
        "error_details": None,
    }
    pending_future.done.return_value = True
    executor.submit.return_value = pending_future

    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.as_completed",
        side_effect=[TimeoutError(), [pending_future]],
    ):
        result = workflow.execute(
            job_id="job_poll_ok",
            run_id="run_poll_ok",
            config={
                "docling_concurrency_mode": "process_pool_safe",
                "workers": 1,
                "concurrency_batch_size": 1,
                "allow_auto_degrade": False,
            },
        )

    assert result["processed_count"] == 1
    assert result["failed_count"] == 0
    assert "interrupted" not in result
    pending_future.cancel.assert_not_called()


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
def test_pdf_parsing_flow_late_shutdown_during_drain_still_enforces_timeout(
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_late_shutdown")),
    )
    shutdown = ShutdownCoordinator()
    shutdown.request_shutdown("SIGTERM")
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
        shutdown=shutdown,
    )

    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    pending_future = MagicMock()
    pending_future.cancel.return_value = True
    executor.submit.return_value = pending_future

    shutdown_sequence = iter([False, False, False, True, True, True])
    with patch.object(
        workflow,
        "_shutdown_requested",
        side_effect=lambda: next(shutdown_sequence, True),
    ):
        with patch(
            "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.as_completed",
            side_effect=TimeoutError(),
        ):
            result = workflow.execute(
                job_id="job_late_shutdown",
                run_id="run_late_shutdown",
                config={
                    "docling_concurrency_mode": "process_pool_safe",
                    "workers": 1,
                    "concurrency_batch_size": 1,
                    "allow_auto_degrade": False,
                    "shutdown_drain_timeout_seconds": 0.01,
                },
            )

    assert result["failed_count"] == 1
    assert result["interrupted"] is True
    assert result["shutdown_reason"] == "SIGTERM"
    raw_doc = raw_repo.insert_responses.call_args.args[0][0]
    assert raw_doc.is_success is False
    assert "ProcessTimeoutError" in str(raw_doc.error_details)
    pending_future.cancel.assert_called_once()


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
def test_pdf_parsing_flow_process_task_timeout_enforced_by_submit_age(
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_slow_task")),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    slow_future = MagicMock()
    slow_future.done.return_value = False
    slow_future.cancel.return_value = True
    executor.submit.return_value = slow_future

    monotonic_ticks = iter([0.0, 0.02, 0.02, 0.02, 0.02])
    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.time.monotonic",
        side_effect=lambda: next(monotonic_ticks, 0.02),
    ):
        result = workflow.execute(
            job_id="job_process_timeout_enforced",
            run_id="run_process_timeout_enforced",
            config={
                "docling_concurrency_mode": "process_pool_safe",
                "workers": 1,
                "concurrency_batch_size": 1,
                "allow_auto_degrade": False,
                "process_task_timeout_seconds": 0.01,
            },
        )

    assert result["processed_count"] == 0
    assert result["failed_count"] == 1
    raw_doc = raw_repo.insert_responses.call_args.args[0][0]
    assert raw_doc.is_success is False
    assert "ProcessTimeoutError" in str(raw_doc.error_details)
    slow_future.cancel.assert_called_once()


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
def test_pdf_parsing_flow_shutdown_allows_completed_future_within_drain_deadline(
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_shutdown_complete")),
    )
    shutdown = ShutdownCoordinator()
    shutdown.request_shutdown("SIGTERM")
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
        shutdown=shutdown,
    )

    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    projection = workflow._projection_to_worker_payload(_paper_projection("paper_shutdown_complete"))
    projection["database_name"] = "skg_pipeline"
    response_id = workflow._response_id(
        job_id="job_shutdown_complete",
        paper_id="paper_shutdown_complete",
    )
    completed_future = MagicMock()
    completed_future.done.return_value = True
    completed_future.cancel.return_value = False
    completed_future.result.return_value = {
        "paper_id": "paper_shutdown_complete",
        "projection": projection,
        "response_id": response_id,
        "is_success": True,
        "artifact_payload": {
            "artifact_id": "markdown_shutdown_complete",
            "artifact_type": "markdown",
        },
        "raw_payload": {"effective_parts": ["p1"], "total_parse_duration_ms": 2},
        "error_details": None,
    }
    executor.submit.return_value = completed_future

    shutdown_sequence = iter([False, False, False, True, True, True])
    with patch.object(
        workflow,
        "_shutdown_requested",
        side_effect=lambda: next(shutdown_sequence, True),
    ):
        with patch(
            "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.as_completed",
            return_value=[completed_future],
        ):
            result = workflow.execute(
                job_id="job_shutdown_complete",
                run_id="run_shutdown_complete",
                config={
                    "docling_concurrency_mode": "process_pool_safe",
                    "workers": 1,
                    "concurrency_batch_size": 1,
                    "allow_auto_degrade": False,
                    "shutdown_drain_timeout_seconds": 0.5,
                },
            )

    assert result["processed_count"] == 1
    assert result["failed_count"] == 0
    assert result["interrupted"] is True
    assert result["shutdown_reason"] == "SIGTERM"
    completed_future.cancel.assert_not_called()


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
def test_pdf_parsing_flow_worker_keyboard_interrupt_on_shutdown_maps_to_interrupted(
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_worker_interrupt")),
    )
    shutdown = ShutdownCoordinator()
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
        shutdown=shutdown,
    )

    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    interrupted_future = MagicMock()
    interrupted_future.done.return_value = True
    interrupted_future.result.side_effect = KeyboardInterrupt()
    executor.submit.return_value = interrupted_future

    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.as_completed",
        return_value=[interrupted_future],
    ):
        shutdown_probe_count = {"count": 0}

        def _shutdown_probe() -> bool:
            shutdown_probe_count["count"] += 1
            if shutdown_probe_count["count"] >= 4:
                shutdown.request_shutdown("SIGINT")
            return shutdown.is_shutdown_requested()

        with patch.object(workflow, "_shutdown_requested", side_effect=_shutdown_probe):
            result = workflow.execute(
                job_id="job_worker_interrupt",
                run_id="run_worker_interrupt",
                config={
                    "docling_concurrency_mode": "process_pool_safe",
                    "workers": 1,
                    "concurrency_batch_size": 1,
                    "allow_auto_degrade": False,
                },
            )

    assert result["processed_count"] == 0
    assert result["failed_count"] == 1
    assert result["interrupted"] is True
    assert result["shutdown_reason"] == "SIGINT"


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.PdfParsingWorker"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.DoclingPdfParserAdapter"
)
def test_pdf_parsing_flow_failure_threshold_triggers_degrade_and_preserves_persistence(
    _mock_parser_cls: MagicMock,
    mock_worker_cls: MagicMock,
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
    caplog: pytest.LogCaptureFixture,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_fail"), _paper_projection("paper_recovered")),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    failed_payload = {
        "paper_id": "paper_fail",
        "projection": workflow._projection_to_worker_payload(_paper_projection("paper_fail")),
        "response_id": workflow._response_id(job_id="job_threshold", paper_id="paper_fail"),
        "is_success": False,
        "artifact_payload": None,
        "raw_payload": None,
        "error_details": "RuntimeError: process parse failed",
    }
    failed_future = MagicMock()
    failed_future.result.return_value = failed_payload
    failed_future.done.return_value = True

    pending_future = MagicMock()
    pending_future.done.return_value = False
    executor.submit.side_effect = [failed_future, pending_future]

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "markdown_recovered"}
    mock_worker = mock_worker_cls.return_value
    mock_worker.process_paper.return_value = (
        fake_artifact,
        {"effective_parts": ["p1"], "total_parse_duration_ms": 3},
    )

    caplog.set_level(
        logging.INFO,
        logger="skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow",
    )
    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.as_completed",
        return_value=[failed_future],
    ):
        result = workflow.execute(
            job_id="job_threshold",
            run_id="run_threshold",
            config={
                "docling_concurrency_mode": "process_pool_safe",
                "workers": 2,
                "concurrency_batch_size": 2,
                "failure_rate_degrade_threshold": 0.5,
                "allow_auto_degrade": True,
            },
        )

    assert result["processed_count"] == 1
    assert result["failed_count"] == 1
    persisted_raw = raw_repo.insert_responses.call_args.args[0]
    assert len(persisted_raw) == 2
    raw_by_paper = {
        doc.response_id: doc for doc in persisted_raw
    }
    assert raw_by_paper[
        workflow._response_id(job_id="job_threshold", paper_id="paper_fail")
    ].is_success is False
    assert raw_by_paper[
        workflow._response_id(job_id="job_threshold", paper_id="paper_recovered")
    ].is_success is True

    persisted_patches = paper_repo.bulk_patch_blocks.call_args.args[0]
    patches_by_paper = {entry["paper_id"]: entry["blocks"] for entry in persisted_patches}
    assert "artifacts.markdown" not in patches_by_paper["paper_fail"]
    assert "artifacts.markdown" in patches_by_paper["paper_recovered"]
    assert "artifacts.raw_references.pdf_parsing" in patches_by_paper["paper_fail"]
    assert "artifacts.raw_references.pdf_parsing" in patches_by_paper["paper_recovered"]

    degrade_events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_parsing_degrade_triggered"
    ]
    assert len(degrade_events) >= 1


@pytest.mark.parametrize("execution_mode", ["run", "continue"])
def test_pdf_parsing_flow_default_filter_requires_pessm_only(
    execution_mode: str,
):
    resolved_mode = ExecutionMode(execution_mode)
    query_filter = PdfParsingWorkflow._build_query_filter(
        job_id="job_state_check",
        execution_mode=resolved_mode,
    )

    assert query_filter["governance.module_failures.quality_gate.error_type"] == {
        "$ne": "TERMINAL"
    }
    assert query_filter["artifacts.pdf"] == {"$exists": True}
    assert query_filter["governance.module_completion.pdf_parsing"] == {"$ne": True}
    assert query_filter["governance.module_failures.pdf_parsing.error_type"] == {"$ne": "TERMINAL"}
    assert "governance.state" not in query_filter
    assert "$or" not in query_filter


@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.ProcessPoolExecutor"
)
@patch(
    "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.run_pdf_parsing_process_task"
)
def test_pdf_parsing_flow_forwards_accelerator_kwargs_to_process_task(
    _mock_process_task: MagicMock,
    mock_process_pool_cls: MagicMock,
):
    """`accelerator_device` + `accelerator_num_threads` from config must reach worker submit."""

    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("paper_acc")),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    executor = MagicMock()
    executor_cm = MagicMock()
    executor_cm.__enter__.return_value = executor
    executor_cm.__exit__.return_value = None
    mock_process_pool_cls.return_value = executor_cm

    future = MagicMock()
    future.result.return_value = {
        "paper_id": "paper_acc",
        "projection": workflow._projection_to_worker_payload(_paper_projection("paper_acc")),
        "response_id": workflow._response_id(job_id="job_acc", paper_id="paper_acc"),
        "is_success": True,
        "artifact_payload": {"artifact_id": "markdown_paper_acc", "artifact_type": "markdown"},
        "raw_payload": {"effective_parts": ["p1"], "total_parse_duration_ms": 1},
        "error_details": None,
    }
    future.done.return_value = True
    executor.submit.side_effect = [future]

    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_parsing_flow.as_completed",
        return_value=[future],
    ):
        workflow.execute(
            job_id="job_acc",
            run_id="run_acc",
            config={
                "workers": 1,
                "docling_concurrency_mode": "process_pool_safe",
                "concurrency_batch_size": 1,
                "accelerator_device": "cuda",
                "accelerator_num_threads": 4,
            },
        )

    submit_kwargs = executor.submit.call_args.kwargs
    assert submit_kwargs["accelerator_device"] == "cuda"
    assert submit_kwargs["accelerator_num_threads"] == 4


# =============================================================================
# PESSM-06: Execution Mode Tests
# =============================================================================


def test_run_mode_skips_completed_paper():
    """run mode query should exclude papers with module_completion.pdf_parsing=True"""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect([])
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    result = workflow.execute(
        job_id="job_test",
        run_id="run_test",
        config={
            "batch_size": 25,
            "workers": 1,
            "docling_concurrency_mode": "serial_safe",
        },
    )
    # Verify that the query filter used by find_projection_page
    # has the correct PESSM-only flat predicate
    call_args = paper_repo.find_projection_page.call_args
    assert call_args is not None
    query_filter = call_args[1]["query_filter"]
    # module_completion $ne True catches both unprocessed and TRANSIENT-failed papers
    assert query_filter.get("governance.module_completion.pdf_parsing") == {"$ne": True}
    assert "$or" not in query_filter
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0


def test_run_mode_excludes_terminal_failure():
    """run mode query should have module_failures.pdf_parsing.error_type: $ne TERMINAL"""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect([])
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(
        job_id="job_test",
        run_id="run_test",
        config={"batch_size": 25, "workers": 1, "docling_concurrency_mode": "serial_safe"},
    )
    call_args = paper_repo.find_projection_page.call_args
    assert call_args is not None
    query_filter = call_args[1]["query_filter"]

    # Top level: quality_gate exclusion
    assert query_filter.get("governance.module_failures.quality_gate.error_type") == {"$ne": "TERMINAL"}

    # PESSM-only flat filter: pdf_parsing TERMINAL exclusion at top level
    assert query_filter.get("governance.module_failures.pdf_parsing.error_type") == {"$ne": "TERMINAL"}
    assert "$or" not in query_filter


def test_run_mode_includes_transient_failure():
    """TRANSIENT failure papers should be selected (module_completion=False, no self TERMINAL)"""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect([])
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(
        job_id="job_test",
        run_id="run_test",
        config={"batch_size": 25, "workers": 1, "docling_concurrency_mode": "serial_safe"},
    )
    call_args = paper_repo.find_projection_page.call_args
    assert call_args is not None
    query_filter = call_args[1]["query_filter"]
    # PESSM-only: module_completion $ne: True includes False (TRANSIENT failures)
    assert query_filter.get("governance.module_completion.pdf_parsing") == {"$ne": True}
    assert "$or" not in query_filter





def test_continue_mode_idempotent_selection():
    """continue mode uses same query as run"""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect([])
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(
        job_id="job_test",
        run_id="run_test",
        config={
            "batch_size": 25,
            "workers": 1,
            "docling_concurrency_mode": "serial_safe",
            "execution_mode": "continue",
        },
    )
    call_args = paper_repo.find_projection_page.call_args
    assert call_args is not None
    query_filter = call_args[1]["query_filter"]
    assert query_filter.get("governance.module_completion.pdf_parsing") == {"$ne": True}
    assert "$or" not in query_filter  # PESSM-only, same as run


def test_continue_resumes_partial_progress():
    """continue mode should process papers that have module_completion=False (transient)"""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    # One paper that is "pending" (module_completion=False transient state)
    paper_repo.find_projection_page.side_effect = _paged_side_effect(
        _page_rows(_paper_projection("transient_paper")),
    )
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(
        job_id="job_test",
        run_id="run_test",
        config={
            "batch_size": 25,
            "workers": 1,
            "docling_concurrency_mode": "serial_safe",
            "execution_mode": "continue",
        },
    )
    # The paper should be selected and processed
    call_args = paper_repo.find_projection_page.call_args
    assert call_args is not None
    query_filter = call_args[1]["query_filter"]
    assert query_filter.get("governance.module_completion.pdf_parsing") == {"$ne": True}
    assert "$or" not in query_filter


def test_reprocess_excludes_qc_failed_paper():
    """Reprocess mode should exclude papers where quality_gate error_type is TERMINAL"""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect([])
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(
        job_id="job_test",
        run_id="run_test",
        config={
            "batch_size": 25,
            "workers": 1,
            "docling_concurrency_mode": "serial_safe",
            "execution_mode": "reprocess",
        },
    )
    call_args = paper_repo.find_projection_page.call_args
    assert call_args is not None
    query_filter = call_args[1]["query_filter"]
    assert query_filter.get("governance.module_failures.quality_gate.error_type") == {"$ne": "TERMINAL"}
    assert "$or" not in query_filter  # reprocess has no dual-read


def test_reprocess_excludes_missing_pdf():
    """Reprocess should only select papers with artifacts.pdf present"""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect([])
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(
        job_id="job_test",
        run_id="run_test",
        config={
            "batch_size": 25,
            "workers": 1,
            "docling_concurrency_mode": "serial_safe",
            "execution_mode": "reprocess",
        },
    )
    call_args = paper_repo.find_projection_page.call_args
    assert call_args is not None
    query_filter = call_args[1]["query_filter"]
    assert query_filter.get("artifacts.pdf") == {"$exists": True}


def test_reprocess_includes_after_orchestrator_reset():
    """Reprocess should include papers that had their module_completion cleared by orchestrator"""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect([])
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(
        job_id="job_test",
        run_id="run_test",
        config={
            "batch_size": 25,
            "workers": 1,
            "docling_concurrency_mode": "serial_safe",
            "execution_mode": "reprocess",
        },
    )
    call_args = paper_repo.find_projection_page.call_args
    assert call_args is not None
    query_filter = call_args[1]["query_filter"]
    # Reprocess trusts orchestrator — no self module_completion guard
    assert "governance.module_completion.pdf_parsing" not in query_filter


# =============================================================================
# PESSM-06: Rollback-Query Compatibility Tests
# =============================================================================





def test_reprocess_query_survives_markdown_rollback():
    """Reprocess uses QC exclusion + pdf exists, not markdown"""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect([])
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(
        job_id="job_test",
        run_id="run_test",
        config={
            "batch_size": 25,
            "workers": 1,
            "docling_concurrency_mode": "serial_safe",
            "execution_mode": "reprocess",
        },
    )
    call_args = paper_repo.find_projection_page.call_args
    assert call_args is not None
    query_filter = call_args[1]["query_filter"]
    # Query should NOT reference artifacts.markdown
    assert "artifacts.markdown" not in query_filter


def test_reprocess_query_survives_rawref_rollback():
    """Reprocess query does not use artifacts.raw_references"""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect([])
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(
        job_id="job_test",
        run_id="run_test",
        config={
            "batch_size": 25,
            "workers": 1,
            "docling_concurrency_mode": "serial_safe",
            "execution_mode": "reprocess",
        },
    )
    call_args = paper_repo.find_projection_page.call_args
    assert call_args is not None
    query_filter = call_args[1]["query_filter"]
    # Should NOT reference raw_references (rollback target)
    assert "artifacts.raw_references" not in str(query_filter)


# =============================================================================
# PESSM-06: Error Classification Tests
# =============================================================================


def test_classify_pdf_storage_read_transient():
    """PdfStorageReadError without 404 → TRANSIENT PDF_STORAGE_READ"""
    error_type, error_code = PdfParsingWorkflow._classify_error(
        PdfStorageReadError("connection reset")
    )
    assert error_type == "TRANSIENT"
    assert error_code == "PDF_STORAGE_READ"


def test_classify_pdf_storage_read_terminal_404():
    """PdfStorageReadError with 'not found' → TERMINAL PDF_STORAGE_MISSING"""
    error_type, error_code = PdfParsingWorkflow._classify_error(
        PdfStorageReadError("file not found: pdf_123.pdf")
    )
    assert error_type == "TERMINAL"
    assert error_code == "PDF_STORAGE_MISSING"


def test_classify_parse_engine_terminal():
    """PdfParseEngineError without CUDA/OOM → TERMINAL PDF_PARSE_ENGINE"""
    error_type, error_code = PdfParsingWorkflow._classify_error(
        PdfParseEngineError("corrupt PDF structure")
    )
    assert error_type == "TERMINAL"
    assert error_code == "PDF_PARSE_ENGINE"


def test_classify_parse_engine_transient_oom():
    """PdfParseEngineError with 'out of memory' → TRANSIENT PDF_PARSE_RESOURCE"""
    error_type, error_code = PdfParsingWorkflow._classify_error(
        PdfParseEngineError("CUDA out of memory")
    )
    assert error_type == "TRANSIENT"
    assert error_code == "PDF_PARSE_RESOURCE"


def test_classify_empty_result_terminal():
    """PdfParseEmptyResultError → TERMINAL PDF_PARSE_EMPTY"""
    error_type, error_code = PdfParsingWorkflow._classify_error(
        PdfParseEmptyResultError("empty parse result")
    )
    assert error_type == "TERMINAL"
    assert error_code == "PDF_PARSE_EMPTY"


def test_classify_upload_error_transient():
    """MarkdownStorageUploadError → TRANSIENT MD_STORAGE_UPLOAD"""
    error_type, error_code = PdfParsingWorkflow._classify_error(
        MarkdownStorageUploadError("upload failed: timeout")
    )
    assert error_type == "TRANSIENT"
    assert error_code == "MD_STORAGE_UPLOAD"


def test_classify_process_timeout_transient():
    """ProcessTimeoutError → TRANSIENT PROCESS_TIMEOUT"""
    error_type, error_code = PdfParsingWorkflow._classify_error(
        ProcessTimeoutError("task exceeded 180s")
    )
    assert error_type == "TRANSIENT"
    assert error_code == "PROCESS_TIMEOUT"


def test_classify_generic_error_transient():
    """Generic Exception → TRANSIENT PDF_PARSE_UNKNOWN"""
    error_type, error_code = PdfParsingWorkflow._classify_error(
        Exception("something unexpected happened")
    )
    assert error_type == "TRANSIENT"
    assert error_code == "PDF_PARSE_UNKNOWN"


# =============================================================================
# PESSM-06: _patch_control_plane Tests
# =============================================================================


def test_control_plane_success_shape():
    """Success patch uses flat dot-notation, sets module_completion=True"""
    patch = PdfParsingWorkflow._patch_control_plane(
        paper_id="paper_1",
        status="success",
    )
    assert "governance.module_completion.pdf_parsing" in patch
    assert patch["governance.module_completion.pdf_parsing"] is True
    # Should NOT have module_failures
    assert not any("module_failures" in k for k in patch)


def test_control_plane_transient_shape():
    """TRANSIENT patch has module_completion=False + failure details"""
    patch = PdfParsingWorkflow._patch_control_plane(
        paper_id="paper_1",
        status="transient",
        error_details={
            "error_type": "TRANSIENT",
            "error_code": "PDF_STORAGE_READ",
            "message": "connection reset",
        },
    )
    assert patch["governance.module_completion.pdf_parsing"] is False
    assert patch["governance.module_failures.pdf_parsing.error_type"] == "TRANSIENT"
    assert patch["governance.module_failures.pdf_parsing.error_code"] == "PDF_STORAGE_READ"
    # Dot-notation safety: no nested dicts
    assert isinstance(patch["governance.module_failures.pdf_parsing.error_type"], str)


def test_control_plane_terminal_shape():
    """TERMINAL patch has module_completion=True + failure details"""
    patch = PdfParsingWorkflow._patch_control_plane(
        paper_id="paper_1",
        status="terminal",
        error_details={
            "error_type": "TERMINAL",
            "error_code": "PDF_PARSE_ENGINE",
            "message": "corrupt PDF",
        },
    )
    assert patch["governance.module_completion.pdf_parsing"] is True
    assert patch["governance.module_failures.pdf_parsing.error_type"] == "TERMINAL"
    assert patch["governance.module_failures.pdf_parsing.error_code"] == "PDF_PARSE_ENGINE"


def test_control_plane_dot_notation_safe():
    """All governance keys use flat dot-notation, never nested dicts"""
    for status in ["success", "transient", "terminal"]:
        patch = PdfParsingWorkflow._patch_control_plane(
            paper_id="paper_1",
            status=status,  # type: ignore[arg-type]
            error_details={
                "error_type": "TRANSIENT",
                "error_code": "PDF_STORAGE_READ",
                "message": "test",
            } if status != "success" else None,
        )
        for key in patch:
            # Keys should be dot-notation like governance.module_completion.pdf_parsing
            assert "." in key, f"Key {key} is not dot-notation"
            # First segment should be 'governance'
            parts = key.split(".")
            assert parts[0] == "governance", f"Key {key} doesn't start with governance"


# =============================================================================
# PESSM-06: Edge Case Tests
# =============================================================================


def test_disabled_short_circuits():
    """enabled=false returns zero counts"""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    result = workflow.execute(
        job_id="job_test",
        run_id="run_test",
        config={"enabled": False},
    )
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0
    paper_repo.find_projection_page.assert_not_called()


def test_empty_corpus_returns_zero():
    """When no papers match the query, return zero counts"""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projection_page.side_effect = _paged_side_effect([])
    workflow = PdfParsingWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    result = workflow.execute(
        job_id="job_test",
        run_id="run_test",
        config={"batch_size": 25, "workers": 1, "docling_concurrency_mode": "serial_safe"},
    )
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0
