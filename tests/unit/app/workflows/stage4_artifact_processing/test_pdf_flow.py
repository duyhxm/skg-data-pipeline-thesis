from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.app.orchestrators.execution_mode import ExecutionMode
from skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow import (
    PdfDownloadWorkflow,
)
from skg_pipeline.modules.stage4_artifact_processing.pdf_download.errors import (
    OpenReviewPdfFetchError,
    PdfContentValidationError,
    PdfDownloadHttpError,
    PdfDownloadTimeoutError,
    PdfSourceUrlMissingError,
    PdfStorageUploadError,
)


def _runtime_config() -> MagicMock:
    runtime_config = MagicMock()
    runtime_config.storage.backend = "local"
    runtime_config.storage.local.root_dir = "data/02_interim/object_storage"
    runtime_config.stages.artifact.pdf_download.model_dump.return_value = {
        "batch_size": 25,
        "split_pdf": True,
        "openreview_sdk_enabled": True,
        "openreview_accounts": [
            {"alias": "acc_1", "username": "user_1", "password": "pass_1"},
            {"alias": "acc_2", "username": "user_2", "password": "pass_2"},
        ],
        "openreview_sdk_max_retries": 1,
        "openreview_sdk_retry_backoff_seconds": 0.8,
        "openreview_requeue_max_attempts": 2,
        "openreview_retryable_status_codes": [429, 500, 502, 503, 504],
        "storage_path_template": (
            "{database_name}/{primary_source}/{venue_name}/{venue_track}/{publication_year}/{paper_id}"
        ),
        "request": {"connect_timeout_seconds": 3.0, "read_timeout_seconds": 30.0},
        "retry": {"max_retries": 4},
    }
    runtime_config.stages.artifact.pdf_download.retry.max_retries = 4
    runtime_config.stages.artifact.pdf_download.retry.initial_delay_seconds = 1.0
    runtime_config.stages.artifact.pdf_download.retry.backoff_factor = 2.0
    runtime_config.stages.artifact.pdf_download.retry.max_delay_seconds = 16.0
    runtime_config.stages.artifact.pdf_download.retry.retry_on_status_codes = [
        429,
        500,
        502,
        503,
        504,
    ]
    runtime_config.mongodb.database = "skg_pipeline"
    return runtime_config


def _paper_projection(paper_id: str = "paper_1") -> dict:
    return {
        "paper_id": paper_id,
        "core": {
            "primary_source": "openreview",
            "venue": {"name": "NeurIPS", "track": "main"},
            "publication_year": 2025,
        },
        "source": {
            "openreview": {
                "openreview_id": "abc",
                "pdf_url": "https://openreview.net/pdf?id=abc",
            },
            "arxiv": {"pdf_url": "https://arxiv.org/pdf/1234.5678.pdf"},
        },
    }


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
@pytest.mark.parametrize("execution_mode", ["run", "continue"])
def test_pdf_flow_run_and_continue_use_strict_filter_and_patch_dot_paths(
    mock_downloader_cls: MagicMock,
    execution_mode: str,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([_paper_projection()])

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {
        "artifact_id": "pdf_paper_1",
        "artifact_type": "pdf",
        "storage_location": "s3://bucket/key/full.pdf",
    }
    mock_downloader = mock_downloader_cls.return_value
    mock_downloader.process_paper.return_value = (
        fake_artifact,
        {
            "source_name": "openreview",
            "http_status_code": 200,
            "url_host": "openreview.net",
            "url_path": "/pdf",
            "split_mode": "single_page",
        },
    )
    result = workflow.execute(
        job_id="job_1",
        run_id="run_1",
        config={"execution_mode": execution_mode},
    )

    find_kwargs = paper_repo.find_projections.call_args.kwargs
    assert find_kwargs["query_filter"] == {
        "audit.job_id": "job_1",
        "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
        "governance.module_completion.pdf_download": {"$ne": True},
        "governance.module_failures.pdf_download.error_type": {"$ne": "TERMINAL"},
    }
    assert find_kwargs["fields"] == [
        "paper_id",
        "core.primary_source",
        "core.venue.name",
        "core.venue.track",
        "core.publication_year",
        "source.openreview.openreview_id",
        "source.openreview.pdf_url",
        "source.arxiv.pdf_url",
        "governance.module_completion.pdf_download",
        "governance.module_failures.pdf_download",
    ]

    raw_doc = raw_repo.insert_responses.call_args.args[0][0]
    assert raw_doc.response_id.startswith("openreview_pdf_download_job_1_")
    assert raw_doc.is_success is True

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["paper_id"] == "paper_1"
    assert patch_payload["blocks"]["artifacts.pdf"]["artifact_type"] == "pdf"
    assert patch_payload["blocks"]["artifacts.raw_references.pdf_download"] == raw_doc.response_id
    # Control-plane patch on success: module_completion=True, no module_failures
    assert patch_payload["blocks"]["governance.module_completion.pdf_download"] is True
    assert "governance.module_failures.pdf_download" not in patch_payload["blocks"]
    assert result["processed_count"] == 1
    assert result["failed_count"] == 0


def test_pdf_flow_maps_nested_core_venue_into_worker_payload():
    projection_payload = PdfDownloadWorkflow._projection_to_worker_payload(_paper_projection())

    assert projection_payload["venue_name"] == "NeurIPS"
    assert projection_payload["venue_track"] == "main"


def test_projection_includes_openreview_id_field():
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([])

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(job_id="job_projection", run_id="run_projection", config={})

    fields = paper_repo.find_projections.call_args.kwargs["fields"]
    assert "source.openreview.openreview_id" in fields


def test_worker_payload_includes_openreview_id():
    projection_payload = PdfDownloadWorkflow._projection_to_worker_payload(_paper_projection())
    assert projection_payload["openreview_id"] == "abc"


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_worker_payload_includes_database_name_from_runtime_config(
    mock_downloader_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([_paper_projection("paper_db_scope")])

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "pdf_db_scope"}
    mock_downloader_cls.return_value.process_paper.return_value = (
        fake_artifact,
        {"source_name": "openreview"},
    )

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(job_id="job_db_scope", run_id="run_db_scope", config={})

    payload = mock_downloader_cls.return_value.process_paper.call_args.args[0]
    assert payload["database_name"] == "skg_pipeline"


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.OpenReviewPdfClientPool")
@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_sdk_client_pool_created_when_accounts_configured(
    mock_downloader_cls: MagicMock,
    mock_pool_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([_paper_projection("paper_sdk_enabled")])
    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "pdf_sdk_enabled"}
    mock_downloader_cls.return_value.process_paper.return_value = (
        fake_artifact,
        {"source_name": "openreview"},
    )

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(job_id="job_sdk_enabled", run_id="run_sdk_enabled", config={})

    call_kwargs = mock_pool_cls.call_args.kwargs
    assert [account.alias for account in call_kwargs["accounts"]] == ["acc_1", "acc_2"]
    assert [account.username for account in call_kwargs["accounts"]] == ["user_1", "user_2"]
    assert call_kwargs["workers"] == 1
    assert call_kwargs["max_retries"] == 1
    assert call_kwargs["retry_backoff_seconds"] == pytest.approx(0.8)
    assert call_kwargs["connect_timeout_seconds"] == pytest.approx(3.0)
    assert call_kwargs["read_timeout_seconds"] == pytest.approx(30.0)
    assert (
        mock_downloader_cls.call_args.kwargs["openreview_pdf_client"]
        == mock_pool_cls.return_value
    )


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.OpenReviewPdfClientPool")
@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_sdk_client_none_when_sdk_disabled(
    mock_downloader_cls: MagicMock,
    mock_pool_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([_paper_projection("paper_sdk_disabled")])

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "pdf_sdk_disabled"}
    mock_downloader_cls.return_value.process_paper.return_value = (
        fake_artifact,
        {"source_name": "openreview"},
    )

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )
    workflow.execute(
        job_id="job_sdk_disabled",
        run_id="run_sdk_disabled",
        config={"openreview_sdk_enabled": False},
    )

    mock_pool_cls.assert_not_called()
    assert mock_downloader_cls.call_args.kwargs["openreview_pdf_client"] is None


def test_sdk_client_pool_requires_accounts_when_enabled():
    runtime_config = _runtime_config()
    runtime_config.stages.artifact.pdf_download.model_dump.return_value["openreview_accounts"] = []
    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=MagicMock(),
        raw_repo=MagicMock(),
        storage=MagicMock(),
    )

    with pytest.raises(ValueError, match="OPENREVIEW_ACCOUNTS_JSON"):
        workflow.execute(job_id="job_no_accounts", run_id="run_no_accounts", config={})


def test_pdf_flow_reprocess_mode_uses_job_scoped_filter_only():
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([])

    workflow = PdfDownloadWorkflow(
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

    find_kwargs = paper_repo.find_projections.call_args.kwargs
    assert find_kwargs["query_filter"] == {
        "audit.job_id": "job_1",
        "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
    }
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0


def test_pdf_flow_does_not_write_governance_state(tmp_path):
    """T-08: governance.state is no longer written per-paper by pdf_flow."""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([_paper_projection("paper_2")])

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "pdf_paper_2"}
    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader"
    ) as mock_downloader_cls:
        mock_downloader = mock_downloader_cls.return_value
        mock_downloader.process_paper.return_value = (
            fake_artifact,
            {"source_name": "openreview"},
        )
        workflow.execute(
            job_id="job_2",
            run_id="run_2",
            config={},
        )

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    # T-08: governance.state must NOT be set by workflow
    assert "governance.state" not in patch_payload["blocks"]
    # Control-plane patch still exists
    assert patch_payload["blocks"]["governance.module_completion.pdf_download"] is True
    assert "governance.module_failures.pdf_download" not in patch_payload["blocks"]


def test_pdf_flow_tracks_processed_failed_and_persists_failure_raw_response(
    caplog: pytest.LogCaptureFixture,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [_paper_projection("paper_ok"), _paper_projection("paper_fail")]
    )

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {
        "artifact_id": "pdf_paper_ok",
        "artifact_type": "pdf",
        "storage_location": "s3://bucket/key/full.pdf",
    }
    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader"
    ) as mock_downloader_cls:
        caplog.set_level(
            logging.INFO,
            logger="skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow",
        )
        mock_downloader = mock_downloader_cls.return_value
        mock_downloader.process_paper.side_effect = [
            (
                fake_artifact,
                {
                    "source_name": "openreview",
                    "http_status_code": 200,
                    "url_host": "openreview.net",
                    "url_path": "/pdf",
                    "split_mode": "single_page",
                },
            ),
            RuntimeError("download boom"),
        ]
        result = workflow.execute(job_id="job_1", run_id="run_1", config={})

    assert result["processed_count"] == 1
    assert result["failed_count"] == 1
    assert raw_repo.insert_responses.call_count == 1
    buffered_raw_docs = raw_repo.insert_responses.call_args.args[0]
    assert len(buffered_raw_docs) == 2

    patched_records = paper_repo.bulk_patch_blocks.call_args.args[0]
    assert len(patched_records) == 2
    ok_patch, fail_patch = patched_records
    assert ok_patch["paper_id"] == "paper_ok"
    assert "artifacts.pdf" in ok_patch["blocks"]
    assert "artifacts.raw_references.pdf_download" in ok_patch["blocks"]
    assert fail_patch["paper_id"] == "paper_fail"
    assert "artifacts.pdf" not in fail_patch["blocks"]
    assert "artifacts.raw_references.pdf_download" in fail_patch["blocks"]
    # Control-plane on success: module_completion=True
    assert ok_patch["blocks"]["governance.module_completion.pdf_download"] is True
    assert "governance.module_failures.pdf_download" not in ok_patch["blocks"]
    # Control-plane on terminal failure: module_completion=True (terminal = done), module_failures=TERMINAL
    assert fail_patch["blocks"]["governance.module_completion.pdf_download"] is True
    assert fail_patch["blocks"]["governance.module_failures.pdf_download"]["error_type"] == "TERMINAL"

    events = [getattr(record, "event", None) for record in caplog.records]
    assert "stage4_pdf_download_started" in events
    assert "stage4_pdf_download_completed" in events
    assert "stage4_pdf_download_warning_summary" in events
    started_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_download_started"
    )
    assert getattr(started_event, "workers", None) == 1
    assert getattr(started_event, "submitted_count", None) == 0
    assert getattr(started_event, "completed_count", None) == 0
    paper_started_events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_download_paper_started"
    ]
    assert len(paper_started_events) == 2
    assert all(getattr(record, "papers_total", None) == 2 for record in paper_started_events)
    assert [getattr(record, "paper_index", None) for record in paper_started_events] == [1, 2]
    assert all(getattr(record, "workers", None) == 1 for record in paper_started_events)
    assert all(getattr(record, "batch_index", None) == 1 for record in paper_started_events)
    assert all(getattr(record, "submitted_count", None) == 2 for record in paper_started_events)
    failed_events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_download_paper_failed"
    ]
    assert len(failed_events) == 1
    assert getattr(failed_events[0], "error_class", None) == "RuntimeError"
    assert getattr(failed_events[0], "workers", None) == 1
    assert getattr(failed_events[0], "batch_index", None) == 1
    assert getattr(failed_events[0], "submitted_count", None) == 2
    completed_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_download_completed"
    )
    assert getattr(completed_event, "workers", None) == 1
    assert getattr(completed_event, "submitted_count", None) == 2
    assert getattr(completed_event, "completed_count", None) == 2


def test_pdf_flow_reprocess_filter_does_not_depend_on_rolled_back_fields():
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    # Simulate post-rollback papers with pdf/raw-reference fields unset.
    paper_repo.find_projections.return_value = iter([_paper_projection("paper_after_rollback")])

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "pdf_after_rollback"}
    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader"
    ) as mock_downloader_cls:
        mock_downloader = mock_downloader_cls.return_value
        mock_downloader.process_paper.return_value = (
            fake_artifact,
            {"source_name": "openreview"},
        )
        result = workflow.execute(
            job_id="job_reprocess",
            run_id="run_reprocess",
            config={"execution_mode": "reprocess"},
        )

    query_filter = paper_repo.find_projections.call_args.kwargs["query_filter"]
    assert query_filter == {
        "audit.job_id": "job_reprocess",
        "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
    }
    assert "artifacts.pdf" not in query_filter
    assert "artifacts.raw_references.pdf_download" not in query_filter
    assert "governance.state" not in query_filter
    assert result["processed_count"] == 1
    assert result["failed_count"] == 0


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_pdf_flow_reprocess_excludes_quarantined_papers(
    mock_downloader_cls: MagicMock,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    # Repository returns only papers matching query_filter; simulate 9 valid selected.
    paper_repo.find_projections.return_value = iter(
        [_paper_projection(f"paper_{idx}") for idx in range(1, 10)]
    )

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {"artifact_id": "pdf_any"}
    mock_downloader = mock_downloader_cls.return_value
    mock_downloader.process_paper.return_value = (
        fake_artifact,
        {"source_name": "openreview"},
    )

    result = workflow.execute(
        job_id="job_qc",
        run_id="run_reprocess",
        config={"execution_mode": "reprocess"},
    )

    query_filter = paper_repo.find_projections.call_args.kwargs["query_filter"]
    assert query_filter == {
        "audit.job_id": "job_qc",
        "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
    }
    assert result["processed_count"] == 9
    assert result["failed_count"] == 0


def test_pdf_flow_failure_writes_error_details_and_pointer_traceability():
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([_paper_projection("paper_failed_only")])

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader"
    ) as mock_downloader_cls:
        mock_downloader = mock_downloader_cls.return_value
        mock_downloader.process_paper.side_effect = RuntimeError("download timeout")
        result = workflow.execute(job_id="job_fail", run_id="run_fail", config={})

    assert result["processed_count"] == 0
    assert result["failed_count"] == 1

    failure_raw_doc = raw_repo.insert_responses.call_args.args[0][0]
    assert failure_raw_doc.is_success is False
    assert failure_raw_doc.error_details is not None
    assert "RuntimeError: download timeout" in failure_raw_doc.error_details

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["paper_id"] == "paper_failed_only"
    assert "artifacts.pdf" not in patch_payload["blocks"]
    assert (
        patch_payload["blocks"]["artifacts.raw_references.pdf_download"]
        == failure_raw_doc.response_id
    )
    # Control-plane on terminal failure
    assert patch_payload["blocks"]["governance.module_completion.pdf_download"] is True
    assert patch_payload["blocks"]["governance.module_failures.pdf_download"]["error_type"] == "TERMINAL"
    assert patch_payload["blocks"]["governance.module_failures.pdf_download"]["error_code"] == "PDF_UNKNOWN_ERROR"


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_pdf_flow_concurrent_batches_preserve_contract_and_traceability(
    mock_downloader_cls: MagicMock,
    caplog: pytest.LogCaptureFixture,
):
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [
            _paper_projection("paper_fast"),
            _paper_projection("paper_fail"),
            _paper_projection("paper_slow"),
        ]
    )

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {
        "artifact_id": "pdf_ok",
        "artifact_type": "pdf",
    }

    def _side_effect(projection: dict):
        paper_id = projection["paper_id"]
        if paper_id == "paper_slow":
            return (
                fake_artifact,
                {
                    "source_name": "openreview",
                    "http_status_code": 200,
                    "url_host": "openreview.net",
                    "url_path": "/pdf",
                    "split_mode": "single_page",
                },
            )
        if paper_id == "paper_fail":
            raise RuntimeError("download boom")
        return (
            fake_artifact,
            {
                "source_name": "openreview",
                "http_status_code": 200,
                "url_host": "openreview.net",
                "url_path": "/pdf",
                "split_mode": "single_page",
            },
        )

    mock_downloader = mock_downloader_cls.return_value
    mock_downloader.process_paper.side_effect = _side_effect

    class _FakeFuture:
        def __init__(self, *, result: dict):
            self._result = result

        def result(self) -> dict:
            return self._result

    class _FakeThreadPoolExecutor:
        def __init__(self, max_workers: int):
            self.max_workers = max_workers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, *args, **kwargs):
            return _FakeFuture(result=fn(*args, **kwargs))

    def _reversed_as_completed(futures):
        # Force completion order opposite to submission order.
        return list(reversed(list(futures)))

    caplog.set_level(
        logging.INFO,
        logger="skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow",
    )
    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.ThreadPoolExecutor",
        _FakeThreadPoolExecutor,
    ), patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.as_completed",
        _reversed_as_completed,
    ):
        result = workflow.execute(
            job_id="job_concurrent",
            run_id="run_concurrent",
            config={"workers": 3, "concurrency_batch_size": 2},
        )

    assert result["processed_count"] == 2
    assert result["failed_count"] == 1
    assert raw_repo.insert_responses.call_count == 2
    assert paper_repo.bulk_patch_blocks.call_count == 2
    assert [len(call.args[0]) for call in raw_repo.insert_responses.call_args_list] == [2, 1]
    assert [len(call.args[0]) for call in paper_repo.bulk_patch_blocks.call_args_list] == [2, 1]

    inserted_raw_docs = [
        raw_doc
        for call in raw_repo.insert_responses.call_args_list
        for raw_doc in call.args[0]
    ]
    assert len(inserted_raw_docs) == 3

    patched_records = [
        patch_payload
        for call in paper_repo.bulk_patch_blocks.call_args_list
        for patch_payload in call.args[0]
    ]
    assert len(patched_records) == 3

    patch_by_paper_id = {patch["paper_id"]: patch for patch in patched_records}
    assert set(patch_by_paper_id.keys()) == {"paper_fast", "paper_fail", "paper_slow"}
    assert "artifacts.pdf" in patch_by_paper_id["paper_fast"]["blocks"]
    assert "artifacts.pdf" in patch_by_paper_id["paper_slow"]["blocks"]
    assert "artifacts.pdf" not in patch_by_paper_id["paper_fail"]["blocks"]
    # Control-plane on success papers
    assert patch_by_paper_id["paper_fast"]["blocks"]["governance.module_completion.pdf_download"] is True
    assert patch_by_paper_id["paper_slow"]["blocks"]["governance.module_completion.pdf_download"] is True
    assert "governance.module_failures.pdf_download" not in patch_by_paper_id["paper_fast"]["blocks"]
    assert "governance.module_failures.pdf_download" not in patch_by_paper_id["paper_slow"]["blocks"]
    # Control-plane on terminal failure
    assert patch_by_paper_id["paper_fail"]["blocks"]["governance.module_completion.pdf_download"] is True
    assert patch_by_paper_id["paper_fail"]["blocks"]["governance.module_failures.pdf_download"]["error_type"] == "TERMINAL"
    for patch_payload in patched_records:
        assert "artifacts.raw_references.pdf_download" in patch_payload["blocks"]
    expected_pointer_by_paper = {
        "paper_fast": workflow._response_id(
            source_name="openreview",
            job_id="job_concurrent",
            paper_id="paper_fast",
        ),
        "paper_slow": workflow._response_id(
            source_name="openreview",
            job_id="job_concurrent",
            paper_id="paper_slow",
        ),
        "paper_fail": workflow._response_id(
            source_name="openreview",
            job_id="job_concurrent",
            paper_id="paper_fail",
        ),
    }
    for paper_id, expected_pointer in expected_pointer_by_paper.items():
        assert (
            patch_by_paper_id[paper_id]["blocks"]["artifacts.raw_references.pdf_download"]
            == expected_pointer
        )
    raw_doc_ids = {doc.response_id for doc in inserted_raw_docs}
    assert raw_doc_ids == set(expected_pointer_by_paper.values())
    fail_doc = next(doc for doc in inserted_raw_docs if doc.response_id == expected_pointer_by_paper["paper_fail"])
    assert fail_doc.is_success is False
    assert fail_doc.error_details is not None

    started_by_index = {
        getattr(record, "paper_index", None): record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_download_paper_started"
    }
    assert started_by_index[1].batch_index == 1
    assert started_by_index[2].batch_index == 1
    assert started_by_index[3].batch_index == 2
    assert started_by_index[1].submitted_count == 2
    assert started_by_index[2].submitted_count == 2
    assert started_by_index[3].submitted_count == 3


@pytest.mark.parametrize("execution_mode", ["run", "continue"])
def test_pdf_flow_run_continue_uses_pessm_filter(execution_mode: str):
    resolved_mode = ExecutionMode(execution_mode)
    query_filter = PdfDownloadWorkflow._build_query_filter(
        job_id="job_pessm",
        execution_mode=resolved_mode,
    )

    # QC-failed always excluded at top level.
    assert query_filter["audit.job_id"] == "job_pessm"
    assert query_filter["governance.module_failures.quality_gate.error_type"] == {"$ne": "TERMINAL"}
    # Flat PESSM-only filter — no $or, no dual-read
    assert "$or" not in query_filter
    assert query_filter["governance.module_completion.pdf_download"] == {"$ne": True}
    assert query_filter["governance.module_failures.pdf_download.error_type"] == {"$ne": "TERMINAL"}
    # governance.is_valid must never appear
    assert "governance.is_valid" not in query_filter
    assert len(query_filter) == 4  # job_id + QC + pessm completion + pessm failure


def test_pdf_flow_reprocess_filter_excludes_only_qc_failed():
    resolved_mode = ExecutionMode.REPROCESS
    query_filter = PdfDownloadWorkflow._build_query_filter(
        job_id="job_reprocess_internal",
        execution_mode=resolved_mode,
    )

    assert query_filter == {
        "audit.job_id": "job_reprocess_internal",
        "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
    }
    assert "governance.is_valid" not in query_filter
    assert "governance.state" not in query_filter
    assert "$or" not in query_filter


def test_patch_control_plane_success():
    """Direct unit test: _patch_control_plane on success."""
    result = PdfDownloadWorkflow._patch_control_plane(
        paper_id="paper_good", status="success",
    )
    assert result == {"governance.module_completion.pdf_download": True}


def test_patch_control_plane_terminal():
    """Direct unit test: _patch_control_plane on terminal failure."""
    result = PdfDownloadWorkflow._patch_control_plane(
        paper_id="paper_terminal", status="terminal",
        error_details={
            "error_code": "PDF_HTTP_FATAL",
            "message": "connection refused",
            "attempt_count": 3,
        },
    )
    assert result["governance.module_completion.pdf_download"] is True
    failure = result["governance.module_failures.pdf_download"]
    assert failure["error_type"] == "TERMINAL"
    assert failure["error_code"] == "PDF_HTTP_FATAL"
    assert failure["message"] == "connection refused"
    assert failure["attempt_count"] >= 3
    assert "failed_at" in failure


def test_patch_control_plane_transient():
    """Direct unit test: _patch_control_plane on transient failure."""
    result = PdfDownloadWorkflow._patch_control_plane(
        paper_id="paper_transient", status="transient",
        error_details={
            "error_code": "PDF_TIMEOUT",
            "message": "timed out after 30s",
            "attempt_count": 1,
        },
    )
    assert result["governance.module_completion.pdf_download"] is False
    failure = result["governance.module_failures.pdf_download"]
    assert failure["error_type"] == "TRANSIENT"
    assert failure["error_code"] == "PDF_TIMEOUT"
    assert failure["message"] == "timed out after 30s"
    assert failure["attempt_count"] >= 1
    assert "failed_at" in failure


def test_patch_control_plane_dot_notation_no_sibling_wipe():
    """_patch_control_plane returns flat dot-notation keys, not nested dicts."""
    # Success - should have flat key only
    success_patch = PdfDownloadWorkflow._patch_control_plane(
        paper_id="p1", status="success",
    )
    assert "governance.module_completion.pdf_download" in success_patch
    assert "governance.module_completion" not in success_patch  # no nested key

    # Transient - should have flat keys only
    transient_patch = PdfDownloadWorkflow._patch_control_plane(
        paper_id="p1", status="transient",
        error_details={"error_code": "PDF_TIMEOUT", "message": "timeout", "attempt_count": 1},
    )
    assert "governance.module_completion.pdf_download" in transient_patch
    assert "governance.module_failures.pdf_download" in transient_patch
    assert "governance.module_completion" not in transient_patch   # no nested key
    assert "governance.module_failures" not in transient_patch     # no nested key

    # Terminal - should have flat keys only
    terminal_patch = PdfDownloadWorkflow._patch_control_plane(
        paper_id="p1", status="terminal",
        error_details={"error_code": "PDF_SOURCE_MISSING", "message": "no source", "attempt_count": 1},
    )
    assert "governance.module_completion.pdf_download" in terminal_patch
    assert "governance.module_failures.pdf_download" in terminal_patch
    assert "governance.module_completion" not in terminal_patch   # no nested key
    assert "governance.module_failures" not in terminal_patch     # no nested key


def test_patch_control_plane_success_no_failure_entry():
    """Success patch must NOT include module_failures.pdf_download key."""
    patch = PdfDownloadWorkflow._patch_control_plane(
        paper_id="p1", status="success",
    )
    assert "governance.module_completion.pdf_download" in patch
    assert patch["governance.module_completion.pdf_download"] is True
    assert "governance.module_failures.pdf_download" not in patch


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_pdf_flow_control_plane_on_terminal_failure(mock_downloader_cls: MagicMock):
    """Terminal failure: module_completion=True + module_failures=TERMINAL."""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([_paper_projection("paper_terminal")])

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    mock_downloader = mock_downloader_cls.return_value
    mock_downloader.process_paper.side_effect = RuntimeError("terminal error")

    result = workflow.execute(
        job_id="job_terminal", run_id="run_terminal", config={"openreview_requeue_max_attempts": 0},
    )

    assert result["processed_count"] == 0
    assert result["failed_count"] == 1

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    blocks = patch_payload["blocks"]
    # Terminal: module_completion=True, module_failures=TERMINAL
    assert blocks["governance.module_completion.pdf_download"] is True
    assert blocks["governance.module_failures.pdf_download"]["error_type"] == "TERMINAL"
    assert blocks["governance.module_failures.pdf_download"]["error_code"] == "PDF_UNKNOWN_ERROR"
    # Data-plane blocks preserved
    assert "artifacts.raw_references.pdf_download" in blocks
    assert "artifacts.pdf" not in blocks


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_pdf_flow_control_plane_on_transient_failure_non_requeued(mock_downloader_cls: MagicMock):
    """Non-requeued transient: module_completion=False + module_failures=TRANSIENT."""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([_paper_projection("paper_transient")])

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    mock_downloader = mock_downloader_cls.return_value
    mock_downloader.process_paper.side_effect = RuntimeError("transient error")

    with patch.object(
        PdfDownloadWorkflow, "_classify_error",
        return_value=("transient", "PDF_HTTP_RETRYABLE"),
    ):
        result = workflow.execute(
            job_id="job_transient", run_id="run_transient",
            config={"openreview_requeue_max_attempts": 0},
        )

    assert result["processed_count"] == 0
    assert result["failed_count"] == 1

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    blocks = patch_payload["blocks"]
    # Transient: module_completion=False, module_failures=TRANSIENT
    assert blocks["governance.module_completion.pdf_download"] is False
    assert blocks["governance.module_failures.pdf_download"]["error_type"] == "TRANSIENT"
    assert blocks["governance.module_failures.pdf_download"]["error_code"] == "PDF_HTTP_RETRYABLE"
    # Data-plane blocks preserved
    assert "artifacts.raw_references.pdf_download" in blocks
    assert "artifacts.pdf" not in blocks


def test_build_query_filter_run_mode_pessm_filter():
    """RUN mode: PESSM-only flat filter — no $or, no dual-read."""
    result = PdfDownloadWorkflow._build_query_filter(
        job_id="test-job",
        execution_mode=ExecutionMode.RUN,
    )

    # Base: QC isolation at top level
    assert result["audit.job_id"] == "test-job"
    assert result["governance.module_failures.quality_gate.error_type"] == {"$ne": "TERMINAL"}

    # Flat PESSM-only filter — no $or
    assert "$or" not in result
    assert result["governance.module_completion.pdf_download"] == {"$ne": True}
    assert result["governance.module_failures.pdf_download.error_type"] == {"$ne": "TERMINAL"}
    assert len(result) == 4


def test_build_query_filter_run_mode_excludes_terminal():
    """RUN mode: QC-failed papers (TERMINAL) excluded via top-level filter."""
    result = PdfDownloadWorkflow._build_query_filter(
        job_id="test-job",
        execution_mode=ExecutionMode.RUN,
    )

    # QC isolation at top level
    assert result["governance.module_failures.quality_gate.error_type"] == {"$ne": "TERMINAL"}
    # Flat filter — no $or branches to check
    assert "$or" not in result
    assert result["governance.module_completion.pdf_download"] == {"$ne": True}
    assert result["governance.module_failures.pdf_download.error_type"] == {"$ne": "TERMINAL"}


def test_build_query_filter_continue_mode_same_as_run():
    """CONTINUE mode produces the same PESSM-only filter as RUN mode (no $or)."""
    run_result = PdfDownloadWorkflow._build_query_filter(
        job_id="test-job",
        execution_mode=ExecutionMode.RUN,
    )
    continue_result = PdfDownloadWorkflow._build_query_filter(
        job_id="test-job",
        execution_mode=ExecutionMode.CONTINUE,
    )

    assert continue_result == run_result
    assert "$or" not in run_result
    assert len(run_result) == 4


def test_build_query_filter_reprocess_mode_qc_isolation():
    """REPROCESS mode: only audit.job_id + QC isolation, no $or."""
    result = PdfDownloadWorkflow._build_query_filter(
        job_id="test-job",
        execution_mode=ExecutionMode.REPROCESS,
    )

    # Base fields only
    assert result == {
        "audit.job_id": "test-job",
        "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
    }
    # Ensure no dual-read fields
    assert "$or" not in result
    assert "governance.module_completion" not in str(result.keys())
    assert "artifacts.pdf" not in str(result.keys())
    assert "governance.state" not in result


def test_build_query_filter_excludes_qc_failed_in_all_modes():
    """QC isolation predicate present in RUN, CONTINUE, AND REPROCESS."""
    for mode in (ExecutionMode.RUN, ExecutionMode.CONTINUE, ExecutionMode.REPROCESS):
        result = PdfDownloadWorkflow._build_query_filter(
            job_id="test-job",
            execution_mode=mode,
        )
        assert result["governance.module_failures.quality_gate.error_type"] == {"$ne": "TERMINAL"}, (
            f"QC isolation missing in {mode.value}"
        )


# ──────────────────────────────────────────────────────────────────────
# Execution mode integration tests (T-12)
#   These tests verify combined workflow behavior across
#   _build_query_filter + paper selection + processing + control-plane
#   writes for RUN, CONTINUE, and REPROCESS modes.
# ──────────────────────────────────────────────────────────────────────


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_run_mode_skips_completed_and_terminal(mock_downloader_cls: MagicMock):
    """RUN mode: papers with module_completion=True or QC TERMINAL are excluded."""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([_paper_projection("paper_active")])

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {
        "artifact_id": "pdf_active",
        "artifact_type": "pdf",
        "storage_location": "s3://bucket/key/full.pdf",
    }
    mock_downloader = mock_downloader_cls.return_value
    mock_downloader.process_paper.return_value = (
        fake_artifact,
        {
            "source_name": "openreview",
            "http_status_code": 200,
            "url_host": "openreview.net",
            "url_path": "/pdf",
            "split_mode": "single_page",
        },
    )

    result = workflow.execute(job_id="job_run", run_id="run_skip", config={})

    # ----- Filter structure asserts (what papers ARE excluded) -----
    query_filter = paper_repo.find_projections.call_args.kwargs["query_filter"]
    # PESSM-only flat filter — no $or
    assert "$or" not in query_filter
    assert query_filter["governance.module_completion.pdf_download"] == {"$ne": True}
    assert query_filter["governance.module_failures.pdf_download.error_type"] == {"$ne": "TERMINAL"}
    # Top-level QC isolation excludes TERMINAL QC papers
    assert (
        query_filter["governance.module_failures.quality_gate.error_type"]
        == {"$ne": "TERMINAL"}
    )

    # ----- Processing asserts (what papers ARE included) -----
    assert result["processed_count"] == 1
    assert result["failed_count"] == 0

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["paper_id"] == "paper_active"
    # Data-plane: artifact written
    assert patch_payload["blocks"]["artifacts.pdf"]["artifact_type"] == "pdf"
    # Control-plane: module_completion=True on success
    assert patch_payload["blocks"]["governance.module_completion.pdf_download"] is True


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_continue_mode_idempotent(mock_downloader_cls: MagicMock):
    """CONTINUE mode produces identical query_filter and processing to RUN mode."""
    runtime_config = _runtime_config()
    raw_repo = MagicMock()
    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {
        "artifact_id": "pdf_idem",
        "artifact_type": "pdf",
        "storage_location": "s3://bucket/key/idem.pdf",
    }
    mock_downloader = mock_downloader_cls.return_value
    mock_downloader.process_paper.return_value = (
        fake_artifact,
        {"source_name": "openreview", "http_status_code": 200, "url_host": "openreview.net", "url_path": "/pdf", "split_mode": "single_page"},
    )

    results = {}
    filters = {}

    for mode_name in ("run", "continue"):
        paper_repo = MagicMock()
        paper_repo.find_projections.return_value = iter([_paper_projection(f"paper_{mode_name}")])

        workflow = PdfDownloadWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            storage=MagicMock(),
        )
        result = workflow.execute(
            job_id="job_idem",
            run_id=f"run_idem_{mode_name}",
            config={"execution_mode": mode_name},
        )
        results[mode_name] = result
        filters[mode_name] = paper_repo.find_projections.call_args.kwargs["query_filter"]

    # Same filter structure
    assert filters["run"] == filters["continue"]

    # Same processing results
    assert results["run"]["processed_count"] == results["continue"]["processed_count"]
    assert results["run"]["failed_count"] == results["continue"]["failed_count"]


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_reprocess_mode_overrides(mock_downloader_cls: MagicMock):
    """REPROCESS mode selects scope papers regardless of prior completion status."""
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()

    # Paper has module_completion.pdf_download = True (already completed before)
    completed_paper = {
        "paper_id": "already_done",
        "core": {
            "primary_source": "openreview",
            "venue": {"name": "NeurIPS", "track": "main"},
            "publication_year": 2025,
        },
        "source": {
            "openreview": {
                "openreview_id": "done",
                "pdf_url": "https://openreview.net/pdf?id=done",
            },
        },
        "governance": {
            "module_completion": {"pdf_download": True},
        },
    }
    paper_repo.find_projections.return_value = iter([completed_paper])

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {
        "artifact_id": "pdf_redone",
        "artifact_type": "pdf",
        "storage_location": "s3://bucket/key/redone.pdf",
    }
    mock_downloader = mock_downloader_cls.return_value
    mock_downloader.process_paper.return_value = (
        fake_artifact,
        {"source_name": "openreview", "http_status_code": 200, "url_host": "openreview.net", "url_path": "/pdf", "split_mode": "single_page"},
    )

    result = workflow.execute(
        job_id="job_repro",
        run_id="run_repro_override",
        config={"execution_mode": "reprocess"},
    )

    # ----- Filter asserts: no $or, no module_completion, no artifacts.pdf -----
    query_filter = paper_repo.find_projections.call_args.kwargs["query_filter"]
    assert query_filter == {
        "audit.job_id": "job_repro",
        "governance.module_failures.quality_gate.error_type": {"$ne": "TERMINAL"},
    }
    assert "$or" not in query_filter
    assert "governance.module_completion" not in str(query_filter.keys())
    assert "artifacts.pdf" not in str(query_filter.keys())

    # ----- Processing asserts: paper gets reprocessed despite prior completion -----
    assert result["processed_count"] == 1
    assert result["failed_count"] == 0

    patch_payload = paper_repo.bulk_patch_blocks.call_args.args[0][0]
    assert patch_payload["paper_id"] == "already_done"
    assert patch_payload["blocks"]["artifacts.pdf"]["artifact_type"] == "pdf"
    # Control-plane on success
    assert patch_payload["blocks"]["governance.module_completion.pdf_download"] is True
    assert "governance.module_failures.pdf_download" not in patch_payload["blocks"]


# ────────────────────────────────────────────
# _classify_error unit tests
# ────────────────────────────────────────────


def test_classify_error_source_missing_terminal():
    """PdfSourceUrlMissingError → terminal, PDF_SOURCE_MISSING."""
    classification, error_code = PdfDownloadWorkflow._classify_error(
        PdfSourceUrlMissingError(paper_id="neurips-2025-001"),
        attempt_count=1,
        max_requeue_attempts=2,
    )
    assert classification == "terminal"
    assert error_code == "PDF_SOURCE_MISSING"


def test_classify_error_sdk_fetch_transient():
    """OpenReviewPdfFetchError within budget → transient."""
    classification, error_code = PdfDownloadWorkflow._classify_error(
        OpenReviewPdfFetchError(),
        attempt_count=0,
        max_requeue_attempts=2,
    )
    assert classification == "transient"
    assert error_code == "OR_SDK_FETCH_FAILED"


def test_classify_error_sdk_fetch_terminal_budget():
    """OpenReviewPdfFetchError budget exhausted → terminal."""
    classification, error_code = PdfDownloadWorkflow._classify_error(
        OpenReviewPdfFetchError(),
        attempt_count=2,
        max_requeue_attempts=2,
    )
    assert classification == "terminal"
    assert error_code == "OR_SDK_FETCH_FAILED"


def test_classify_error_http_retryable_transient():
    """PdfDownloadHttpError 5xx within budget → transient, PDF_HTTP_RETRYABLE."""
    exc = PdfDownloadHttpError("server error", status_code=503)
    classification, error_code = PdfDownloadWorkflow._classify_error(
        exc,
        attempt_count=0,
        max_requeue_attempts=2,
    )
    assert classification == "transient"
    assert error_code == "PDF_HTTP_RETRYABLE"


def test_classify_error_http_retryable_terminal_budget():
    """PdfDownloadHttpError 5xx budget exhausted → terminal, PDF_HTTP_RETRYABLE."""
    exc = PdfDownloadHttpError("server error", status_code=502)
    classification, error_code = PdfDownloadWorkflow._classify_error(
        exc,
        attempt_count=2,
        max_requeue_attempts=2,
    )
    assert classification == "terminal"
    assert error_code == "PDF_HTTP_RETRYABLE"


def test_classify_error_http_fatal_terminal():
    """PdfDownloadHttpError 4xx → terminal, PDF_HTTP_FATAL."""
    exc = PdfDownloadHttpError("not found", status_code=404)
    classification, error_code = PdfDownloadWorkflow._classify_error(
        exc,
        attempt_count=0,
        max_requeue_attempts=2,
    )
    assert classification == "terminal"
    assert error_code == "PDF_HTTP_FATAL"


def test_classify_error_http_fatal_401():
    """PdfDownloadHttpError 401 → terminal, PDF_HTTP_FATAL."""
    exc = PdfDownloadHttpError("unauthorized", status_code=401)
    classification, error_code = PdfDownloadWorkflow._classify_error(
        exc,
        attempt_count=0,
        max_requeue_attempts=2,
    )
    assert classification == "terminal"
    assert error_code == "PDF_HTTP_FATAL"


def test_classify_error_timeout_transient():
    """PdfDownloadTimeoutError within budget → transient, PDF_TIMEOUT."""
    classification, error_code = PdfDownloadWorkflow._classify_error(
        PdfDownloadTimeoutError(),
        attempt_count=0,
        max_requeue_attempts=2,
    )
    assert classification == "transient"
    assert error_code == "PDF_TIMEOUT"


def test_classify_error_timeout_terminal_budget():
    """PdfDownloadTimeoutError budget exhausted → terminal, PDF_TIMEOUT."""
    classification, error_code = PdfDownloadWorkflow._classify_error(
        PdfDownloadTimeoutError(),
        attempt_count=2,
        max_requeue_attempts=2,
    )
    assert classification == "terminal"
    assert error_code == "PDF_TIMEOUT"


def test_classify_error_content_invalid_terminal():
    """PdfContentValidationError → terminal, PDF_CONTENT_INVALID."""
    classification, error_code = PdfDownloadWorkflow._classify_error(
        PdfContentValidationError(),
        attempt_count=0,
        max_requeue_attempts=2,
    )
    assert classification == "terminal"
    assert error_code == "PDF_CONTENT_INVALID"


def test_classify_error_storage_transient():
    """PdfStorageUploadError within budget → transient, PDF_STORAGE_UPLOAD."""
    classification, error_code = PdfDownloadWorkflow._classify_error(
        PdfStorageUploadError(),
        attempt_count=0,
        max_requeue_attempts=2,
    )
    assert classification == "transient"
    assert error_code == "PDF_STORAGE_UPLOAD"


def test_classify_error_storage_terminal_budget():
    """PdfStorageUploadError budget exhausted → terminal, PDF_STORAGE_UPLOAD."""
    classification, error_code = PdfDownloadWorkflow._classify_error(
        PdfStorageUploadError(),
        attempt_count=2,
        max_requeue_attempts=2,
    )
    assert classification == "terminal"
    assert error_code == "PDF_STORAGE_UPLOAD"


def test_classify_error_unknown_exception():
    """Unknown exception → terminal, PDF_UNKNOWN_ERROR."""
    classification, error_code = PdfDownloadWorkflow._classify_error(
        RuntimeError("unexpected"),
        attempt_count=0,
        max_requeue_attempts=2,
    )
    assert classification == "terminal"
    assert error_code == "PDF_UNKNOWN_ERROR"


# ──────────────────────────────────────────────────────────────────────
# Edge case & integration tests (T-13)
# ──────────────────────────────────────────────────────────────────────


def test_empty_corpus_returns_zero():
    """Empty corpus: 0 papers match query → processed=0, failed=0, no exception.

    Covers design spec §11.3: empty corpus edge case.
    """
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([])

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    result = workflow.execute(job_id="job_empty", run_id="run_empty", config={})

    assert result["processed_count"] == 0
    assert result["failed_count"] == 0
    assert "message" in result


def test_enabled_false_short_circuits():
    """enabled=false → no DB/LLM/API calls, returns zeros, emits workflow_skipped.

    Proves: paper_repo.find_projections NEVER called when module is disabled.
    Covers design spec §11.3: enabled=False short-circuit.
    """
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()

    workflow = PdfDownloadWorkflow(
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

    # Short-circuit: no DB queries, no raw repo writes, no patches
    paper_repo.find_projections.assert_not_called()
    raw_repo.insert_responses.assert_not_called()
    paper_repo.bulk_patch_blocks.assert_not_called()

    assert result["processed_count"] == 0
    assert result["failed_count"] == 0
    assert "disabled by config" in result.get("message", "")


def test_i7_rollback_query_compatibility():
    """Rollback-query invariant: Pred ∩ RollbackTargets = ∅.

    Proves that the REPROCESS query filter does NOT depend on any field
    that the module writes (MODULE_BLOCK_MAP entries). If rollback unsets
    an owned field, the reprocess query must still select that paper.

    Covers I7 rollback-query compatibility constraint.
    """
    from skg_pipeline.app.orchestrators.module_registry import MODULE_BLOCK_MAP
    from skg_pipeline.contracts.models.enums import ModuleEnum

    # Reprocess filter keys
    reprocess_filter = PdfDownloadWorkflow._build_query_filter(
        job_id="test",
        execution_mode=ExecutionMode.REPROCESS,
    )
    filter_keys = set(reprocess_filter.keys())

    # Module block map entries (rollback targets)
    block_entries = set(MODULE_BLOCK_MAP[ModuleEnum.PDF_DOWNLOAD])

    # Intersection MUST be empty — no overlap between query predicate
    # and fields that this module can write (and thus might be rolled back).
    intersection = filter_keys & block_entries
    assert intersection == set(), (
        f"REPROCESS query depends on rollback-owned field(s): {intersection}. "
        f"Filter keys: {filter_keys}. Block entries: {block_entries}."
    )


# ── Signpost: QC failed paper excluded in all modes ──
#   Covered by test_build_query_filter_excludes_qc_failed_in_all_modes (line 1080).
#   That test verifies TERMINAL QC predicate is present in RUN, CONTINUE,
#   AND REPROCESS via _build_query_filter, covering all three modes.


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_concurrent_counts_correct(mock_downloader_cls: MagicMock):
    """Verify processed_count + failed_count == papers_total across requeue rounds.

    Three papers: one immediate success, one transient-then-success (requeued),
    one terminal failure. Ensures the invariant holds after requeue logic.
    """
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()

    papers = [
        _paper_projection("paper_ok"),
        _paper_projection("paper_transient_ok"),
        _paper_projection("paper_terminal"),
    ]
    paper_repo.find_projections.return_value = iter(papers)

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {
        "artifact_id": "pdf_any",
        "artifact_type": "pdf",
        "storage_location": "s3://bucket/key/any.pdf",
    }

    call_state: dict[str, int] = {}

    def _side_effect(projection: dict):
        pid = projection["paper_id"]
        call_state.setdefault(pid, 0)
        attempt = call_state[pid]
        call_state[pid] += 1

        if pid == "paper_ok":
            return (
                fake_artifact,
                {
                    "source_name": "openreview",
                    "http_status_code": 200,
                    "url_host": "openreview.net",
                    "url_path": "/pdf",
                    "split_mode": "single_page",
                },
            )
        if pid == "paper_transient_ok":
            if attempt == 0:
                # Transient within budget → triggers requeue
                raise PdfDownloadTimeoutError()
            return (
                fake_artifact,
                {
                    "source_name": "openreview",
                    "http_status_code": 200,
                    "url_host": "openreview.net",
                    "url_path": "/pdf",
                    "split_mode": "single_page",
                },
            )
        # paper_terminal: always fails as terminal (RuntimeError → PDF_UNKNOWN_ERROR)
        raise RuntimeError("terminal error")

    mock_downloader = mock_downloader_cls.return_value
    mock_downloader.process_paper.side_effect = _side_effect

    # Use deterministic single-threaded executor to control requeue order
    class _FakeFuture:
        def __init__(self, *, result: dict):
            self._result = result

        def result(self) -> dict:
            return self._result

    class _FakeThreadPoolExecutor:
        def __init__(self, max_workers: int):
            self.max_workers = max_workers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, *args, **kwargs):
            return _FakeFuture(result=fn(*args, **kwargs))

    def _identity_as_completed(futures):
        return futures

    with patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.ThreadPoolExecutor",
        _FakeThreadPoolExecutor,
    ), patch(
        "skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.as_completed",
        _identity_as_completed,
    ):
        result = workflow.execute(
            job_id="job_counts",
            run_id="run_counts",
            config={"openreview_requeue_max_attempts": 2},
        )

    assert result["processed_count"] == 2  # paper_ok + paper_transient_ok (2nd attempt)
    assert result["failed_count"] == 1  # paper_terminal
    assert result["processed_count"] + result["failed_count"] == len(papers)


def test_control_plane_not_in_block_map():
    """Verify module_completion and module_failures NOT in MODULE_BLOCK_MAP.

    Control-plane fields (governance.module_completion.pdf_download,
    governance.module_failures.pdf_download) are managed by _patch_control_plane,
    NOT by the module's data-plane block ownership. They must not appear in
    MODULE_BLOCK_MAP to avoid rollback conflicts.
    """
    from skg_pipeline.app.orchestrators.module_registry import MODULE_BLOCK_MAP
    from skg_pipeline.contracts.models.enums import ModuleEnum

    block_entries = MODULE_BLOCK_MAP[ModuleEnum.PDF_DOWNLOAD]

    assert "governance.module_completion.pdf_download" not in block_entries
    assert "governance.module_failures.pdf_download" not in block_entries

    # Sanity check: known data-plane fields ARE present
    assert "artifacts.pdf" in block_entries
    assert "artifacts.raw_references.pdf_download" in block_entries


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_sdk_disabled_no_accounts_ok(mock_downloader_cls: MagicMock):
    """SDK disabled + no accounts → workflow runs HTTP-only without ValueError.

    Verifies the ValueError guard clause (openreview_sdk_enabled=true +
    empty accounts) is correctly skipped when SDK is disabled.
    """
    runtime_config = _runtime_config()
    # Empty accounts in runtime config
    runtime_config.stages.artifact.pdf_download.model_dump.return_value[
        "openreview_accounts"
    ] = []
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter([_paper_projection("paper_no_sdk")])

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {
        "artifact_id": "pdf_no_sdk",
        "artifact_type": "pdf",
        "storage_location": "s3://bucket/key/no_sdk.pdf",
    }
    mock_downloader = mock_downloader_cls.return_value
    mock_downloader.process_paper.return_value = (
        fake_artifact,
        {
            "source_name": "openreview",
            "http_status_code": 200,
            "url_host": "openreview.net",
            "url_path": "/pdf",
            "split_mode": "single_page",
        },
    )

    # Should NOT raise ValueError despite empty accounts
    result = workflow.execute(
        job_id="job_no_sdk_no_accounts",
        run_id="run_no_sdk_no_accounts",
        config={"openreview_sdk_enabled": False},
    )

    assert result["processed_count"] == 1
    assert result["failed_count"] == 0


# ── Signpost: SDK enabled + no accounts raises ValueError ──
#   Covered by test_sdk_client_pool_requires_accounts_when_enabled (line 294).
#   That test verifies the ValueError(\"OPENREVIEW_ACCOUNTS_JSON\") is raised
#   when openreview_sdk_enabled=true and accounts list is empty.


@patch("skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow.PDFDownloader")
def test_degraded_mode_on_split_and_fallback_fail(
    mock_downloader_cls: MagicMock,
    caplog: pytest.LogCaptureFixture,
):
    """Degraded split mode: worker returns split_mode=degraded.

    Paper is still counted as processed, but degraded_split_count is
    tracked in the warning summary event.
    """
    runtime_config = _runtime_config()
    paper_repo = MagicMock()
    raw_repo = MagicMock()
    paper_repo.find_projections.return_value = iter(
        [_paper_projection("paper_degraded")]
    )

    workflow = PdfDownloadWorkflow(
        runtime_config=runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
        storage=MagicMock(),
    )

    fake_artifact = MagicMock()
    fake_artifact.model_dump.return_value = {
        "artifact_id": "pdf_degraded",
        "artifact_type": "pdf",
        "storage_location": "s3://bucket/key/degraded.pdf",
    }
    mock_downloader = mock_downloader_cls.return_value
    mock_downloader.process_paper.return_value = (
        fake_artifact,
        {
            "source_name": "openreview",
            "http_status_code": 200,
            "url_host": "openreview.net",
            "url_path": "/pdf",
            "split_mode": "degraded",
        },
    )

    caplog.set_level(
        logging.INFO,
        logger="skg_pipeline.app.workflows.stage4_artifact_processing.pdf_flow",
    )

    result = workflow.execute(
        job_id="job_degraded",
        run_id="run_degraded",
        config={},
    )

    # Paper counted as processed despite degraded split
    assert result["processed_count"] == 1
    assert result["failed_count"] == 0

    # Warning summary event tracks degraded split count
    warning_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage4_pdf_download_warning_summary"
    )
    assert getattr(warning_event, "degraded_split_count", None) == 1
    assert getattr(warning_event, "completed_count", None) == 1
    assert getattr(warning_event, "failed_count", None) == 0
