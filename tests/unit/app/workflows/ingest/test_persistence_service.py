from unittest.mock import MagicMock, create_autospec

from skg_pipeline.app.workflows.ingest.persistence_service import (
    IngestPersistenceService,
)

from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.raw_response_repository import (
    RawResponseRepository,
)


def test_save_domain_data():
    paper_repo = create_autospec(PaperRepository, instance=True)
    raw_response_repo = create_autospec(RawResponseRepository, instance=True)
    service = IngestPersistenceService(paper_repo, raw_response_repo)

    papers = [{"id": "1", "title": "Paper 1"}]
    service.save_domain_data(papers, "run_id_1", "test_module", {"context": True})

    # The service injects _run_id
    expected_papers = [{"id": "1", "title": "Paper 1", "_run_id": "run_id_1"}]
    paper_repo.upsert_many.assert_called_once_with(records=expected_papers, run_context={"context": True})


def test_save_domain_data_empty():
    paper_repo = create_autospec(PaperRepository, instance=True)
    raw_response_repo = create_autospec(RawResponseRepository, instance=True)
    service = IngestPersistenceService(paper_repo, raw_response_repo)

    service.save_domain_data([], "run_id_1", "test_module", {"context": True})
    paper_repo.upsert_many.assert_not_called()


def test_save_raw_responses():
    paper_repo = create_autospec(PaperRepository, instance=True)
    raw_response_repo = create_autospec(RawResponseRepository, instance=True)
    service = IngestPersistenceService(paper_repo, raw_response_repo)

    responses = [{"id": "1", "raw": "data"}]
    service.save_raw_responses(responses, "run_id_1", "test_module", {"context": True})

    expected_responses = [{"id": "1", "raw": "data", "_run_id": "run_id_1"}]
    raw_response_repo.insert_many.assert_called_once_with(raw_responses=expected_responses, run_context={"context": True}, module_name="test_module")


def test_save_raw_responses_empty():
    paper_repo = create_autospec(PaperRepository, instance=True)
    raw_response_repo = create_autospec(RawResponseRepository, instance=True)
    service = IngestPersistenceService(paper_repo, raw_response_repo)

    service.save_raw_responses([], "run_id_1", "test_module", {"context": True})
    raw_response_repo.insert_many.assert_not_called()


def test_start_run():
    paper_repo = create_autospec(PaperRepository, instance=True)
    raw_response_repo = create_autospec(RawResponseRepository, instance=True)
    pipeline_runs_repo = MagicMock()
    service = IngestPersistenceService(
        paper_repo, raw_response_repo, pipeline_runs_repo
    )

    service.start_run("run_1", "arg1", kwarg1="val1")
    pipeline_runs_repo.start_run.assert_called_once_with("run_1", "arg1", kwarg1="val1")


def test_update_cursor_progress():
    paper_repo = create_autospec(PaperRepository, instance=True)
    raw_response_repo = create_autospec(RawResponseRepository, instance=True)
    pipeline_runs_repo = MagicMock()
    service = IngestPersistenceService(
        paper_repo, raw_response_repo, pipeline_runs_repo
    )

    cursor = {"progress": 100}
    service.update_cursor_progress("run_1", cursor, "arg1", kwarg1="val1")
    pipeline_runs_repo.update_cursor.assert_called_once_with(
        "run_1", cursor, "arg1", kwarg1="val1"
    )


def test_complete_run():
    paper_repo = create_autospec(PaperRepository, instance=True)
    raw_response_repo = create_autospec(RawResponseRepository, instance=True)
    pipeline_runs_repo = MagicMock()
    service = IngestPersistenceService(
        paper_repo, raw_response_repo, pipeline_runs_repo
    )

    service.complete_run("run_1", "arg1", kwarg1="val1")
    pipeline_runs_repo.complete_run.assert_called_once_with(
        "run_1", "arg1", kwarg1="val1"
    )


def test_state_tracking_no_repo():
    paper_repo = create_autospec(PaperRepository, instance=True)
    raw_response_repo = create_autospec(RawResponseRepository, instance=True)
    service = IngestPersistenceService(paper_repo, raw_response_repo)

    # Should not raise any errors
    service.start_run("run_1")
    service.update_cursor_progress("run_1", {"progress": 100})
    service.complete_run("run_1")
    service.start_run("run_1")
    service.update_cursor_progress("run_1", {"progress": 100})
    service.complete_run("run_1")
