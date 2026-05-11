from unittest.mock import MagicMock

import pytest

from skg_pipeline.app.workflows.ingest.workflow import IngestWorkflow


@pytest.fixture
def mock_factory():
    factory = MagicMock()
    return factory


def test_workflow_happy_path(mock_factory):
    validator = mock_factory.get_validator.return_value
    executor = mock_factory.get_executor.return_value
    persistence = mock_factory.get_persistence_service.return_value

    input_payload = {
        "run_context": {
            "pipeline_run_id": "test_run_123",
            "config_hash": "cfg123",
            "git_sha": "abcdef0",
            "input_snapshot_id": "snap123",
        },
        "module_plan": {"metadata_collect": True, "arxiv_enrich": False},
    }
    executor_result = {"domain_data": [{"canonical_id": "paper-1"}]}
    expected_output = {
        "run_context": input_payload["run_context"],
        "records": [{"canonical_id": "paper-1"}],
        "module_run_summary": [
            {
                "module_name": "metadata_collect",
                "status": "completed",
                "processed_count": 1,
                "error_count": 0,
            },
            {
                "module_name": "arxiv_enrich",
                "status": "skipped",
                "processed_count": 0,
                "error_count": 0,
            },
        ],
    }

    executor.execute.return_value = executor_result

    workflow = IngestWorkflow(mock_factory)
    result = workflow.run(input_payload)

    # Asserts
    assert result == expected_output
    validator.validate_input.assert_called_once_with(input_payload)
    mock_factory.check_infrastructure.assert_called_once()
    persistence.start_run.assert_called_once_with("test_run_123")
    executor.execute.assert_called_once_with(
        input_payload, run_id="test_run_123", persistence_service=persistence
    )
    validator.validate_output.assert_called_once_with(expected_output)
    persistence.complete_run.assert_called_once_with("test_run_123")


def test_workflow_exception_handling(mock_factory):
    executor = mock_factory.get_executor.return_value
    persistence = mock_factory.get_persistence_service.return_value

    input_payload = {"run_context": {"pipeline_run_id": "test_run_error"}}
    executor.execute.side_effect = Exception("Execution failed")

    workflow = IngestWorkflow(mock_factory)

    with pytest.raises(Exception, match="Execution failed"):
        workflow.run(input_payload)

    # Finally block must execute
    persistence.complete_run.assert_called_once_with("test_run_error")


def test_workflow_validation_failure(mock_factory):
    validator = mock_factory.get_validator.return_value
    persistence = mock_factory.get_persistence_service.return_value

    input_payload = {"run_context": {"pipeline_run_id": "test_run_invalid"}}
    validator.validate_input.side_effect = ValueError("Invalid input")

    workflow = IngestWorkflow(mock_factory)

    with pytest.raises(ValueError, match="Invalid input"):
        workflow.run(input_payload)

    # Pipeline halts immediately
    persistence.start_run.assert_not_called()
    mock_factory.check_infrastructure.assert_not_called()
    persistence.complete_run.assert_not_called()
