from typing import Any, Iterator
from unittest.mock import MagicMock, create_autospec

import pytest

from skg_pipeline.app.workflows.ingest.module_executor import (
    IIngestPersistenceService,
    IngestModuleExecutor,
)


class DummyModule:
    """A dummy implementation of IIngestModule for testing."""

    def __init__(self, result: dict[str, Any]):
        self.result = result

    def run(self, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        yield self.result


class FailingModule:
    """A dummy module that simulates a failure."""

    def run(self, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        raise RuntimeError("Module failed repeatedly")


@pytest.fixture
def mock_persistence_service() -> MagicMock:
    return create_autospec(IIngestPersistenceService, instance=True)


def test_successful_execution_multiple_modules(
    mock_persistence_service: MagicMock,
) -> None:
    """Test successful execution spanning multiple dummy modules."""
    mod1 = DummyModule({"domain_data": {"entities": ["A"]}, "extra_key": "val1"})
    mod2 = DummyModule({"raw_responses": [{"id": 1}], "extra_key2": "val2"})

    executor = IngestModuleExecutor(
        modules={"module1": mod1, "module2": mod2}, strict_mode=True
    )

    payload = {
        "run_context": {"pipeline_run_id": "test-run-1"},
        "module_plan": {"module1": True, "module2": True},
        "original_key": "original_val",
    }
    run_id = "test-run-1"

    result = executor.execute(payload, run_id, mock_persistence_service)

    # Assert returns combined data
    assert result["original_key"] == "original_val"
    assert result["extra_key"] == "val1"
    assert result["extra_key2"] == "val2"
    assert result["domain_data"] == {"entities": ["A"]}
    assert result["raw_responses"] == [{"id": 1}]

    # Assert persistence called correctly
    expected_run_context = {"pipeline_run_id": "test-run-1"}
    mock_persistence_service.save_domain_data.assert_called_once_with(
        {"entities": ["A"]}, run_id, "module1", expected_run_context
    )
    mock_persistence_service.save_raw_responses.assert_called_once_with(
        [{"id": 1}], run_id, "module2", expected_run_context
    )


def test_strict_mode_true_crashes_on_error(mock_persistence_service: MagicMock) -> None:
    """Test strict_mode=True asserting workflow crashes on module error."""
    mod_fail = FailingModule()
    executor = IngestModuleExecutor(modules={"fail_mod": mod_fail}, strict_mode=True)

    payload = {"module_plan": {"fail_mod": True}}

    with pytest.raises(RuntimeError, match="Module failed repeatedly"):
        executor.execute(payload, "run-2", mock_persistence_service)

    mock_persistence_service.save_domain_data.assert_not_called()
    mock_persistence_service.save_raw_responses.assert_not_called()


def test_strict_mode_false_continues_on_error(
    mock_persistence_service: MagicMock,
) -> None:
    """Test strict_mode=False asserting pipeline continues if a module fails."""
    mod1 = DummyModule({"domain_data": "data1"})
    mod_fail = FailingModule()
    mod3 = DummyModule({"raw_responses": "raw3"})

    executor = IngestModuleExecutor(
        modules={"mod1": mod1, "fail_mod": mod_fail, "mod3": mod3}, strict_mode=False
    )

    payload = {"module_plan": {"mod1": True, "fail_mod": True, "mod3": True}}
    run_id = "run-3"

    result = executor.execute(payload, run_id, mock_persistence_service)

    # Assert both successful modules executed
    assert result["domain_data"] == "data1"
    assert result["raw_responses"] == "raw3"

    mock_persistence_service.save_domain_data.assert_called_once_with(
        "data1", run_id, "mod1", {}
    )
    mock_persistence_service.save_raw_responses.assert_called_once_with(
        "raw3", run_id, "mod3", {}
    )


def test_missing_module_plan_returns_original_payload(
    mock_persistence_service: MagicMock,
) -> None:
    """Test missing module_plan handles gracefully."""
    executor = IngestModuleExecutor(modules={}, strict_mode=True)
    payload = {"metadata": {}}
    result = executor.execute(payload, "run-4", mock_persistence_service)
    assert result == payload


def test_missing_module_strict_true(mock_persistence_service: MagicMock) -> None:
    """Test missing module in plan raises ValueError when strict_mode is True."""
    executor = IngestModuleExecutor(modules={}, strict_mode=True)
    payload = {"module_plan": {"nonexistent": True}}
    with pytest.raises(ValueError, match="Module 'nonexistent' not found."):
        executor.execute(payload, "run-5", mock_persistence_service)


def test_missing_module_strict_false(mock_persistence_service: MagicMock) -> None:
    """Test missing module in plan continues when strict_mode is False."""
    mod1 = DummyModule({"domain_data": "data1"})
    executor = IngestModuleExecutor(modules={"mod1": mod1}, strict_mode=False)
    payload = {"module_plan": {"nonexistent": True, "mod1": True}}

    result = executor.execute(payload, "run-6", mock_persistence_service)
    assert result["domain_data"] == "data1"
