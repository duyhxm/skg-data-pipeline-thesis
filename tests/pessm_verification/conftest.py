"""Test fixtures for PESSM verification tests."""

from unittest.mock import Mock

import pytest

from skg_pipeline.app.orchestrators.context import WorkflowContext


@pytest.fixture
def mock_runtime_config():
    """Mock RuntimeConfig."""
    return Mock()


@pytest.fixture
def mock_paper_repo():
    """Mock PaperRepository."""
    return Mock()


@pytest.fixture
def mock_raw_repo():
    """Mock RawResponseRepository."""
    return Mock()


@pytest.fixture
def mock_secrets_resolver():
    """Mock SecretsResolver."""
    return Mock()


@pytest.fixture
def mock_job_repo():
    """Mock PipelineJobRepository."""
    return Mock()


@pytest.fixture
def mock_workflow_context(
    mock_runtime_config,
    mock_paper_repo,
    mock_raw_repo,
    mock_secrets_resolver,
    mock_job_repo,
):
    """Create a mocked WorkflowContext with all dependencies."""
    return WorkflowContext(
        runtime_config=mock_runtime_config,
        secrets_resolver=mock_secrets_resolver,
        paper_repo=mock_paper_repo,
        raw_repo=mock_raw_repo,
        job_repo=mock_job_repo,
    )
