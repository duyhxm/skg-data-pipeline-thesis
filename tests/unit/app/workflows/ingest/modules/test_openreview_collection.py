from unittest.mock import MagicMock, create_autospec

import pytest
from skg_pipeline.app.workflows.ingest.modules.openreview_collection import (
    OpenReviewWorker,
)
from skg_pipeline.infrastructure.adapters.connectors.openreview.client import (
    OpenReviewClient,
)
from skg_pipeline.infrastructure.adapters.connectors.openreview.mapper import (
    OpenReviewFieldMapper,
)

from skg_pipeline.modules.stage1_primary.openreview_collection.config_manager import (
    OpenReviewConfigManager,
)


@pytest.fixture
def mock_client():
    return create_autospec(OpenReviewClient, instance=True)


@pytest.fixture
def mock_config_manager():
    manager = create_autospec(OpenReviewConfigManager, instance=True)
    # Resolve config configures target_venue_ids and api_version
    resolved = MagicMock()
    resolved.target_venue_ids = ["venue1"]
    resolved.api_version = 2
    resolved.mapping_rules = {}
    manager.resolve_config.return_value = resolved
    return manager


@pytest.fixture
def mock_mapper_factory():
    def factory(rules):
        mapper = create_autospec(OpenReviewFieldMapper, instance=True)

        def _map_record(raw_record, context=None):
            return {"id": raw_record.get("id"), "mapped": True}

        mapper.map_record.side_effect = _map_record
        return mapper

    return factory


def test_openreview_worker_chunking(
    mock_client, mock_config_manager, mock_mapper_factory
):
    # Setup client to yield 1234 records
    mock_client.get_all_notes.return_value = ({"id": f"note_{i}"} for i in range(1234))

    worker = OpenReviewWorker(
        client=mock_client,
        config_manager=mock_config_manager,
        mapper_factory=mock_mapper_factory,
        batch_size=500,
    )

    run_context = {"source_request": {}}

    results = list(worker.run(run_context))

    assert len(results) == 3

    # Check sizes for each yield chunk
    assert len(results[0]["domain_data"]) == 500
    assert len(results[0]["raw_responses"]) == 500

    assert len(results[1]["domain_data"]) == 500
    assert len(results[1]["raw_responses"]) == 500

    assert len(results[2]["domain_data"]) == 234
    assert len(results[2]["raw_responses"]) == 234
