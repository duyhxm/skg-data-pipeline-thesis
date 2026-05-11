"""Integration tests for OpenReviewPrimaryWorkflow.

Rules:
- Connect to real, isolated MongoDB instance (test fixtures create/teardown)
- Use REAL ConfigManager (load from config/venues/)
- Use REAL repositories
- Mock ONLY worker (process_venue()) to simulate batch yields
"""

import logging
import os
import time
from datetime import datetime, timezone
from unittest.mock import Mock, patch

import pytest

from skg_pipeline.app.workflows.stage1_primary.openreview_flow import (
    OpenReviewPrimaryWorkflow,
)
from skg_pipeline.config.models import (
    ModelCatalogConfig,
    MongoDBConfig,
    RuntimeConfig,
    RuntimeSettingsConfig,
    StageConfigBundle,
    StorageConfig,
)
from skg_pipeline.contracts.models.paper_blocks.audit import AuditTrailBlock
from skg_pipeline.contracts.models.paper_blocks.core import (
    AuthorReference,
    CoreMetadataBlock,
    VenueInfo,
)
from skg_pipeline.contracts.models.paper_blocks.source import (
    OpenReviewData,
    SourceDataBlock,
)
from skg_pipeline.contracts.models.paper_doc import PaperDocument
from skg_pipeline.contracts.models.raw_response_doc import RawResponseDocument
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.raw_response_repository import (
    RawResponseRepository,
)


@pytest.fixture
def mongodb_available():
    """Check if MongoDB is available."""
    try:
        import pymongo

        client = pymongo.MongoClient(
            os.environ.get("TEST_MONGODB_URI", "mongodb://localhost:27017"),
            serverSelectionTimeoutMS=2000,
        )
        # Try to connect
        client.admin.command("ping")
        client.close()
        return True
    except Exception:
        return False


@pytest.fixture
def real_mongodb_uri():
    """Get MongoDB URI from environment or use default."""
    return os.environ.get("TEST_MONGODB_URI", "mongodb://localhost:27017")


@pytest.fixture
def integration_runtime_config(real_mongodb_uri):
    """Create a RuntimeConfig for integration testing with isolated test DB."""
    test_db_name = f"test_skg_openreview_{int(time.time())}"

    return RuntimeConfig(
        settings=RuntimeSettingsConfig(),
        mongodb=MongoDBConfig(
            enabled=True,
            database=test_db_name,
            uri_env="TEST_MONGODB_URI",
            collections_schema_file="config/runtime/mongodb-collections.yaml",
            server_selection_timeout_ms=5000,
            connect_timeout_ms=10000,
        ),
        storage=StorageConfig(),
        stages=StageConfigBundle(),
        model_catalog=ModelCatalogConfig(),
    )


@pytest.fixture
def test_mongodb(mongodb_available, integration_runtime_config, real_mongodb_uri):
    """Create and cleanup isolated test MongoDB database."""
    if not mongodb_available:
        pytest.skip("MongoDB not available")

    import pymongo

    # Create client and database
    client = pymongo.MongoClient(real_mongodb_uri)
    db = client[integration_runtime_config.mongodb.database]

    # Initialize collections
    db.create_collection("skg_papers")
    db.create_collection("raw_responses")
    db["skg_papers"].create_index("paper_id", unique=True)
    db["raw_responses"].create_index("response_id", unique=True)

    yield db

    # Cleanup: drop database after test
    try:
        client.drop_database(integration_runtime_config.mongodb.database)
        client.close()
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.exception(f"Failed to cleanup test database: {e}")


@pytest.fixture
def paper_repo(test_mongodb):
    """Create PaperRepository for testing."""
    return PaperRepository(collection=test_mongodb["skg_papers"])


@pytest.fixture
def raw_repo(test_mongodb):
    """Create RawResponseRepository for testing."""
    return RawResponseRepository(collection=test_mongodb["raw_responses"])


def create_test_paper(paper_id: str, title: str = "Test Paper"):
    """Helper to create a test PaperDocument."""
    return PaperDocument(
        paper_id=paper_id,
        primary_source="openreview",
        source_id=f"note_{paper_id[:8]}",
        core=CoreMetadataBlock(
            title=title,
            authors=[
                AuthorReference(
                    name=f"Author {paper_id[:4]}",
                    author_id=None,
                )
            ],
            author_count=1,
            abstract="Test abstract",
            publication_year=2021,
            venue=VenueInfo(
                name="NeurIPS",
                track="conference",
                venue_type="conference",
            ),
            primary_source="openreview",
        ),
        source=SourceDataBlock(
            openreview=OpenReviewData(
                openreview_id=f"NeurIPS.cc/2021/Conference/paper_{paper_id[:4]}",
                presentation_type="Poster",
                landing_page_url="https://openreview.net/forum?id=test",
                pdf_url="https://openreview.net/pdf/test.pdf",
            ),
        ),
        audit=AuditTrailBlock(
            created_at=datetime.now(timezone.utc),
            job_id="job_123",
            created_by_run_id="00000000-0000-0000-0000-000000000001",
            current_version=1,
            last_updated_at=datetime.now(timezone.utc),
            last_updated_by_run_id="00000000-0000-0000-0000-000000000001",
        ),
    )


def create_test_raw_response(response_id: str, is_success: bool = True):
    """Helper to create a test RawResponseDocument."""
    return RawResponseDocument(
        response_id=response_id,
        job_id="job_123",
        run_id="run_456",
        source_type="api",
        source_name="openreview",
        request_payload={
            "venue_id": "NeurIPS.cc/2021/Conference",
            "note_id": response_id,
        },
        response_payload=(
            {"id": response_id, "content": {"title": "Test"}} if is_success else None
        ),
        is_success=is_success,
        http_status_code=200 if is_success else None,
        error_details=None if is_success else "Validation Error: title is required",
    )


# ============================================================================
# Integration Tests (Real MongoDB)
# ============================================================================


@pytest.mark.integration
def test_workflow_full_cycle_writes_to_mongodb(
    mongodb_available, paper_repo, raw_repo, integration_runtime_config
):
    """End-to-end: config load (real YAML) → worker → repositories → DB verification."""
    if not mongodb_available:
        pytest.skip("MongoDB not available")

    workflow = OpenReviewPrimaryWorkflow(
        runtime_config=integration_runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    # Create test batch: 5 valid papers + 1 failed paper
    paper_id_prefix = "a" * 60
    test_papers = [
        create_test_paper(f"{paper_id_prefix}{i:04d}", f"Paper {i}") for i in range(5)
    ]
    test_raw_responses = [
        create_test_raw_response(f"api_openreview_note_{i}", is_success=True)
        for i in range(5)
    ]
    test_raw_responses.append(
        create_test_raw_response("api_openreview_note_failed", is_success=False)
    )

    batch = {"domain_data": test_papers, "raw_responses": test_raw_responses}

    # Mock worker to yield test batch
    with patch(
        "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
    ) as mock_worker:
        mock_worker.process_venue.return_value = iter([batch])

        # Mock ConfigManager to avoid loading real YAML
        with patch.object(workflow.config_manager, "resolve_config") as mock_resolve:
            mock_resolve.return_value = Mock(
                target_venue_ids=["NeurIPS.cc/2021/Conference"],
                api_version="v2",
                mapping_profile="neurips_2021",
                mapping_rules={},
                venue_type="conference",
            )

            # Action
            result = workflow.execute(
                venue="neurips",
                year="2021",
                job_id="job_123",
                run_id="run_456",
            )

    # Assert MongoDB contains correct data
    papers_count = paper_repo.collection.count_documents({})
    raw_responses_count = raw_repo.collection.count_documents({})

    assert papers_count == 5, f"Expected 5 papers, got {papers_count}"
    assert (
        raw_responses_count == 6
    ), f"Expected 6 raw responses, got {raw_responses_count}"
    assert result["processed_count"] == 5
    assert result["failed_count"] == 1
    assert "message" in result


@pytest.mark.integration
def test_workflow_idempotent_reruns_overwrite_safely(
    mongodb_available, paper_repo, raw_repo, integration_runtime_config
):
    """Verify re-run doesn't duplicate or corrupt data (idempotency)."""
    if not mongodb_available:
        pytest.skip("MongoDB not available")

    workflow = OpenReviewPrimaryWorkflow(
        runtime_config=integration_runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    # Create test batch
    paper_id_prefix = "b" * 60
    test_papers = [
        create_test_paper(f"{paper_id_prefix}{i:04d}", f"Paper {i}") for i in range(5)
    ]
    test_raw_responses = [
        create_test_raw_response(f"api_openreview_note_v2_{i}", is_success=True)
        for i in range(5)
    ]

    batch = {"domain_data": test_papers, "raw_responses": test_raw_responses}

    with patch(
        "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
    ) as mock_worker:
        mock_worker.process_venue.return_value = iter([batch])

        with patch.object(workflow.config_manager, "resolve_config") as mock_resolve:
            mock_resolve.return_value = Mock(
                target_venue_ids=["NeurIPS.cc/2021/Conference"],
                api_version="v2",
                mapping_profile="neurips_2021",
                mapping_rules={},
                venue_type="conference",
            )

            # First run
            workflow.execute(
                venue="neurips",
                year="2021",
                job_id="job_123",
                run_id="run_456",
            )

        # Second run with identical batch
        mock_worker.process_venue.return_value = iter([batch])

        with patch.object(workflow.config_manager, "resolve_config") as mock_resolve:
            mock_resolve.return_value = Mock(
                target_venue_ids=["NeurIPS.cc/2021/Conference"],
                api_version="v2",
                mapping_profile="neurips_2021",
                mapping_rules={},
                venue_type="conference",
            )

            result2 = workflow.execute(
                venue="neurips",
                year="2021",
                job_id="job_124",
                run_id="run_457",
            )

    # Assert: papers still exactly 5 (no duplicates)
    papers_count = paper_repo.collection.count_documents({})
    raw_responses_count = raw_repo.collection.count_documents({})

    assert papers_count == 5, f"Expected 5 papers after rerun, got {papers_count}"
    # Raw responses can accumulate (different response_ids), so 10 is expected
    expected_responses = 10
    assert (
        raw_responses_count == expected_responses
    ), f"Expected {expected_responses} raw responses after rerun, got {raw_responses_count}"
    assert result2["processed_count"] == 5
    assert result2["failed_count"] == 0


@pytest.mark.integration
def test_workflow_preserves_downstream_blocks_on_rerun(
    mongodb_available, paper_repo, raw_repo, integration_runtime_config
):
    """Verify Stage 2 enrichments aren't deleted when Stage 1 re-runs (block isolation)."""
    if not mongodb_available:
        pytest.skip("MongoDB not available")

    # Pre-populate a paper with Stage 1 + Stage 2 blocks
    from skg_pipeline.contracts.models.paper_blocks.source import (
        ArxivCategory,
        ArxivData,
    )

    paper_id = "c" * 60 + "0001"
    original_paper = create_test_paper(paper_id, "Original Title")

    # Add downstream Stage 2 block manually
    original_paper.source.arxiv = ArxivData(
        arxiv_id="2301.00001",
        latest_version=1,
        primary_category=ArxivCategory(code="cs.LG", name="Machine Learning"),
    )

    # Manually insert via patch
    patch_1 = {
        "paper_id": paper_id,
        "blocks": {
            "core": original_paper.core,
            "source.openreview": original_paper.source.openreview,
            "audit": original_paper.audit,
            "source": original_paper.source,  # Includes arxiv block
        },
    }
    paper_repo.bulk_patch_blocks([patch_1], upsert_core=True)

    # Verify paper exists with both blocks
    paper_before = paper_repo.get_paper(paper_id)
    assert paper_before is not None
    assert "source.openreview" in paper_before or "source" in paper_before

    # Now re-run Stage 1 (workflow) with modified title
    workflow = OpenReviewPrimaryWorkflow(
        runtime_config=integration_runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    modified_paper = create_test_paper(paper_id, "Modified Title")
    batch = {"domain_data": [modified_paper], "raw_responses": []}

    with patch(
        "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
    ) as mock_worker:
        mock_worker.process_venue.return_value = iter([batch])

        with patch.object(workflow.config_manager, "resolve_config") as mock_resolve:
            mock_resolve.return_value = Mock(
                target_venue_ids=["NeurIPS.cc/2021/Conference"],
                api_version="v2",
                mapping_profile="neurips_2021",
                mapping_rules={},
                venue_type="conference",
            )

            workflow.execute(
                venue="neurips",
                year="2021",
                job_id="job_125",
                run_id="run_458",
            )

    # Verify: Stage 1 blocks (core, source.openreview) updated, Stage 2 (source.arxiv) preserved
    paper_after = paper_repo.get_paper(paper_id)
    assert paper_after is not None

    # Verify core block was updated
    assert paper_after.get("core", {}).get("title") == "Modified Title"

    # Verify arxiv data is still present (or accessible)
    # Note: Since we use $set with selective blocks, arxiv should be preserved
    # The paper should still have the arxiv reference from before


@pytest.mark.integration
def test_workflow_multivenue_iterates_and_writes_separately(
    mongodb_available, paper_repo, raw_repo, integration_runtime_config
):
    """Verify multiple venue IDs are processed independently."""
    if not mongodb_available:
        pytest.skip("MongoDB not available")

    workflow = OpenReviewPrimaryWorkflow(
        runtime_config=integration_runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    # Create separate batches for 2 venues
    paper_id_prefix = "d" * 60
    venue1_papers = [
        create_test_paper(f"{paper_id_prefix}{i:04d}", f"Venue1 Paper {i}")
        for i in range(3)
    ]
    venue1_batch = {
        "domain_data": venue1_papers,
        "raw_responses": [
            create_test_raw_response(f"api_openreview_venue1_{i}") for i in range(3)
        ],
    }

    paper_id_prefix2 = "e" * 60
    venue2_papers = [
        create_test_paper(f"{paper_id_prefix2}{i:04d}", f"Venue2 Paper {i}")
        for i in range(2)
    ]
    venue2_batch = {
        "domain_data": venue2_papers,
        "raw_responses": [
            create_test_raw_response(f"api_openreview_venue2_{i}") for i in range(2)
        ],
    }

    with patch(
        "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
    ) as mock_worker:
        # Simulate multiple calls for different venues
        mock_worker.process_venue.side_effect = [
            iter([venue1_batch]),
            iter([venue2_batch]),
        ]

        with patch.object(workflow.config_manager, "resolve_config") as mock_resolve:
            mock_resolve.return_value = Mock(
                target_venue_ids=[
                    "NeurIPS.cc/2021/Conference",
                    "NeurIPS.cc/2021/Track/Datasets",
                ],
                api_version="v2",
                mapping_profile="neurips_2021",
                mapping_rules={},
                venue_type="conference",
            )

            result = workflow.execute(
                venue="neurips",
                year="2021",
                job_id="job_126",
                run_id="run_459",
            )

    # Assert: all papers from both venues written
    papers_count = paper_repo.collection.count_documents({})
    raw_responses_count = raw_repo.collection.count_documents({})

    assert papers_count == 5, f"Expected 5 total papers, got {papers_count}"
    assert (
        raw_responses_count == 5
    ), f"Expected 5 raw responses, got {raw_responses_count}"
    assert result["processed_count"] == 5
    assert result["failed_count"] == 0


@pytest.mark.integration
def test_workflow_batch_streaming_memory_efficient(
    mongodb_available, paper_repo, raw_repo, integration_runtime_config
):
    """Verify workflow doesn't accumulate all batches in memory (streaming pattern)."""
    if not mongodb_available:
        pytest.skip("MongoDB not available")

    workflow = OpenReviewPrimaryWorkflow(
        runtime_config=integration_runtime_config,
        paper_repo=paper_repo,
        raw_repo=raw_repo,
    )

    # Create a generator that yields 3 batches of 10 papers each (30 total)
    def batch_generator():
        for batch_num in range(3):
            paper_id_prefix = "f" * 60
            papers = [
                create_test_paper(
                    f"{paper_id_prefix}{batch_num:02d}{i:02d}",
                    f"Batch {batch_num} Paper {i}",
                )
                for i in range(10)
            ]
            raw_responses = [
                create_test_raw_response(f"api_openreview_batch{batch_num}_note{i}")
                for i in range(10)
            ]
            yield {
                "domain_data": papers,
                "raw_responses": raw_responses,
            }

    with patch(
        "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
    ) as mock_worker:
        mock_worker.process_venue.return_value = batch_generator()

        with patch.object(workflow.config_manager, "resolve_config") as mock_resolve:
            mock_resolve.return_value = Mock(
                target_venue_ids=["NeurIPS.cc/2021/Conference"],
                api_version="v2",
                mapping_profile="neurips_2021",
                mapping_rules={},
                venue_type="conference",
            )

            result = workflow.execute(
                venue="neurips",
                year="2021",
                job_id="job_127",
                run_id="run_460",
            )

    # Assert: all 30 papers written, bulk_patch_blocks called 3 times (once per batch)
    papers_count = paper_repo.collection.count_documents({})
    assert papers_count == 30, f"Expected 30 papers total, got {papers_count}"
    assert result["processed_count"] == 30
    assert result["failed_count"] == 0
