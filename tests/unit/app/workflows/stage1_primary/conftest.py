"""Unit test fixtures for stage1_primary workflows."""

from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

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
from skg_pipeline.modules.stage1_primary.openreview_collection.config_manager import (
    ResolvedOpenReviewConfig,
)


@pytest.fixture
def mock_runtime_config():
    """Mock RuntimeConfig with venue profile for track inference."""
    config = Mock()

    # Setup venue profile structure for _get_track_from_venue_id() method
    venue_profile = Mock()
    venue_profile.venue_ids_by_year_track = {
        "2021": {
            "conference": ["NeurIPS.cc/2021/Conference"],
            "datasets_and_benchmarks": [
                "NeurIPS.cc/2021/Track/Datasets_and_Benchmarks/Round1",
                "NeurIPS.cc/2021/Track/Datasets_and_Benchmarks/Round2",
            ],
        },
        "2022": {
            "conference": ["NeurIPS.cc/2022/Conference"],
            "datasets_and_benchmarks": [
                "NeurIPS.cc/2022/Track/Datasets_and_Benchmarks"
            ],
        },
        "2023": {
            "conference": ["NeurIPS.cc/2023/Conference"],
            "datasets_and_benchmarks": [
                "NeurIPS.cc/2023/Track/Datasets_and_Benchmarks"
            ],
        },
    }
    config.venues = {"neurips": venue_profile}
    return config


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
def resolved_config_fixture():
    """Sample resolved config for testing."""
    return ResolvedOpenReviewConfig(
        target_venue_ids=["NeurIPS.cc/2021/Conference"],
        api_version="v2",
        mapping_profile="neurips_2021",
        mapping_rules={"title": "$.content.title", "authors": "$.content.authors"},
        venue_type="conference",
        track="conference",
        api_username="test_user",
        api_password="test_pass",
    )


@pytest.fixture
def test_paper_document():
    """Create a test PaperDocument with all Stage 1 blocks populated."""
    return PaperDocument(
        paper_id="a" * 64,  # 64 hex chars
        primary_source="openreview",
        source_id="note_123",
        core=CoreMetadataBlock(
            title="Test Paper",
            authors=[AuthorReference(name="Author One", author_id=None)],
            author_count=1,
            abstract="Test abstract",
            publication_year=2021,
            venue=VenueInfo(
                name="NeurIPS", track="conference", venue_type="conference"
            ),
            primary_source="openreview",
        ),
        source=SourceDataBlock(
            openreview=OpenReviewData(
                openreview_id="NeurIPS.cc/2021/Conference/paper_1",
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


@pytest.fixture
def test_raw_response_success():
    """Create a successful RawResponseDocument."""
    return RawResponseDocument(
        response_id="api_openreview_note_123",
        job_id="job_123",
        run_id="run_456",
        source_type="api",
        source_name="openreview",
        request_payload={
            "venue_id": "NeurIPS.cc/2021/Conference",
            "note_id": "note_123",
        },
        response_payload={"id": "note_123", "content": {"title": "Test"}},
        is_success=True,
        http_status_code=200,
    )


@pytest.fixture
def test_raw_response_failure():
    """Create a failed RawResponseDocument."""
    return RawResponseDocument(
        response_id="api_openreview_note_failed",
        job_id="job_123",
        run_id="run_456",
        source_type="api",
        source_name="openreview",
        request_payload={
            "venue_id": "NeurIPS.cc/2021/Conference",
            "note_id": "note_failed",
        },
        response_payload=None,
        is_success=False,
        error_details="Validation Error: title is required",
    )
