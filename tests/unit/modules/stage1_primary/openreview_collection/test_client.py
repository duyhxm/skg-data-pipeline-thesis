from unittest.mock import MagicMock, patch

from requests.exceptions import Timeout

from skg_pipeline.modules.stage1_primary.openreview_collection.client import (
    OpenReviewClient,
)


def test_client_initialization():
    client = OpenReviewClient(api_version="v1", fetch_forum_notes=False)
    assert client.api_version == "v1"
    assert client.fetch_forum_notes is False

    client_v2 = OpenReviewClient(api_version="v2", fetch_forum_notes=True)
    assert client_v2.api_version == "v2"
    assert client_v2.fetch_forum_notes is True


@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.client.openreview.Client"
)
def test_get_notes_pagination(mock_openreview_client_cls):
    mock_client = MagicMock()
    mock_openreview_client_cls.return_value = mock_client

    # Mocking get_notes to yield a sequence of objects
    mock_note_1 = MagicMock()
    mock_note_1.to_json.return_value = {"id": "note1", "content": {}}
    mock_note_2 = MagicMock()
    mock_note_2.to_json.return_value = {"id": "note2", "content": {}}

    mock_client.get_notes.side_effect = [
        [mock_note_1, mock_note_2],
        [],
    ]  # second call returns empty indicating end of pagination

    client = OpenReviewClient(api_version="v1", fetch_forum_notes=False)
    notes = list(client.fetch_venue_notes("test_venue"))

    assert len(notes) == 2
    assert notes[0]["id"] == "note1"
    assert notes[1]["id"] == "note2"


@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.client.openreview.Client"
)
def test_client_network_error_retry(mock_openreview_client_cls):
    mock_client = MagicMock()
    mock_openreview_client_cls.return_value = mock_client

    # First call times out, second succeeds
    mock_note_1 = MagicMock()
    mock_note_1.to_json.return_value = {"id": "note1", "content": {}}
    mock_client.get_notes.side_effect = [
        Timeout("Connection timed out"),
        [mock_note_1],
        [],
    ]

    client = OpenReviewClient(api_version="v1", fetch_forum_notes=False)
    client._retry_config.max_retries = 1
    # Testing that it either retries seamlessly or raises correctly, depending on implementation.
    # Assuming standard implementation retries network errors implicitly
    notes = list(client.fetch_venue_notes("test_venue_retry"))

    assert len(notes) == 1
    assert notes[0]["id"] == "note1"
    assert mock_client.get_notes.call_count > 1


@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.client.openreview.Client"
)
@patch("skg_pipeline.modules.stage1_primary.openreview_collection.client.time.sleep")
def test_client_emits_retry_exhausted_event(
    _mock_sleep,
    mock_openreview_client_cls,
    caplog,
):
    mock_client = MagicMock()
    mock_openreview_client_cls.return_value = mock_client
    mock_client.get_notes.side_effect = Timeout("Connection timed out")

    client = OpenReviewClient(api_version="v1", fetch_forum_notes=False)
    client._retry_config.max_retries = 1

    raised = False
    try:
        list(client.fetch_venue_notes("test_venue_retry_exhausted"))
    except Timeout:
        raised = True

    assert raised is True
    retry_events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage1_openreview_retrying"
    ]
    exhausted_events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "stage1_openreview_retry_exhausted"
    ]
    assert len(retry_events) >= 1
    assert len(exhausted_events) == 1
    assert getattr(exhausted_events[0], "error_class", None) == "Timeout"


@patch(
    "skg_pipeline.modules.stage1_primary.openreview_collection.client.openreview.Client"
)
def test_rate_limit_delay_computation(mock_openreview_client_cls):
    """Verify token bucket rate limit delay = 60 / requests_per_minute."""
    mock_client = MagicMock()
    mock_openreview_client_cls.return_value = mock_client

    from skg_pipeline.config.models import APIRateLimitConfig, APIRetryConfig

    rate_limit_config_60 = APIRateLimitConfig(
        mode="token_bucket",
        requests_per_minute=60,
    )
    retry_config = APIRetryConfig(
        max_retries=3,
        initial_delay_seconds=1.0,
        backoff_factor=2.0,
    )

    client = OpenReviewClient(
        api_version="v1",
        fetch_forum_notes=False,
        username="test",
        password="test",
        timeout_seconds=30.0,
        retry_config=retry_config,
        rate_limit_config=rate_limit_config_60,
    )

    # With 60 requests/minute: delay = 60/60 = 1.0
    delay = client._calculate_rate_limit_delay()
    assert delay == 1.0

    # Test with a different rate: 30 requests/minute → delay = 60/30 = 2.0
    rate_limit_config_30 = APIRateLimitConfig(
        mode="token_bucket",
        requests_per_minute=30,
    )
    client_30 = OpenReviewClient(
        api_version="v1",
        fetch_forum_notes=False,
        username="test",
        password="test",
        timeout_seconds=30.0,
        retry_config=retry_config,
        rate_limit_config=rate_limit_config_30,
    )
    assert client_30._calculate_rate_limit_delay() == 2.0

    # Test fixed_delay mode returns delay_seconds directly
    rate_limit_config_fixed = APIRateLimitConfig(
        mode="fixed_delay",
        delay_seconds=2.5,
    )
    client_fixed = OpenReviewClient(
        api_version="v1",
        fetch_forum_notes=False,
        username="test",
        password="test",
        timeout_seconds=30.0,
        retry_config=retry_config,
        rate_limit_config=rate_limit_config_fixed,
    )
    assert client_fixed._calculate_rate_limit_delay() == 2.5

    # Test "none" mode returns 0.0
    rate_limit_config_none = APIRateLimitConfig(mode="none")
    client_none = OpenReviewClient(
        api_version="v1",
        fetch_forum_notes=False,
        username="test",
        password="test",
        timeout_seconds=30.0,
        retry_config=retry_config,
        rate_limit_config=rate_limit_config_none,
    )
    assert client_none._calculate_rate_limit_delay() == 0.0
