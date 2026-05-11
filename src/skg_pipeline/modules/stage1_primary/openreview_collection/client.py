import time
from typing import Any, Dict, Iterator

import openreview
from requests.exceptions import RequestException, Timeout

from skg_pipeline.config.models import APIRateLimitConfig, APIRetryConfig
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)

logger = get_logger(__name__)


class OpenReviewClient:
    def __init__(
        self,
        api_version: str,
        fetch_forum_notes: bool = False,
        username: str | None = None,
        password: str | None = None,
        timeout_seconds: float = 3.0,
        retry_config: APIRetryConfig | None = None,
        rate_limit_config: APIRateLimitConfig | None = None,
    ):
        self.api_version = api_version
        self.fetch_forum_notes = fetch_forum_notes
        self._timeout_seconds = timeout_seconds

        # Use provided config or defaults
        self._retry_config = retry_config or APIRetryConfig()
        self._rate_limit_config = rate_limit_config or APIRateLimitConfig()

        kwargs = {}
        if username and password:
            kwargs["username"] = username
            kwargs["password"] = password

        if api_version == "v2":
            self.client = openreview.api.OpenReviewClient(
                baseurl="https://api2.openreview.net", **kwargs
            )
        else:
            self.client = openreview.Client(
                baseurl="https://api.openreview.net", **kwargs
            )

        # Initialize rate limiter
        self._rate_limit_delay = self._calculate_rate_limit_delay()

    def _calculate_rate_limit_delay(self) -> float:
        """Calculate delay between requests based on rate limit config.

        Token bucket mode: requests_per_minute → delay = 60 / requests_per_minute
        Fixed delay mode: delay_seconds is used directly
        None mode: no delay
        """
        if self._rate_limit_config.mode == "none":
            return 0.0

        if self._rate_limit_config.mode == "fixed_delay":
            return self._rate_limit_config.delay_seconds

        if self._rate_limit_config.mode == "token_bucket":
            if self._rate_limit_config.requests_per_minute:
                return 60.0 / self._rate_limit_config.requests_per_minute
            return 0.0

        return 0.0

    def _get_notes_with_retry(self, **kwargs) -> Any:
        max_retries = self._retry_config.max_retries
        initial_delay = self._retry_config.initial_delay_seconds
        backoff_factor = self._retry_config.backoff_factor

        for attempt in range(max_retries + 1):
            try:
                return self.client.get_notes(**kwargs)
            except (Timeout, RequestException) as exc:
                if attempt == max_retries:
                    logger.error(
                        "OpenReview get_notes retries exhausted.",
                        extra=build_event_extra(
                            event="stage1_openreview_retry_exhausted",
                            status="failed",
                            operation="get_notes",
                            attempt=attempt + 1,
                            max_retries=max_retries,
                            error_class=exc.__class__.__name__,
                            error_message=str(exc),
                        ),
                    )
                    raise
                # Exponential backoff
                delay = initial_delay * (backoff_factor**attempt)
                logger.warning(
                    "OpenReview get_notes retry scheduled.",
                    extra=build_event_extra(
                        event="stage1_openreview_retrying",
                        status="retrying",
                        operation="get_notes",
                        attempt=attempt + 1,
                        max_retries=max_retries,
                        delay_seconds=delay,
                        error_class=exc.__class__.__name__,
                        error_message=str(exc),
                    ),
                )
                time.sleep(delay)

    def _get_all_notes_with_retry(self, **kwargs) -> Any:
        max_retries = self._retry_config.max_retries
        initial_delay = self._retry_config.initial_delay_seconds
        backoff_factor = self._retry_config.backoff_factor

        for attempt in range(max_retries + 1):
            try:
                if self.api_version == "v2":
                    return self.client.get_all_notes(**kwargs)
                else:
                    # get_all_notes works for v1
                    return self.client.get_all_notes(**kwargs)
            except (Timeout, RequestException) as exc:
                if attempt == max_retries:
                    logger.error(
                        "OpenReview get_all_notes retries exhausted.",
                        extra=build_event_extra(
                            event="stage1_openreview_retry_exhausted",
                            status="failed",
                            operation="get_all_notes",
                            attempt=attempt + 1,
                            max_retries=max_retries,
                            error_class=exc.__class__.__name__,
                            error_message=str(exc),
                        ),
                    )
                    raise
                # Exponential backoff
                delay = initial_delay * (backoff_factor**attempt)
                logger.warning(
                    "OpenReview get_all_notes retry scheduled.",
                    extra=build_event_extra(
                        event="stage1_openreview_retrying",
                        status="retrying",
                        operation="get_all_notes",
                        attempt=attempt + 1,
                        max_retries=max_retries,
                        delay_seconds=delay,
                        error_class=exc.__class__.__name__,
                        error_message=str(exc),
                    ),
                )
                time.sleep(delay)

    def fetch_venue_notes(
        self, venue_id: str, limit: int | None = None
    ) -> Iterator[Dict[str, Any]]:
        """Fetch all notes for a venue with optional limit.

        Args:
            venue_id: The OpenReview venue ID (e.g., 'NeurIPS.cc/2021/Conference')
            limit: Optional maximum number of notes to fetch. If None (default), fetch all notes.
                   Useful for rapid testing with smaller datasets.

        Yields:
            Note dictionaries
        """
        offset = 0
        page_limit = 1000  # API page size for pagination
        total_yielded = 0  # Track how many items we've yielded

        while True:
            with scoped_log_context(
                stage="stage1_primary",
                module_name="openreview_collection",
                venue_id=venue_id,
                operation="fetch_venue_notes",
            ):
                # fetch notes for venue
                logger.info(
                    "OpenReview page fetch started.",
                    extra=build_event_extra(
                        event="stage1_openreview_fetch_page_started",
                        status="started",
                        offset=offset,
                        page_limit=page_limit,
                        limit=limit,
                    ),
                )
                notes = self._get_notes_with_retry(
                    content={"venueid": venue_id}, limit=page_limit, offset=offset
                )
                if hasattr(notes, "notes"):  # Handle v2 response structure if any
                    notes = notes.notes

                notes_count = len(notes) if notes else 0
                logger.info(
                    "OpenReview page fetch completed.",
                    extra=build_event_extra(
                        event="stage1_openreview_fetch_page_completed",
                        status="completed",
                        offset=offset,
                        page_limit=page_limit,
                        note_count=notes_count,
                    ),
                )

                if not notes:
                    break

                for note in notes:
                    note_dict = (
                        note.to_json() if hasattr(note, "to_json") else note.to_dict()
                    )

                    if self.fetch_forum_notes:
                        forum_id = note_dict.get("id") or note_dict.get("forum")
                        if forum_id:
                            replies = self._get_all_notes_with_retry(forum=forum_id)
                            note_dict["_forum_notes"] = [
                                (
                                    reply.to_json()
                                    if hasattr(reply, "to_json")
                                    else reply.to_dict()
                                )
                                for reply in replies
                            ]
                            logger.info(
                                "OpenReview forum notes fetched.",
                                extra=build_event_extra(
                                    event="stage1_openreview_forum_fetch_completed",
                                    status="completed",
                                    forum_id=forum_id,
                                    forum_note_count=len(note_dict["_forum_notes"]),
                                ),
                            )
                            # Apply rate limit after forum notes fetch
                            if self._rate_limit_delay > 0:
                                time.sleep(self._rate_limit_delay)

                    yield note_dict
                    total_yielded += 1

                    # If user specified a limit and we've reached it, stop early
                    if limit is not None and total_yielded >= limit:
                        return

                # Apply rate limit after each batch of list notes
                if self._rate_limit_delay > 0:
                    time.sleep(self._rate_limit_delay)

                if len(notes) < page_limit:
                    break
                offset += page_limit
