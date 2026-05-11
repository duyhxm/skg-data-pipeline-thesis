from typing import Any, Dict, Iterator

from pydantic import ValidationError

from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.contracts.models.raw_response_doc import RawResponseDocument
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.modules.stage1_primary.openreview_collection.client import (
    OpenReviewClient,
)
from skg_pipeline.modules.stage1_primary.openreview_collection.mapper import (
    OpenReviewMapper,
)

logger = get_logger(__name__)


def process_venue(
    venue_id: str,
    api_version: str,
    fetch_forum_notes: bool,
    mapping_rules: Dict[str, Any],
    venue_context: Dict[str, Any],
    job_id: str,
    run_id: str,
    api_username: str = None,
    api_password: str = None,
    batch_size: int = 200,
    runtime_config: RuntimeConfig | None = None,
    limit: int | None = None,
) -> Iterator[Dict[str, Any]]:
    """
    Worker function to process all notes for a given venue.

    Args:
        venue_id: The OpenReview venue ID (e.g., 'NeurIPS.cc/2021/Conference')
        api_version: 'v1' or 'v2' depending on the venue URL
        fetch_forum_notes: If True, child notes (decisions, reviews) will be fetched and appended
        mapping_rules: Venue-specific JSONPath/JMESPath mapping rules
        venue_context: Common attributes applied to all records in the venue (e.g. year, type)
        job_id: Job tracking ID
        run_id: Run tracking ID
        batch_size: Number of records to yield per batch
        runtime_config: Runtime configuration object (optional, for API policy resolution)
        limit: Optional maximum number of notes to fetch. If None (default), fetch all notes.
               Useful for rapid testing with smaller datasets.

    Yields:
        A dictionary containing:
        {
            "domain_data": List[PaperDocument],
            "raw_responses": List[RawResponseDocument]
        }
    """

    with scoped_log_context(
        stage="stage1_primary",
        module_name="openreview_collection",
        venue_id=venue_id,
        api_version=api_version,
        job_id=job_id,
        pipeline_run_id=run_id,
    ):
        # Resolve API policy for OpenReview service (with operation override for list_notes)
        client_kwargs = {
            "api_version": api_version,
            "fetch_forum_notes": fetch_forum_notes,
            "username": api_username,
            "password": api_password,
        }

        if runtime_config:
            api_policy = runtime_config.resolve_api_policy(
                service_name="openreview",
                operation_name="list_notes",  # Use list_notes operation override if available
            )
            client_kwargs.update(
                {
                    "timeout_seconds": api_policy.timeouts.connect_seconds,
                    "retry_config": api_policy.retry,
                    "rate_limit_config": api_policy.rate_limit,
                }
            )
            logger.info(
                "OpenReview API policy resolved.",
                extra=build_event_extra(
                    event="stage1_openreview_api_policy_resolved",
                    status="completed",
                    timeout_seconds=api_policy.timeouts.connect_seconds,
                    max_retries=api_policy.retry.max_retries,
                    requests_per_minute=api_policy.rate_limit.requests_per_minute,
                    rate_limit_mode=api_policy.rate_limit.mode,
                ),
            )

        client = OpenReviewClient(**client_kwargs)
        mapper = OpenReviewMapper(
            mapping_rules=mapping_rules,
            venue_context=venue_context,
            job_id=job_id,
            run_id=run_id,
        )

        domain_buffer = []
        raw_buffer = []
        mapped_success_count = 0
        mapped_failure_count = 0
        total_count = 0

        for raw_note_dict in client.fetch_venue_notes(venue_id, limit=limit):
            total_count += 1
            # Initial Raw Response State
            note_id = raw_note_dict.get("id", "unknown")
            # response_id format per phase-1 spec: {source_type}_{source_name}_{deterministic_key}
            # deterministic_key = openreview note ID from response (fully idempotent)
            # raw_doc starts as None; will be set inside the try block
            raw_doc = None

            try:
                # Step 1: Construct RawResponseDocument (nested try/except for isolation)
                # Previously outside try/except — moved inside to prevent worker crash on
                # malformed notes. F-01 fix: wrap in nested try/except.
                try:
                    raw_doc = RawResponseDocument(
                        response_id=f"api_openreview_{note_id}",
                        job_id=job_id,
                        run_id=run_id,
                        source_type="api",
                        source_name="openreview",
                        request_payload={"venue_id": venue_id, "note_id": note_id},
                        response_payload=raw_note_dict,
                        is_success=True,
                        error_details=None,
                    )
                except ValidationError as exc:
                    # RawResponseDocument construction failed — create fallback, skip mapping
                    raw_doc = RawResponseDocument(
                        response_id=f"api_openreview_unknown_{total_count}",
                        job_id=job_id,
                        run_id=run_id,
                        source_type="api",
                        source_name="openreview",
                        request_payload={"venue_id": venue_id, "note_id": "unknown"},
                        response_payload={"error": "RawResponseDocument construction failed"},
                        is_success=False,
                        error_details=f"RawResponseDocument construction failed: {exc}",
                    )
                    raw_buffer.append(raw_doc)
                    if len(raw_buffer) >= batch_size:
                        logger.info(
                            "OpenReview worker yielded a batch.",
                            extra=build_event_extra(
                                event="stage1_openreview_worker_batch_yielded",
                                status="completed",
                                batch_size=len(raw_buffer),
                                domain_data_count=len(domain_buffer),
                                raw_response_count=len(raw_buffer),
                                processed_count=total_count,
                            ),
                        )
                        yield {"domain_data": domain_buffer, "raw_responses": raw_buffer}
                        domain_buffer = []
                        raw_buffer = []
                    continue  # Skip mapping attempt, move to next note

                # Step 2: Map note to domain document
                paper_doc = mapper.map_record(raw_note_dict)
                domain_buffer.append(paper_doc)
                mapped_success_count += 1
            except ValidationError as exc:
                logger.warning(
                    "OpenReview note mapping failed due to schema validation.",
                    extra=build_event_extra(
                        event="stage1_openreview_note_mapping_failed",
                        status="failed",
                        note_id=note_id,
                        error_class=exc.__class__.__name__,
                        error_message=str(exc),
                    ),
                )
                raw_doc.is_success = False
                raw_doc.error_details = f"Pydantic Validation Error: {str(exc)}"
                mapped_failure_count += 1
            except Exception as exc:  # pragma: no cover - defensive branch
                logger.error(
                    "OpenReview note mapping failed due to unexpected error.",
                    extra=build_event_extra(
                        event="stage1_openreview_note_mapping_failed",
                        status="failed",
                        note_id=note_id,
                        error_class=exc.__class__.__name__,
                        error_message=str(exc),
                    ),
                )
                raw_doc.is_success = False
                raw_doc.error_details = f"Unexpected Error: {str(exc)}"
                mapped_failure_count += 1

            # Append raw_doc to buffer (reached in all code paths except the
            # RawResponseDocument fallback path, which uses `continue`)
            if raw_doc is not None:
                raw_buffer.append(raw_doc)

            if len(raw_buffer) >= batch_size:
                logger.info(
                    "OpenReview worker yielded a batch.",
                    extra=build_event_extra(
                        event="stage1_openreview_worker_batch_yielded",
                        status="completed",
                        batch_size=len(raw_buffer),
                        domain_data_count=len(domain_buffer),
                        raw_response_count=len(raw_buffer),
                        processed_count=total_count,
                    ),
                )
                yield {"domain_data": domain_buffer, "raw_responses": raw_buffer}
                domain_buffer = []
                raw_buffer = []

        if raw_buffer:
            logger.info(
                "OpenReview worker yielded final batch.",
                extra=build_event_extra(
                    event="stage1_openreview_worker_batch_yielded",
                    status="completed",
                    batch_size=len(raw_buffer),
                    domain_data_count=len(domain_buffer),
                    raw_response_count=len(raw_buffer),
                    processed_count=total_count,
                    is_final_batch=True,
                ),
            )
            yield {"domain_data": domain_buffer, "raw_responses": raw_buffer}

        logger.info(
            "OpenReview worker completed venue processing.",
            extra=build_event_extra(
                event="stage1_openreview_worker_completed",
                status="completed",
                processed_count=total_count,
                success_count=mapped_success_count,
                failed_count=mapped_failure_count,
            ),
        )
