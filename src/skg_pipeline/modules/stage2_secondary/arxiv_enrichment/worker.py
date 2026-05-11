"""Worker entry point for arXiv enrichment micro-batching."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, Mapping

import pydantic

from skg_pipeline.config.models import APIRateLimitConfig, APIRetryConfig
from skg_pipeline.contracts.models.raw_response_doc import RawResponseDocument
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.modules.stage2_secondary.arxiv_enrichment.client import (
    ArXivClient,
    ArxivRateLimitExceededError,
)
from skg_pipeline.modules.stage2_secondary.arxiv_enrichment.mapper import ArXivMapper
from skg_pipeline.modules.stage2_secondary.arxiv_enrichment.matcher import ArXivMatcher

logger = get_logger(__name__)


def _extract_source_fields(paper: Mapping[str, Any]) -> tuple[str, str, list[Any]]:
    paper_id = str(paper.get("paper_id") or "")
    source_title = str(paper.get("core_title") or paper.get("title") or "")
    source_authors = paper.get("core_authors")
    if source_authors is None:
        source_authors = paper.get("authors")
    if not isinstance(source_authors, list):
        source_authors = []
    return paper_id, source_title, source_authors


def process_batch(
    projected_papers: Iterable[Mapping[str, Any]],
    *,
    job_id: str | None,
    run_id: str,
    config: Mapping[str, Any] | None = None,
    retry_config: APIRetryConfig | None = None,
    rate_limit_config: APIRateLimitConfig | None = None,
    matching_config: Mapping[str, Any] | None = None,
    batch_size: int = 100,
    limit: int | None = None,
    offset: int = 0,
) -> Iterator[Dict[str, Any]]:
    """Process projected papers and yield patch-ready micro-batches.

    Yields:
        {
            "domain_data": list[{"paper_id": str, "blocks": {"source": ..., "audit": ...}}],
            "raw_responses": list[RawResponseDocument],
        }
    """
    resolved_config: Mapping[str, Any] = config or {}
    resolved_retry = retry_config or APIRetryConfig()
    resolved_rate_limit = rate_limit_config or APIRateLimitConfig()

    client = ArXivClient(
        retry_config=resolved_retry,
        rate_limit_config=resolved_rate_limit,
    )
    matcher = ArXivMatcher(client=client)
    mapper = ArXivMapper()

    if batch_size == 100:
        batch_size = int(resolved_config.get("batch_size", 100))
    if batch_size <= 0:
        batch_size = 1

    if limit is None:
        config_limit = resolved_config.get("limit")
        limit_value = None if config_limit is None else max(0, int(config_limit))
    else:
        limit_value = max(0, int(limit))

    resolved_matching = matching_config
    if resolved_matching is None:
        config_matching = resolved_config.get("matching")
        if isinstance(config_matching, Mapping):
            resolved_matching = config_matching

    domain_buffer: list[Dict[str, Any]] = []
    raw_buffer: list[RawResponseDocument] = []
    errors: list[dict] = []
    processed_count = 0
    with scoped_log_context(
        pipeline_run_id=run_id,
        job_id=job_id,
        stage="stage2_secondary",
        module_name="arxiv_enrichment",
    ):
        logger.info(
            "ArXiv enrichment worker started.",
            extra=build_event_extra(
                event="stage2_arxiv_enrichment_worker_started",
                status="started",
                batch_size=batch_size,
                limit=limit_value,
                offset=offset,
            ),
        )
        for paper in projected_papers:
            if limit_value is not None and processed_count >= limit_value:
                break

            paper_id, source_title, source_authors = _extract_source_fields(paper)
            inherited_job_id = str(paper.get("audit_job_id") or "")
            source_raw_references = paper.get("source_raw_references")
            if not isinstance(source_raw_references, Mapping):
                source_raw_references = {}
            effective_job_id = str(job_id or inherited_job_id or "global")
            response_id = f"api_arxiv_{effective_job_id}_{paper_id}"
            request_payload = {
                "title": source_title,
                "authors": source_authors,
            }

            matcher_input = {
                "paper_id": paper_id,
                "core_title": source_title,
                "core_authors": source_authors,
            }

            try:
                logger.debug(
                    "ArXiv match attempt started.",
                    extra=build_event_extra(
                        event="stage2_arxiv_enrichment_match_attempted",
                        status="started",
                        paper_id=paper_id,
                        current_index=offset + processed_count + 1,
                    ),
                )
                match_result = matcher.match(
                    source_record=matcher_input,
                    config=resolved_matching,
                )

                # Check for interrupt-triggering exceptions from matcher
                match_status = match_result.get("match_status")
                if match_status == "ERROR":
                    scores = match_result.get("scores") or {}
                    exc = scores.get("_exception")
                    if exc is not None and isinstance(exc, ArxivRateLimitExceededError):
                        raise exc  # Re-raise to trigger worker's interrupt handler
                    # Route non-rate-limit matcher errors to errors[] for workflow classification
                    errors.append({
                        "paper_id": paper_id,
                        "error": exc or Exception(scores.get("error", "Unknown matcher error")),
                        "error_code": "MATCHER_ERROR",
                        "match_status": "ERROR",
                    })
                    continue  # Skip mapper, paper goes to errors for workflow classification

                try:
                    mapped_blocks = mapper.map_record(
                        match_result=match_result,
                        job_id=effective_job_id,
                        run_id=run_id,
                        paper_id=paper_id,
                        existing_raw_references=source_raw_references,
                    )
                except pydantic.ValidationError as e:
                    errors.append({
                        "paper_id": paper_id,
                        "error": e,
                        "error_code": "MAPPER_VALIDATION",
                    })
                    continue

                # Strip _exception before RawResponseDocument persistence
                match_result_for_persistence = dict(match_result)
                if isinstance(match_result_for_persistence.get("scores"), dict):
                    match_result_for_persistence["scores"] = {
                        k: v for k, v in match_result_for_persistence["scores"].items()
                        if k != "_exception"
                    }

                try:
                    raw_doc = RawResponseDocument(
                        response_id=response_id,
                        job_id=effective_job_id,
                        run_id=run_id,
                        source_type="api",
                        source_name="arxiv",
                        request_payload=request_payload,
                        response_payload={"match_result": match_result_for_persistence},
                        is_success=True,
                        http_status_code=None,
                        error_details=None,
                    )
                except pydantic.ValidationError as e:
                    errors.append({
                        "paper_id": paper_id,
                        "error": e,
                        "error_code": "RAW_RESPONSE_VALIDATION",
                    })
                    continue

                domain_buffer.append(
                    {
                        "paper_id": paper_id,
                        "blocks": {
                            "source": mapped_blocks["source"],
                            "audit": mapped_blocks["audit"],
                        },
                    }
                )
                raw_buffer.append(raw_doc)
                logger.debug(
                    "ArXiv record mapped.",
                    extra=build_event_extra(
                        event="stage2_arxiv_enrichment_record_mapped",
                        status="completed",
                        paper_id=paper_id,
                        match_status=match_result.get("match_status"),
                        current_index=offset + processed_count + 1,
                    ),
                )
            except (ArxivRateLimitExceededError, KeyboardInterrupt) as exc:
                pending_count = len(raw_buffer)
                logger.warning(
                    "ArXiv enrichment worker interrupted gracefully.",
                    extra=build_event_extra(
                        event="stage2_arxiv_enrichment_worker_interrupted",
                        status="failed",
                        pending_count=pending_count,
                        processed_count=processed_count,
                        error_class=exc.__class__.__name__,
                        error_message=str(exc),
                    ),
                )
                if domain_buffer or raw_buffer:
                    yield {
                        "domain_data": domain_buffer,
                        "raw_responses": raw_buffer,
                        "errors": errors,
                        "interrupted": True,
                    }
                return

            processed_count += 1

            if len(domain_buffer) >= batch_size:
                logger.info(
                    "ArXiv worker yielded micro-batch.",
                    extra=build_event_extra(
                        event="stage2_arxiv_enrichment_batch_yielded",
                        status="completed",
                        processed_count=processed_count,
                        domain_data_count=len(domain_buffer),
                        raw_response_count=len(raw_buffer),
                        current_index=offset + processed_count,
                    ),
                )
                yield {"domain_data": domain_buffer, "raw_responses": raw_buffer, "errors": errors}
                domain_buffer = []
                raw_buffer = []
                errors = []

        if domain_buffer or raw_buffer:
            logger.info(
                "ArXiv worker yielded final micro-batch.",
                extra=build_event_extra(
                    event="stage2_arxiv_enrichment_batch_yielded",
                    status="completed",
                    processed_count=processed_count,
                    domain_data_count=len(domain_buffer),
                    raw_response_count=len(raw_buffer),
                    current_index=offset + processed_count,
                    is_final_batch=True,
                ),
            )
            yield {"domain_data": domain_buffer, "raw_responses": raw_buffer, "errors": errors}
        logger.info(
            "ArXiv enrichment worker completed.",
            extra=build_event_extra(
                event="stage2_arxiv_enrichment_worker_completed",
                status="completed",
                processed_count=processed_count,
            ),
        )
