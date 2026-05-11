"""Worker entry point for CSO enrichment micro-batching."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timezone
from hashlib import sha256
from itertools import islice
from typing import Any

from skg_pipeline.contracts.models.raw_response_doc import RawResponseDocument
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.modules.stage2_secondary.cso_enrichment.classifier_client import (
    classify_paper,
    init_worker_model,
)
from skg_pipeline.modules.stage2_secondary.cso_enrichment.mapper import map_cso_output

logger = get_logger(__name__)


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _extract_request_payload(paper: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "title": _as_text(paper.get("core_title") or paper.get("title")),
        "abstract": _as_text(paper.get("core_abstract") or paper.get("abstract")),
        "keywords": paper.get("core_keywords", paper.get("keywords")),
    }


def _iter_batches(
    items: Iterable[Mapping[str, Any]],
    batch_size: int,
) -> Iterator[list[Mapping[str, Any]]]:
    iterator = iter(items)
    while True:
        batch = list(islice(iterator, batch_size))
        if not batch:
            return
        yield batch


def process_batch(
    projected_papers: Iterable[Mapping[str, Any]],
    *,
    job_id: str | None,
    run_id: str,
    config: Mapping[str, Any] | None = None,
    batch_size: int = 100,
    limit: int | None = None,
    workers: int = 4,
    offset: int = 0,
) -> Iterator[dict[str, Any]]:
    """Process projected papers and yield patch-ready micro-batches."""
    resolved_config = config or {}

    if batch_size == 100:
        batch_size = int(resolved_config.get("batch_size", 100))
    if batch_size <= 0:
        batch_size = 1

    if workers == 4:
        workers = int(resolved_config.get("workers", 4))
    if workers <= 0:
        workers = 1

    if limit is None:
        config_limit = resolved_config.get("limit")
        limit_value = None if config_limit is None else max(0, int(config_limit))
    else:
        limit_value = max(0, int(limit))

    processed_count = 0
    failed_count = 0
    with scoped_log_context(
        pipeline_run_id=run_id,
        job_id=job_id,
        stage="stage2_secondary",
        module_name="cso_enrichment",
    ):
        logger.info(
            "CSO enrichment worker started.",
            extra=build_event_extra(
                event="stage2_cso_enrichment_worker_started",
                status="started",
                batch_size=batch_size,
                workers=workers,
                limit=limit_value,
                offset=offset,
            ),
        )
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=init_worker_model,
        ) as executor:
            for batch in _iter_batches(projected_papers, batch_size=batch_size):
                if limit_value is not None and processed_count >= limit_value:
                    break

                selected_batch: list[Mapping[str, Any]] = []
                classifier_inputs: list[dict[str, Any]] = []
                for paper in batch:
                    if limit_value is not None and processed_count >= limit_value:
                        break
                    selected_batch.append(paper)
                    classifier_inputs.append(_extract_request_payload(paper))
                    processed_count += 1

                if not selected_batch:
                    continue

                futures = [
                    executor.submit(classify_paper, classifier_input)
                    for classifier_input in classifier_inputs
                ]

                domain_data: list[dict[str, Any]] = []
                raw_responses: list[RawResponseDocument] = []
                errors: list[dict[str, Any]] = []
                batch_failed_count = 0

                for local_index, (paper, request_payload, future) in enumerate(
                    zip(
                        selected_batch,
                        classifier_inputs,
                        futures,
                    ),
                    start=1,
                ):
                    paper_id = _as_text(paper.get("paper_id"))
                    inherited_job_id = _as_text(paper.get("audit_job_id"))
                    effective_job_id = _as_text(job_id) or inherited_job_id or "global"
                    paper_hash8 = sha256(paper_id.encode("utf-8")).hexdigest()[:8]
                    response_id = (
                        f"local_model_cso_enrichment_{effective_job_id}_{paper_hash8}"
                    )
                    current_index = offset + (processed_count - len(selected_batch)) + local_index

                    # --- Phase 1: Classification (future.result()) ---
                    try:
                        raw_output = future.result()
                    except BrokenProcessPool:
                        # Fail-fast: flush partial batch and re-raise
                        if domain_data or raw_responses or errors:
                            yield {
                                "domain_data": domain_data,
                                "raw_responses": raw_responses,
                                "errors": errors,
                            }
                        raise
                    except MemoryError as exc:
                        batch_failed_count += 1
                        failed_count += 1
                        errors.append({
                            "paper_id": paper_id,
                            "error": exc,
                            "error_code": "CSO_MEMORY_ERROR",
                        })
                        raw_responses.append(
                            RawResponseDocument(
                                response_id=response_id,
                                job_id=effective_job_id,
                                run_id=run_id,
                                source_type="local_model",
                                source_name="cso_enrichment",
                                request_payload=request_payload,
                                response_payload=None,
                                is_success=False,
                                http_status_code=None,
                                error_details=str(exc),
                            )
                        )
                        logger.error(
                            "CSO enrichment failed: out of memory.",
                            extra=build_event_extra(
                                event="stage2_cso_enrichment_record_failed",
                                status="failed",
                                paper_id=paper_id,
                                response_id=response_id,
                                current_index=current_index,
                                total_count=limit_value,
                                error_class=exc.__class__.__name__,
                                error_message=str(exc),
                                error_code="CSO_MEMORY_ERROR",
                            ),
                            exc_info=True,
                        )
                        continue
                    except Exception as exc:  # pragma: no cover - classifier runtime failure
                        batch_failed_count += 1
                        failed_count += 1
                        errors.append({
                            "paper_id": paper_id,
                            "error": exc,
                            "error_code": "CSO_CLASSIFIER_ERROR",
                        })
                        raw_responses.append(
                            RawResponseDocument(
                                response_id=response_id,
                                job_id=effective_job_id,
                                run_id=run_id,
                                source_type="local_model",
                                source_name="cso_enrichment",
                                request_payload=request_payload,
                                response_payload=None,
                                is_success=False,
                                http_status_code=None,
                                error_details=str(exc),
                            )
                        )
                        logger.error(
                            "CSO classification failed for paper.",
                            extra=build_event_extra(
                                event="stage2_cso_enrichment_record_failed",
                                status="failed",
                                paper_id=paper_id,
                                response_id=response_id,
                                current_index=current_index,
                                total_count=limit_value,
                                error_class=exc.__class__.__name__,
                                error_message=str(exc),
                                error_code="CSO_CLASSIFIER_ERROR",
                            ),
                            exc_info=True,
                        )
                        continue

                    # --- Phase 2: Mapping (map_cso_output) ---
                    try:
                        topics = map_cso_output(raw_output)
                    except Exception as exc:  # pragma: no cover - mapper failure
                        batch_failed_count += 1
                        failed_count += 1
                        errors.append({
                            "paper_id": paper_id,
                            "error": exc,
                            "error_code": "CSO_MAPPER_ERROR",
                        })
                        raw_responses.append(
                            RawResponseDocument(
                                response_id=response_id,
                                job_id=effective_job_id,
                                run_id=run_id,
                                source_type="local_model",
                                source_name="cso_enrichment",
                                request_payload=request_payload,
                                response_payload=raw_output,
                                is_success=False,
                                http_status_code=None,
                                error_details=str(exc),
                            )
                        )
                        logger.error(
                            "CSO topic mapping failed.",
                            extra=build_event_extra(
                                event="stage2_cso_enrichment_record_failed",
                                status="failed",
                                paper_id=paper_id,
                                response_id=response_id,
                                current_index=current_index,
                                total_count=limit_value,
                                error_class=exc.__class__.__name__,
                                error_message=str(exc),
                                error_code="CSO_MAPPER_ERROR",
                            ),
                            exc_info=True,
                        )
                        continue

                    # --- Phase 3: Data assembly (RawResponseDocument + domain_data) ---
                    try:
                        raw_responses.append(
                            RawResponseDocument(
                                response_id=response_id,
                                job_id=effective_job_id,
                                run_id=run_id,
                                source_type="local_model",
                                source_name="cso_enrichment",
                                request_payload=request_payload,
                                response_payload=raw_output,
                                is_success=True,
                                http_status_code=None,
                                error_details=None,
                            )
                        )

                        domain_data.append(
                            {
                                "paper_id": paper_id,
                                "blocks": {
                                    "semantics": {
                                        "cso_topics": [topic.model_dump() for topic in topics],
                                        "raw_references": {
                                            "cso_enrichment": response_id,
                                        },
                                    },
                                    "audit": {
                                        "last_updated_at": datetime.now(timezone.utc),
                                        "last_updated_by_run_id": run_id,
                                    },
                                },
                            }
                        )
                        logger.debug(
                            "CSO record classified.",
                            extra=build_event_extra(
                                event="stage2_cso_enrichment_record_classified",
                                status="completed",
                                paper_id=paper_id,
                                response_id=response_id,
                                current_index=current_index,
                                total_count=limit_value,
                            ),
                        )
                    except Exception as exc:  # pragma: no cover - data assembly failure
                        batch_failed_count += 1
                        failed_count += 1
                        errors.append({
                            "paper_id": paper_id,
                            "error": exc,
                            "error_code": "CSO_RAW_RESPONSE_ERROR",
                        })
                        logger.error(
                            "CSO data assembly failed for paper.",
                            extra=build_event_extra(
                                event="stage2_cso_enrichment_record_failed",
                                status="failed",
                                paper_id=paper_id,
                                response_id=response_id,
                                current_index=current_index,
                                total_count=limit_value,
                                error_class=exc.__class__.__name__,
                                error_message=str(exc),
                                error_code="CSO_RAW_RESPONSE_ERROR",
                            ),
                            exc_info=True,
                        )
                        continue

                if domain_data or raw_responses or errors:
                    logger.info(
                        "CSO worker yielded micro-batch.",
                        extra=build_event_extra(
                            event="stage2_cso_enrichment_batch_yielded",
                            status="completed",
                            processed_count=processed_count,
                            failed_count=failed_count,
                            error_count=failed_count,
                            domain_data_count=len(domain_data),
                            raw_response_count=len(raw_responses),
                            errors_count=len(errors),
                            batch_failed_count=batch_failed_count,
                            current_index=offset + processed_count,
                            total_count=limit_value,
                        ),
                    )
                    yield {
                        "domain_data": domain_data,
                        "raw_responses": raw_responses,
                        "errors": errors,
                    }
        logger.info(
            "CSO enrichment worker completed.",
            extra=build_event_extra(
                event="stage2_cso_enrichment_worker_completed",
                status="completed",
                processed_count=processed_count,
                failed_count=failed_count,
                error_count=failed_count,
                current_index=offset + processed_count,
                total_count=limit_value,
            ),
        )
