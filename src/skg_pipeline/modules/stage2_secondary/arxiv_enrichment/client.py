"""ArXiv API client for stage2 enrichment."""

from __future__ import annotations

import re
import time
from datetime import datetime
from typing import Any, Dict, Iterator, List, Mapping, Optional

from skg_pipeline.config.models import APIRateLimitConfig, APIRetryConfig
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)

logger = get_logger(__name__)


class ArxivRateLimitExceededError(Exception):
    """Raised when arXiv 429 pause attempts exceed configured maximum."""


class ArXivClient:
    """Thin arXiv client wrapper with deterministic query strategies and retries."""

    def __init__(
        self,
        retry_config: APIRetryConfig | None = None,
        rate_limit_config: APIRateLimitConfig | None = None,
    ):
        self._retry_config = retry_config or APIRetryConfig()
        self._rate_limit_config = rate_limit_config or APIRateLimitConfig()
        
        # Calculate rate limit delay
        self._rate_limit_delay = 0.0
        if self._rate_limit_config.mode == "fixed_delay":
            self._rate_limit_delay = self._rate_limit_config.delay_seconds
        elif self._rate_limit_config.mode == "token_bucket" and self._rate_limit_config.requests_per_minute:
            self._rate_limit_delay = 60.0 / self._rate_limit_config.requests_per_minute

        self._client: Any | None = None

    @staticmethod
    def _clean_title(title: str) -> str:
        cleaned = re.sub(r"[^0-9A-Za-z ]+", " ", title)
        return re.sub(r"\s+", " ", cleaned).strip()

    @staticmethod
    def _author_last_name(author: str) -> str:
        tokens = [t for t in str(author).strip().split() if t]
        if not tokens:
            return ""
        if len(tokens) >= 2:
            prefixes = {"van", "von", "de", "der", "den", "le", "la"}
            if tokens[-2].lower() in prefixes:
                return f"{tokens[-2]} {tokens[-1]}"
        return tokens[-1]

    @staticmethod
    def _extract_author_name(author: str | Mapping[str, Any]) -> str:
        if isinstance(author, str):
            return author.strip()
        name = author.get("name")
        if isinstance(name, str):
            return name.strip()
        return ""

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client

        try:
            import arxiv  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "The 'arxiv' package is required to execute ArXiv searches but is not installed."
            ) from exc

        self._client = arxiv.Client()
        return self._client

    def _sleep_fixed_delay(self) -> None:
        if self._rate_limit_delay > 0:
            time.sleep(self._rate_limit_delay)

    def _sleep_retry_backoff(self, attempt_index: int) -> None:
        if attempt_index < 0:
            return
        delay = self._retry_config.initial_delay_seconds * (self._retry_config.backoff_factor**attempt_index)
        if self._retry_config.max_delay_seconds > 0:
            delay = min(delay, self._retry_config.max_delay_seconds)
        if delay > 0:
            time.sleep(delay)

    def _search_with_retry(self, query: str, max_results: int = 10) -> List[Any]:
        client = self._ensure_client()
        try:
            import arxiv  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "The 'arxiv' package is required to execute ArXiv searches but is not installed."
            ) from exc

        pause_count = 0
        for attempt in range(self._retry_config.max_retries + 1):
            try:
                # Fixed inter-request delay (rate-limiting)
                self._sleep_fixed_delay()
                logger.info(
                    "ArXiv search started.",
                    extra=build_event_extra(
                        event="stage2_arxiv_enrichment_search_started",
                        status="started",
                        attempt=attempt + 1,
                        max_retries=self._retry_config.max_retries,
                        max_results=max_results,
                    ),
                )
                search = arxiv.Search(query=query, max_results=max_results)
                results = list(client.results(search))
                logger.info(
                    "ArXiv search completed.",
                    extra=build_event_extra(
                        event="stage2_arxiv_enrichment_search_completed",
                        status="completed",
                        attempt=attempt + 1,
                        max_retries=self._retry_config.max_retries,
                        result_count=len(results),
                    ),
                )
                return results
            except arxiv.HTTPError as exc:
                is_429 = getattr(exc, "status", None) == 429 or "HTTP 429" in str(exc)
                if is_429:
                    pause_minutes = self._rate_limit_config.pause_on_429_minutes
                    logger.warning(
                        "ArXiv returned HTTP 429; pausing before retry.",
                        extra=build_event_extra(
                            event="stage2_arxiv_enrichment_search_throttled",
                            status="throttled",
                            attempt=attempt + 1,
                            max_retries=self._retry_config.max_retries,
                            pause_minutes=pause_minutes,
                            pause_count=pause_count + 1,
                            http_status_code=429,
                            error_class=exc.__class__.__name__,
                            error_message=str(exc),
                        ),
                    )
                    time.sleep(pause_minutes * 60)
                    pause_count += 1
                    if pause_count >= self._rate_limit_config.max_429_pauses:
                        logger.error(
                            "ArXiv search retry exhausted due to repeated 429 responses.",
                            extra=build_event_extra(
                                event="stage2_arxiv_enrichment_search_retry_exhausted",
                                status="failed",
                                attempt=attempt + 1,
                                max_retries=self._retry_config.max_retries,
                                pause_count=pause_count,
                                http_status_code=429,
                                error_class=exc.__class__.__name__,
                                error_message="Max 429 pauses exceeded",
                            ),
                        )
                        raise ArxivRateLimitExceededError("Max 429 pauses exceeded") from exc
                    continue

                if attempt >= self._retry_config.max_retries:
                    logger.error(
                        "ArXiv search retry exhausted.",
                        extra=build_event_extra(
                            event="stage2_arxiv_enrichment_search_retry_exhausted",
                            status="failed",
                            attempt=attempt + 1,
                            max_retries=self._retry_config.max_retries,
                            http_status_code=getattr(exc, "status", None),
                            error_class=exc.__class__.__name__,
                            error_message=str(exc),
                        ),
                    )
                    raise

                delay = self._retry_config.initial_delay_seconds * (
                    self._retry_config.backoff_factor**attempt
                )
                logger.warning(
                    "ArXiv search failed and will retry.",
                    extra=build_event_extra(
                        event="stage2_arxiv_enrichment_search_retrying",
                        status="retrying",
                        attempt=attempt + 1,
                        max_retries=self._retry_config.max_retries,
                        delay_seconds=delay,
                        http_status_code=getattr(exc, "status", None),
                        error_class=exc.__class__.__name__,
                        error_message=str(exc),
                    ),
                )
                # Exponential backoff delay
                self._sleep_retry_backoff(attempt)
            except Exception as exc:
                if attempt >= self._retry_config.max_retries:
                    logger.error(
                        "ArXiv search retry exhausted.",
                        extra=build_event_extra(
                            event="stage2_arxiv_enrichment_search_retry_exhausted",
                            status="failed",
                            attempt=attempt + 1,
                            max_retries=self._retry_config.max_retries,
                            error_class=exc.__class__.__name__,
                            error_message=str(exc),
                        ),
                    )
                    raise

                delay = self._retry_config.initial_delay_seconds * (
                    self._retry_config.backoff_factor**attempt
                )
                logger.warning(
                    "ArXiv search failed and will retry.",
                    extra=build_event_extra(
                        event="stage2_arxiv_enrichment_search_retrying",
                        status="retrying",
                        attempt=attempt + 1,
                        max_retries=self._retry_config.max_retries,
                        delay_seconds=delay,
                        error_class=exc.__class__.__name__,
                        error_message=str(exc),
                    ),
                )
                # Exponential backoff delay
                self._sleep_retry_backoff(attempt)
        return []

    @staticmethod
    def _dt_to_iso(value: Any) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value.isoformat()
        return str(value)

    @classmethod
    def _result_to_raw_dict(cls, result: Any) -> Dict[str, Any]:
        entry_id = getattr(result, "entry_id", "")
        short_id = result.get_short_id() if hasattr(result, "get_short_id") else ""

        primary_category = getattr(result, "primary_category", None)
        if primary_category is not None:
            primary_category = str(primary_category)

        categories = getattr(result, "categories", []) or []
        categories = [str(c) for c in categories]

        pdf_url = getattr(result, "pdf_url", None)
        if pdf_url is not None:
            pdf_url = str(pdf_url)

        return {
            "short_id": short_id,
            "entry_id": entry_id,
            "title": getattr(result, "title", ""),
            "authors": [author.name for author in getattr(result, "authors", [])],
            "summary": getattr(result, "summary", ""),
            "published": cls._dt_to_iso(getattr(result, "published", None)),
            "updated": cls._dt_to_iso(getattr(result, "updated", None)),
            "primary_category": primary_category,
            "categories": categories,
            "doi": getattr(result, "doi", None),
            "journal_ref": getattr(result, "journal_ref", None),
            "comment": getattr(result, "comment", None),
            "pdf_url": pdf_url,
            "links": [link.href for link in getattr(result, "links", []) if hasattr(link, "href")],
        }

    def _build_strategy_queries(
        self, title: str, authors: List[str | Mapping[str, Any]]
    ) -> List[tuple[str, str, int]]:
        # Only exact phrase queries use the cleaned title (spec requirement).
        cleaned_title = self._clean_title(title)
        author_names = [
            self._extract_author_name(author)
            for author in authors
            if self._extract_author_name(author)
        ]
        first_author_last = self._author_last_name(author_names[0]) if author_names else ""

        queries: List[tuple[str, str, int]] = [
            (
                "exact_title_and_first_author",
                f'title:"{cleaned_title}" AND author:"{first_author_last}"',
                10,
            ),
            (
                "fuzzy_title_and_first_author",
                # No quotes around title term: allow API keyword-based search.
                f'title:{cleaned_title} AND author:"{first_author_last}"',
                15,
            ),
            ("exact_title_only", f'title:"{cleaned_title}"', 15),
        ]

        # `all_authors`: up to 3 author last names, combined with AND.
        author_last_names: List[str] = []
        for author_name in author_names:
            last = self._author_last_name(author_name)
            if not last:
                continue
            author_last_names.append(last)
            if len(author_last_names) >= 3:
                break

        if author_last_names:
            all_authors_terms = " AND ".join(
                f'author:"{last_name}"' for last_name in author_last_names
            )
            queries.append(("all_authors", all_authors_terms, 20))
        else:
            queries.append(("all_authors", f'title:"{cleaned_title}"', 20))

        return queries

    def search_strategies(
        self, title: str, authors: List[str | Mapping[str, Any]]
    ) -> Iterator[Dict[str, Any]]:
        for strategy_name, query, max_results in self._build_strategy_queries(title, authors):
            with scoped_log_context(
                stage="stage2_secondary",
                module_name="arxiv_enrichment",
                operation="search_strategies",
                strategy_name=strategy_name,
            ):
                results = self._search_with_retry(query=query, max_results=max_results)
                if not results:
                    continue

                for result in results:
                    raw_dict = self._result_to_raw_dict(result)
                    raw_dict["search_strategy"] = strategy_name
                    yield raw_dict
