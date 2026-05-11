"""Map ArXiv match results into Source/Audit patch blocks."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence, Tuple

from skg_pipeline.contracts.models.paper_blocks.source import (
    ArxivCategory,
    ArxivData,
    ArxivMatchDetails,
    SourceDataBlock,
)
from skg_pipeline.modules.stage2_secondary.arxiv_enrichment.constants import ARXIV_CATEGORY_MAP


class ArXivMapper:
    """Transform matcher output into patch-ready Source/Audit blocks."""

    _ARXIV_MODULE_NAME = "arxiv_enrichment"
    _DEFAULT_STRATEGY = "unknown"
    _DEFAULT_STATUS = "ERROR"
    _ID_PATTERN = re.compile(
        r"^(?P<base>\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v(?P<version>\d+))?$"
    )

    @staticmethod
    def _safe_score(value: Any) -> float:
        try:
            score = float(value)
        except (TypeError, ValueError):
            return 0.0
        if score < 0.0:
            return 0.0
        if score > 1.0:
            return 1.0
        return score

    @classmethod
    def _extract_id_version_from_text(cls, raw: str) -> Tuple[Optional[str], Optional[int]]:
        value = (raw or "").strip()
        if not value:
            return None, None

        # Normalize common arXiv wrappers (e.g., URLs, `arXiv:` prefix, pdf suffix).
        value = re.sub(r"(?i)^arxiv:", "", value).strip()
        value = re.sub(r"(?i)\.pdf$", "", value).strip()
        value = re.sub(r"^https?://", "", value).strip()
        if "/abs/" in value:
            value = value.split("/abs/", 1)[1].strip()
        elif "/pdf/" in value:
            value = value.split("/pdf/", 1)[1].strip()

        match = cls._ID_PATTERN.match(value)
        if not match:
            return value, None

        base_id = match.group("base")
        version_text = match.group("version")
        version = int(version_text) if version_text else None
        return base_id, version

    @classmethod
    def _parse_arxiv_identifier(
        cls, candidate: Mapping[str, Any]
    ) -> Tuple[Optional[str], Optional[int]]:
        arxiv_id, version = cls._extract_id_version_from_text(
            str(candidate.get("short_id") or "")
        )
        if arxiv_id:
            return arxiv_id, version
        return cls._extract_id_version_from_text(str(candidate.get("entry_id") or ""))

    @staticmethod
    def _map_category(code: Any) -> Optional[ArxivCategory]:
        category_code = str(code or "").strip()
        if not category_code:
            return None
        return ArxivCategory(
            code=category_code,
            name=ARXIV_CATEGORY_MAP.get(category_code, category_code),
        )

    @classmethod
    def _map_categories(cls, categories: Any) -> list[ArxivCategory]:
        if not isinstance(categories, Sequence) or isinstance(categories, (str, bytes)):
            return []

        seen: set[str] = set()
        mapped: list[ArxivCategory] = []
        for code in categories:
            cat = cls._map_category(code)
            if cat is None or cat.code in seen:
                continue
            seen.add(cat.code)
            mapped.append(cat)
        return mapped

    def _build_match_details(self, match_result: Mapping[str, Any]) -> ArxivMatchDetails:
        scores = match_result.get("scores")
        score_map = scores if isinstance(scores, Mapping) else {}
        return ArxivMatchDetails(
            match_status=str(match_result.get("match_status") or self._DEFAULT_STATUS),
            title_similarity_score=self._safe_score(score_map.get("title_similarity")),
            author_similarity_score=self._safe_score(score_map.get("author_similarity")),
            final_confidence=self._safe_score(score_map.get("final_score")),
            matching_strategy=str(match_result.get("strategy_used") or self._DEFAULT_STRATEGY),
        )

    @classmethod
    def _build_arxiv_data(cls, candidate: Mapping[str, Any]) -> ArxivData:
        arxiv_id, latest_version = cls._parse_arxiv_identifier(candidate)
        primary_category = cls._map_category(candidate.get("primary_category"))
        categories = cls._map_categories(candidate.get("categories"))
        return ArxivData(
            arxiv_id=arxiv_id,
            latest_version=latest_version,
            primary_category=primary_category,
            categories=categories,
            arxiv_doi=candidate.get("doi"),
            landing_page_url=candidate.get("entry_id"),
            pdf_url=candidate.get("pdf_url"),
        )

    @classmethod
    def _response_id(cls, job_id: str, paper_id: str) -> str:
        return f"api_arxiv_{job_id}_{paper_id}"

    def map_record(
        self,
        match_result: dict,
        job_id: str,
        run_id: str,
        paper_id: str,
        existing_raw_references: Mapping[str, str] | None = None,
    ) -> dict:
        """Create patch-ready blocks for paper `source` and `audit`."""
        safe_result: Mapping[str, Any] = match_result if isinstance(match_result, Mapping) else {}
        candidate = safe_result.get("candidate")
        has_candidate = isinstance(candidate, Mapping)
        match_status = str(safe_result.get("match_status") or self._DEFAULT_STATUS)

        raw_refs: dict[str, str] = {}
        if isinstance(existing_raw_references, Mapping):
            for key, value in existing_raw_references.items():
                raw_refs[str(key)] = str(value)
        raw_refs[self._ARXIV_MODULE_NAME] = self._response_id(
            job_id=job_id, paper_id=paper_id
        )
        source_block = SourceDataBlock(
            arxiv_match_details=self._build_match_details(safe_result),
            raw_references=raw_refs,
        )

        if match_status == "MATCHED" and has_candidate:
            source_block.arxiv = self._build_arxiv_data(candidate)

        now_utc = datetime.now(timezone.utc)
        # Stage 2+ modules must patch only mutable audit fields.
        audit_block = {
            "last_updated_at": now_utc,
            "last_updated_by_run_id": run_id,
        }

        return {"source": source_block, "audit": audit_block}
