import hashlib
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List

from jsonpath_ng import parse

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
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger

logger = get_logger(__name__)


# ============================================================================
# TRANSFORMER FUNCTIONS - Self-contained extraction logic
# ============================================================================


def _extract_decision_status(value: Any, raw_record: dict) -> str:
    """
    Extract decision status with fallback for abnormal data.
    Handles both string values and _forum_notes arrays.
    """
    decision_val = None

    # If value is an array (e.g., _forum_notes), search within it for decision
    if isinstance(value, list):
        for note in value:
            if isinstance(note, dict):
                content = note.get("content", {})
                decision = content.get("decision")
                if isinstance(decision, dict):
                    decision = decision.get("value")
                if decision and isinstance(decision, str):
                    decision_val = decision
                    break
    elif isinstance(value, str):
        decision_val = value

    if not decision_val or not isinstance(decision_val, str):
        return "unknown"

    value_lower = decision_val.strip().lower()
    if "accept" in value_lower:
        return "Accept"
    if "reject" in value_lower:
        return "Reject"
    return decision_val.strip()


def _extract_presentation_type(value: Any, raw_record: dict) -> str:
    """
    Extract presentation type. Fallback to unknown if not present.
    Handles both string values and _forum_notes arrays.
    """
    decision_val = None

    # If value is an array (e.g., _forum_notes), search within it for decision
    if isinstance(value, list):
        for note in value:
            if isinstance(note, dict):
                content = note.get("content", {})
                decision = content.get("decision")
                if isinstance(decision, dict):
                    decision = decision.get("value")
                if decision and isinstance(decision, str):
                    decision_val = decision
                    break
    elif isinstance(value, str):
        decision_val = value

    if not decision_val or not isinstance(decision_val, str):
        return "unknown"

    value_lower = decision_val.strip().lower()
    if "oral" in value_lower:
        return "Oral"
    if "spotlight" in value_lower:
        return "Spotlight"
    if "poster" in value_lower or "accept" in value_lower:
        return "Poster"
    return decision_val.strip()


def _format_authors_from_content(value: Any, raw_record: dict) -> List[AuthorReference]:
    """
    Format authors from content array into AuthorReference objects.
    Handles both OpenReview API v1 and v2 structures:
    - v1 (2021-2022): content.authors = ["Name1", "Name2"]
    - v2 (2023-2024): content.authors = {"value": ["Name1", "Name2"]}

    `value` can be:
    - A dict containing the entire content object (when path is "content")
    - A list of author names (when path is "content.authors" for v1)

    Uses `raw_record` to fetch corresponding authorids.
    """
    # Handle when value is the entire content dict
    if isinstance(value, dict):
        # Extract authors - handle both v1 (direct list) and v2 (nested in .value)
        authors_raw = value.get("authors", [])
        authors_list = []
        if isinstance(authors_raw, dict):
            # v2 API: authors = {"value": [...]}
            authors_list = authors_raw.get("value", [])
        elif isinstance(authors_raw, list):
            # v1 API: authors = [...]
            authors_list = authors_raw

        # Extract authorids - handle both v1 (direct list) and v2 (nested in .value)
        authorids_raw = value.get("authorids", {})
        authorids_dict = authorids_raw
    else:
        # Handle when value is already a list of author names (unlikely for v1/v2 but kept for robustness)
        if not value or not isinstance(value, list):
            return []
        authors_list = value
        content = raw_record.get("content", {})
        authorids_dict = (
            content.get("authorids", {}) if isinstance(content, dict) else {}
        )

    # Extract profile IDs from authorids - handle nested .value structure
    profile_ids = []
    if isinstance(authorids_dict, dict):
        # v2 API: authorids = {"value": [...]}
        profile_ids = authorids_dict.get("value", [])
    elif isinstance(authorids_dict, list):
        # v1 API: authorids = [...]
        profile_ids = authorids_dict

    # Format as AuthorReference objects
    formatted_authors = []
    for i, name in enumerate(authors_list):
        if not name or not isinstance(name, str):
            continue

        author_id = None
        if i < len(profile_ids):
            profile_id = profile_ids[i]
            if profile_id and isinstance(profile_id, str):
                author_id = profile_id.strip()

        formatted_authors.append(
            AuthorReference(name=name.strip(), author_id=author_id)
        )

    return formatted_authors


def _parse_pdf_link(value: Any, raw_record: dict) -> str | None:
    """Build PDF link using the paper ID."""
    if not value or not isinstance(value, str):
        return None

    value = value.strip()
    return f"https://openreview.net/pdf?id={value}"


class OpenReviewMapper:
    def __init__(
        self,
        mapping_rules: Dict[str, Any],
        venue_context: Dict[str, Any],
        job_id: str,
        run_id: str,
    ):
        self.mapping_rules = mapping_rules
        self.venue_context = venue_context
        self.job_id = job_id
        self.run_id = run_id
        self._compiled_rules = {}
        self._transformers: Dict[str, Callable] = {}

        # Map transformer names to local functions
        transformer_registry = {
            "extract_decision_status": _extract_decision_status,
            "extract_presentation_type": _extract_presentation_type,
            "format_authors_from_content": _format_authors_from_content,
            "parse_pdf_link": _parse_pdf_link,
        }

        # Compile JSONPath rules and register transformer functions
        for k, v in mapping_rules.items():
            if isinstance(v, dict) and "path" in v:
                path_str = v["path"]
                # Store transformer function if defined
                if "transformer" in v:
                    transformer_name = v["transformer"]
                    if transformer_name in transformer_registry:
                        self._transformers[k] = transformer_registry[transformer_name]
            elif isinstance(v, str):
                path_str = v
            else:
                continue
            self._compiled_rules[k] = parse(path_str.replace(".[]", "[*]"))

    def _apply_transformer(self, rule_key: str, value: Any, raw_record: dict) -> Any:
        """Apply transformer function if defined for this rule."""
        if rule_key not in self._transformers:
            return value
        try:
            return self._transformers[rule_key](value, raw_record)
        except Exception as exc:
            logger.warning(
                "OpenReview transformer failed; using fallback value.",
                extra=build_event_extra(
                    event="stage1_openreview_transformer_failed",
                    status="failed",
                    rule_key=rule_key,
                    note_id=raw_record.get("id"),
                    error_class=exc.__class__.__name__,
                    error_message=str(exc),
                ),
            )
            return value

    def _resolve_rule(self, rule_key: str, data: dict, default: Any = None) -> Any:
        if rule_key not in self._compiled_rules:
            return default
        matches = self._compiled_rules[rule_key].find(data)
        value = matches[0].value if matches else default

        # Apply transformer if defined
        if rule_key in self._transformers:
            value = self._apply_transformer(rule_key, value, data)

        return value

    def map_record(self, raw_note_dict: dict) -> PaperDocument:
        note_id = str(raw_note_dict.get("id", "")).strip()
        response_id = f"api_openreview_{note_id}" if note_id else ""
        is_v2 = (
            True
            if "value" in str(raw_note_dict.get("content", {}).get("title", ""))
            else False
        )

        # Extract basic fields using mapping rules with transformers
        title = self._resolve_rule("title", raw_note_dict) or ""
        abstract = self._resolve_rule("abstract", raw_note_dict)

        # Extract authors using mapping rule (transformer will handle the conversion)
        authors = self._resolve_rule("authors", raw_note_dict) or []
        if not isinstance(authors, list):
            # Fallback: use direct content extraction if transformer didn't return list
            content = raw_note_dict.get("content", {})
            authors_val = (
                content.get("authors", {}).get("value", [])
                if is_v2
                else content.get("authors", [])
            )
            authorids_val = (
                content.get("authorids", {}).get("value", [])
                if is_v2
                else content.get("authorids", [])
            )

            authors = []
            for i, name in enumerate(authors_val):
                if name and isinstance(name, str):
                    author_id = None
                    if i < len(authorids_val) and isinstance(authorids_val[i], str):
                        author_id = authorids_val[i]
                    authors.append(
                        AuthorReference(name=name.strip(), author_id=author_id)
                    )

        # Extract keywords (simple extraction, no transformer)
        keywords = self._resolve_rule("keywords", raw_note_dict) or []
        if not isinstance(keywords, list):
            keywords = []

        # Extract PDF URL (transformer will convert ID to full URL)
        pdf_url = self._resolve_rule("pdf_url", raw_note_dict) or ""

        # Extract paper ID
        # Formula: sha256(primary_source#{source_id}#{title}) per phase-1-unified-data-model spec
        paper_id_raw = raw_note_dict.get("id", "")
        paper_id_input = f"openreview#{paper_id_raw}#{title}"
        paper_id_hash = hashlib.sha256(paper_id_input.encode()).hexdigest()

        # Extract status and presentation type using transformers
        submission_status = (
            self._resolve_rule("submission_status", raw_note_dict) or "unknown"
        )
        presentation_type = (
            self._resolve_rule("presentation_type", raw_note_dict) or "unknown"
        )

        # Build venue info
        # Track is determined from venue_profile.yaml, NOT from presentation_type
        # presentation_type is paper format (Poster, Oral, Spotlight), not the track (conference, datasets_and_benchmarks)
        venue_info = VenueInfo(
            name=self.venue_context.get("name", "Unknown"),
            venue_type=self.venue_context.get("type", "conference"),
            track=self.venue_context.get("track", "conference"),
        )

        # Build core metadata block
        core_block = CoreMetadataBlock(
            title=title,
            abstract=abstract,
            publication_year=self.venue_context.get("year", 0),
            venue=venue_info,
            authors=authors,
            author_count=len(authors),
            keywords=keywords,
            primary_source="openreview",
            submission_status=submission_status,
        )

        # Build source data block
        source_block = SourceDataBlock(
            openreview=OpenReviewData(
                openreview_id=paper_id_raw,
                presentation_type=presentation_type,
                landing_page_url=f"https://openreview.net/forum?id={paper_id_raw}",
                pdf_url=pdf_url,
            ),
            raw_references={"openreview_collection": response_id} if response_id else {},
        )

        # Build audit trail block
        audit_block = AuditTrailBlock(
            job_id=self.job_id,
            created_by_run_id=self.run_id,
            created_at=datetime.now(timezone.utc),
            last_updated_at=datetime.now(timezone.utc),
            last_updated_by_run_id=self.run_id,
            current_version=1,
        )

        return PaperDocument(
            paper_id=paper_id_hash,
            primary_source="openreview",
            source_id=paper_id_raw,
            core=core_block,
            source=source_block,
            audit=audit_block,
        )
