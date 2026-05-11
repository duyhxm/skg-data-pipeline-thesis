from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from skg_pipeline.contracts.models.enums import ConfidenceLevel, EntryType


class AuditInfo(BaseModel):
    raw_text: str
    confidence: ConfidenceLevel
    reference_marker: str | None = Field(default=None)
    audit_notes: str | None = None

class PaperInfo(BaseModel):
    title: str | None = None
    authors: list[str] = Field(...)
    has_et_al: bool = Field(...)
    year: int | None = None
    entry_type: EntryType | None = None

class Venue(BaseModel):
    name: str | None = None

class Identifiers(BaseModel):
    doi: str | None = None
    arxiv_id: str | None = None
    url: str | None = None

class ExtractedReference(BaseModel):
    reference_id: str = Field(default_factory=lambda: str(uuid4()))
    audit_info: AuditInfo
    paper_info: PaperInfo
    venue: Venue
    identifiers: Identifiers

class BibliographyBlock(BaseModel):
    extracted_references: list[ExtractedReference] = Field(default_factory=list)
    reference_count: int = Field(default=0, ge=0)
    extracted_at: datetime | None = None
    extraction_method: str | None = None
    extraction_status: Literal["complete", "partial", "failed"] = Field(
        default="complete"
    )
    total_chunks: int = Field(default=0, ge=0)
    failed_chunks: int = Field(default=0, ge=0)
    failure_reasons: list[str] = Field(default_factory=list)

class ResolvedCitation(BaseModel):
    matched_paper_id: str = Field(...)
    reference_id: str = Field(...)
    match_confidence: float = Field(ge=0.0, le=1.0)
    matching_strategy: str
    matched_at: datetime | None = None
    is_ambiguous: bool = Field(default=False)
    top_2_confidence: float | None = Field(default=None)
    ambiguity_notes: str | None = None

class ResolvedCitationsBlock(BaseModel):
    resolved_citations: list[ResolvedCitation] = Field(default_factory=list)
    matched_count: int = Field(default=0, ge=0)
    resolved_at: datetime | None = None
    resolution_method: str | None = None

class CitationsBlock(BaseModel):
    model_config = ConfigDict(extra='ignore')
    
    bibliography: BibliographyBlock = Field(default_factory=BibliographyBlock)
    resolved_citations: ResolvedCitationsBlock = Field(default_factory=ResolvedCitationsBlock)
    raw_references: dict[str, str] = Field(default_factory=dict)
