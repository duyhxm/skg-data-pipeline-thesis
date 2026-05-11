from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class OpenReviewData(BaseModel):
    openreview_id: str
    presentation_type: Optional[str] = None
    landing_page_url: Optional[str] = None
    pdf_url: Optional[str] = None

class ArxivMatchDetails(BaseModel):
    match_status: str
    title_similarity_score: float = Field(ge=0.0, le=1.0)
    author_similarity_score: float = Field(ge=0.0, le=1.0)
    final_confidence: float = Field(ge=0.0, le=1.0)
    matching_strategy: str
    notes: Optional[str] = None

class ArxivCategory(BaseModel):
    code: str
    name: str

class ArxivData(BaseModel):
    arxiv_id: Optional[str] = None
    latest_version: Optional[int] = None
    primary_category: Optional[ArxivCategory] = None
    categories: List[ArxivCategory] = Field(default_factory=list)
    arxiv_doi: Optional[str] = None
    landing_page_url: Optional[str] = None
    pdf_url: Optional[str] = None

class SourceDataBlock(BaseModel):
    openreview: Optional[OpenReviewData] = None
    arxiv: Optional[ArxivData] = None
    arxiv_match_details: Optional[ArxivMatchDetails] = None
    raw_references: Dict[str, str] = Field(default_factory=dict)
