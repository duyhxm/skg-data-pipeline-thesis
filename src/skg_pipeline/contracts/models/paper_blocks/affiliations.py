from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from skg_pipeline.contracts.models.enums import AffiliationConfidenceLevel


class AuthorAffiliationLink(BaseModel):
    author_id: str = Field(..., description="Author ID from core.authors[].author_id (from primary source)")
    raw_affiliation_id: str = Field(..., description="Reference to extracted_affiliations[raw_affiliation_id] being matched")
    author_match_confidence: float = Field(ge=0.0, le=1.0, description="Confidence score of this author-affiliation match (0-1 scale)")
    author_matching_strategy: str = Field(..., description="Strategy used for matching (e.g., 'exact_match', 'fuzzy_match')")
    matched_at: datetime = Field(default_factory=datetime.utcnow, description="When this author-affiliation link was created")

class ParsedAffiliation(BaseModel):
    institution: Optional[str] = Field(default=None, description="Primary organization. Only if explicit.")
    department: Optional[str] = Field(default=None, description="Department or faculty. Only if explicit.")
    laboratory: Optional[str] = Field(default=None, description="Research lab or center. Only if explicit.")
    city: Optional[str] = Field(default=None, description="City or province. DO NOT infer from country.")
    country: Optional[str] = Field(default=None, description="Country name or code. DO NOT infer from city.")
    state_region: Optional[str] = Field(default=None, description="State or region. Only if explicit in address suffix.")

class ExtractionAudit(BaseModel):
    confidence: AffiliationConfidenceLevel
    audit_notes: Optional[str] = Field(default=None, description="Issues during extraction")

class ExtractedAffiliation(BaseModel):
    raw_string: str = Field(..., description="Exact, unmodified string from PDF header/footnote")
    parsed: ParsedAffiliation = Field(..., description="Parsed components from LLM extraction")

class ExtractedAuthor(BaseModel):
    name: str = Field(..., description="Author name extracted from PDF by LLM")
    email: Optional[str] = Field(default=None, description="Author email extracted from PDF")
    affiliation_id_refs: List[str] = Field(
        default_factory=list,
        description="Affiliation IDs referring to keys in extracted_affiliations dictionary",
    )

class AffiliationsBlock(BaseModel):
    model_config = ConfigDict(extra='ignore')
    
    # Data from Stage 5 - Semantic Extraction
    extraction_audit: Optional[ExtractionAudit] = Field(default=None, description="Extraction confidence and audit notes")
    extracted_affiliations: Dict[str, ExtractedAffiliation] = Field(default_factory=dict, description="Unique affiliations extracted by LLM (key: string sequence from 1). Raw extraction evidence is preserved in raw_responses; deterministic post-processing may normalize selected nested fields in papers before graph export.")
    extracted_authors: List[ExtractedAuthor] = Field(default_factory=list, description="Authors extracted by LLM, with references to their affiliations.")
    
    # Metadata
    extraction_completed_at: Optional[datetime] = Field(default=None, description="Timestamp when extraction was completed")
    extraction_model: Optional[str] = Field(default=None, description="LLM model used for this extraction batch")
    raw_references: Dict[str, str] = Field(default_factory=dict, description="Map of (task_name -> response_id)")

    # Data from Stage 5 - Matching
    author_affiliation_links: List[AuthorAffiliationLink] = Field(default_factory=list, description="Junction table: Links canonical core.authors to extracted_affiliations.")
