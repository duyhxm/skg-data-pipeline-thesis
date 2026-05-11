from typing import List, Optional

from pydantic import BaseModel, Field


class AuthorReference(BaseModel):
    """Author reference with primary source ID and raw extracted affiliations."""
    author_id: Optional[str] = Field(
        default=None,
        description="Author ID from primary source (OpenReview, ArXiv, etc.). None if source doesn't provide one."
    )
    name: str

class VenueInfo(BaseModel):
    """Publication venue information."""
    name: str
    track: Optional[str] = None
    venue_type: str

class CoreMetadataBlock(BaseModel):
    """Universal paper metadata, source-independent."""
    title: str
    abstract: Optional[str] = None
    
    publication_year: int
    venue: VenueInfo
    
    authors: List[AuthorReference]
    author_count: int
    
    keywords: List[str] = Field(
        default_factory=list,
        description="Keywords or tags associated with the paper"
    )
    
    primary_source: str
    
    submission_status: str = Field(
        default="unknown",
        description="Canonical submission status (normalized across all sources): submitted, accepted, rejected, withdrawn, unknown"
    )
