"""Response schema for affiliation extraction output."""

from pydantic import BaseModel, ConfigDict, Field

from skg_pipeline.contracts.models.paper_blocks.affiliations import (
    ExtractedAffiliation,
    ExtractedAuthor,
    ExtractionAudit,
)


class AffiliationExtractionResponse(BaseModel):
    """Envelope returned by affiliation extraction."""

    model_config = ConfigDict(extra="forbid")

    audit: ExtractionAudit = Field(..., description="Extraction confidence and audit notes.")
    affiliations: dict[str, ExtractedAffiliation] = Field(
        default_factory=dict,
        description="Extracted affiliations keyed by stable string IDs.",
    )
    authors: list[ExtractedAuthor] = Field(
        default_factory=list,
        description="Extracted authors with affiliation_id_refs links.",
    )

