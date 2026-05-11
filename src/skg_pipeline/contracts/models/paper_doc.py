import re

from pydantic import BaseModel, ConfigDict, Field, field_validator

from skg_pipeline.contracts.models.paper_blocks.affiliations import AffiliationsBlock
from skg_pipeline.contracts.models.paper_blocks.artifacts import ArtifactsBlock
from skg_pipeline.contracts.models.paper_blocks.audit import AuditTrailBlock
from skg_pipeline.contracts.models.paper_blocks.citations import CitationsBlock
from skg_pipeline.contracts.models.paper_blocks.core import CoreMetadataBlock
from skg_pipeline.contracts.models.paper_blocks.governance import GovernanceBlock
from skg_pipeline.contracts.models.paper_blocks.semantics import SemanticsBlock
from skg_pipeline.contracts.models.paper_blocks.source import SourceDataBlock


class PaperDocument(BaseModel):
    paper_id: str = Field(..., description="SHA256 hash (64 hex chars)", json_schema_extra={"pattern": "^[a-f0-9]{64}$"})
    primary_source: str = Field(..., description="openreview, arxiv, etc.")
    source_id: str = Field(..., description="Source-specific ID")
    
    core: CoreMetadataBlock
    affiliations: AffiliationsBlock = Field(default_factory=AffiliationsBlock)
    source: SourceDataBlock
    dedup_key: str | None = Field(
        default=None,
        description="Deterministic quality-gate deduplication fingerprint.",
    )
    artifacts: ArtifactsBlock = Field(default_factory=ArtifactsBlock)
    semantics: SemanticsBlock = Field(default_factory=SemanticsBlock)
    citations: CitationsBlock = Field(default_factory=CitationsBlock)
    governance: GovernanceBlock = Field(default_factory=GovernanceBlock)
    audit: AuditTrailBlock
    
    model_config = ConfigDict(frozen=False)

    @field_validator('paper_id')
    @classmethod
    def validate_paper_id(cls, v):
        if not isinstance(v, str) or not re.match(r'^[a-f0-9]{64}$', v):
            raise ValueError(f"paper_id must be 64-char hex string, got: {v}")
        return v
