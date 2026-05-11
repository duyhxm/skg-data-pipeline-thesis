from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from skg_pipeline.contracts.models.enums import EntityType, MethodSubtype, PaperRelation


class SemanticEntity(BaseModel):
    local_id: str = Field(..., description="Unique identifier within extraction")
    type: EntityType = Field(..., description="Entity type from SKG ontology")
    normalized_name: str = Field(..., description="Canonical/normalized name of the entity")
    method_subtype: Optional[MethodSubtype] = Field(default=None, description="Required if type=ModelDesignAndTrainingMethod")
    paper_relation: PaperRelation = Field(default=PaperRelation.NULL, description="How this entity relates to the current paper")
    raw_text_evidence: str = Field(..., description="Verbatim substring from abstract where entity was mentioned")

class SemanticRelationship(BaseModel):
    subject_id: str = Field(..., description="local_id of subject entity")
    predicate: str = Field(..., description="Relationship type from ontology Part 2")
    object_id: str = Field(..., description="local_id of object entity")
    raw_text_evidence: str = Field(..., description="Verbatim substring supporting this relationship")

class CSOTopic(BaseModel):
    topic: str
    confidence: float = Field(ge=0.0, le=1.0)
    source: str
    topic_category: Optional[str] = None

class SemanticsBlock(BaseModel):
    model_config = ConfigDict(extra='ignore')
    
    entities: List[SemanticEntity] = Field(default_factory=list)
    relationships: List[SemanticRelationship] = Field(default_factory=list)
    cso_topics: List[CSOTopic] = Field(default_factory=list)
    raw_references: Dict[str, str] = Field(default_factory=dict)
    # ── Extraction tracking (populated by ontology_extraction) ──
    extraction_completed_at: Optional[datetime] = Field(
        default=None,
        description="UTC timestamp when ontology extraction completed for this paper.",
    )
    extraction_model: Optional[str] = Field(
        default=None,
        description="LLM model name used for extraction (e.g., 'qwen3.6-27b').",
    )
    # ── Fail-soft operational fields (inspired by citation_extraction) ──
    extraction_status: Optional[Literal["complete", "failed"]] = Field(
        default=None,
        description=(
            "Outcome of the extract+audit pipeline. 'complete' when audit "
            "produced a valid corrected_kg. 'failed' when extract or audit "
            "failed unrecoverably."
        ),
    )
    extraction_failure_reason: Optional[str] = Field(
        default=None,
        description="Short human-readable reason when extraction_status == 'failed'.",
    )
