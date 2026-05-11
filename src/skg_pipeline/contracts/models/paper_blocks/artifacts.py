from datetime import datetime
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class ArtifactReference(BaseModel):
    artifact_id: str
    artifact_type: str
    storage_location: str
    file_name: Optional[str] = None
    file_size_bytes: Optional[int] = None
    created_at: datetime
    metadata: Dict[str, Any] = Field(default_factory=dict)

class ArtifactsBlock(BaseModel):
    pdf: Optional[ArtifactReference] = None
    markdown: Optional[ArtifactReference] = None
    raw_references: Dict[str, str] = Field(default_factory=dict)
