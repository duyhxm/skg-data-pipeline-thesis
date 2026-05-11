from datetime import datetime, timezone
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class RawResponseDocument(BaseModel):
    response_id: str = Field(..., alias="_id", description="Deterministic ID format")
    job_id: str = Field(..., description="FK to PipelineJobDocument")
    run_id: str = Field(..., description="FK to PipelineRunRecord")
    source_type: Literal["api", "llm", "local_model"] = Field(
        ...,
        description="Response source category: 'api', 'llm', or 'local_model'.",
    )
    source_name: str = Field(..., description="Specific system")
    request_payload: Dict[str, Any] = Field(...)
    response_payload: Optional[Dict[str, Any]] = Field(default=None)
    is_success: bool = Field(...)
    http_status_code: Optional[int] = Field(default=None)
    error_details: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    model_config = ConfigDict(populate_by_name=True)
