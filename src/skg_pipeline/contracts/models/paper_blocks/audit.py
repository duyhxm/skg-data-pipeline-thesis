from datetime import datetime

from pydantic import BaseModel, Field


class AuditTrailBlock(BaseModel):
    created_at: datetime
    job_id: str
    created_by_run_id: str = Field(..., description="UUID v4", json_schema_extra={"format": "uuid"})
    current_version: int = Field(..., ge=1)
    last_updated_at: datetime
    last_updated_by_run_id: str = Field(..., description="UUID v4", json_schema_extra={"format": "uuid"})
