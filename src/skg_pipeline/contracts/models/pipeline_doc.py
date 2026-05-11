from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from skg_pipeline.contracts.models.enums import ModuleEnum, RunStatusEnum


class RunConfig(BaseModel):
    collectors_config: Dict[str, Any] = Field(..., description="Configuration for each data collector")

class ModuleVersionRecord(BaseModel):
    module_name: ModuleEnum
    run_id: str
    status: RunStatusEnum
    finished_at: datetime
    processed_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)

class ModuleRunExecution(BaseModel):
    module_name: ModuleEnum
    status: RunStatusEnum
    start_time: datetime | None = None
    end_time: Optional[datetime] = None
    processed_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    message: Optional[str] = None

class JobVersion(BaseModel):
    version: int = Field(..., ge=1)
    created_by_run_id: str
    created_at: datetime
    completed_modules: Dict[str, ModuleVersionRecord] = Field(default_factory=dict)

class PipelineRunRecord(BaseModel):
    run_id: str = Field(..., description="UUID v4", json_schema_extra={"format": "uuid"})
    target_modules: List[ModuleEnum]
    status: RunStatusEnum
    started_at: datetime
    ended_at: Optional[datetime] = None
    execution_history: List[ModuleRunExecution] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator('run_id')
    @classmethod
    def validate_run_id(cls, v):
        try:
            str(UUID(v))
        except ValueError:
            raise ValueError(f"run_id must be valid UUID, got: {v}")
        return v

    @field_validator("started_at", "ended_at", "created_at", "last_updated_at", mode="before")
    @classmethod
    def normalize_datetime_timezone(cls, value):
        """Normalize all run datetimes to UTC-aware values."""
        if value is None:
            return None
        if isinstance(value, datetime):
            if value.tzinfo is None:
                return value.replace(tzinfo=timezone.utc)
            return value.astimezone(timezone.utc)
        return value

class PipelineJobDocument(BaseModel):
    job_id: str = Field(...)
    config: RunConfig = Field(...)
    versions: List[JobVersion] = Field(default_factory=list)
    runs: Dict[str, PipelineRunRecord] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    model_config = ConfigDict(populate_by_name=True, extra="ignore")
