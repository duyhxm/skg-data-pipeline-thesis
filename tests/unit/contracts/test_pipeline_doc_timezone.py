from datetime import datetime, timezone
from uuid import uuid4

from skg_pipeline.contracts.models.enums import ModuleEnum, RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import PipelineRunRecord


def test_pipeline_run_record_normalizes_naive_started_at_to_utc():
    naive_dt = datetime(2026, 4, 23, 13, 34, 51)
    run = PipelineRunRecord(
        run_id=str(uuid4()),
        target_modules=[ModuleEnum.CSO_ENRICHMENT],
        status=RunStatusEnum.RUNNING,
        started_at=naive_dt,
        ended_at=None,
        execution_history=[],
    )

    assert run.started_at.tzinfo is not None
    assert run.started_at.tzinfo == timezone.utc


def test_pipeline_run_record_keeps_aware_datetime_in_utc():
    aware_dt = datetime(2026, 4, 23, 13, 34, 51, tzinfo=timezone.utc)
    run = PipelineRunRecord(
        run_id=str(uuid4()),
        target_modules=[ModuleEnum.CSO_ENRICHMENT],
        status=RunStatusEnum.RUNNING,
        started_at=aware_dt,
        ended_at=None,
        execution_history=[],
    )

    assert run.started_at.tzinfo == timezone.utc
