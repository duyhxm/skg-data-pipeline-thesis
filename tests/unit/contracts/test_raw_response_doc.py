from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from skg_pipeline.contracts.models.raw_response_doc import RawResponseDocument


def _base_payload() -> dict:
    return {
        "_id": "resp_1",
        "job_id": "job_1",
        "run_id": str(uuid4()),
        "source_name": "cso_enrichment",
        "request_payload": {"title": "paper"},
        "response_payload": {"semantic": ["nlp"]},
        "is_success": True,
        "created_at": datetime.now(timezone.utc),
    }


def test_raw_response_doc_accepts_local_model_source_type():
    payload = _base_payload()
    payload["source_type"] = "local_model"

    doc = RawResponseDocument.model_validate(payload)

    assert doc.source_type == "local_model"


def test_raw_response_doc_rejects_unknown_source_type():
    payload = _base_payload()
    payload["source_type"] = "crawler"

    with pytest.raises(ValidationError):
        RawResponseDocument.model_validate(payload)
