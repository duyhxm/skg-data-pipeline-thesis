from datetime import datetime, timezone
from uuid import uuid4

from skg_pipeline.contracts.models.paper_doc import PaperDocument


def _minimal_paper_payload() -> dict:
    return {
        "paper_id": "a" * 64,
        "primary_source": "openreview",
        "source_id": "or:123",
        "core": {
            "title": "Paper title",
            "abstract": "Abstract",
            "publication_year": 2026,
            "venue": {
                "name": "NeurIPS",
                "track": "main",
                "venue_type": "conference",
            },
            "authors": [{"name": "Alice", "author_id": "or~Alice1"}],
            "author_count": 1,
            "primary_source": "openreview",
            "submission_status": "accepted",
        },
        "source": {
            "openreview": {
                "openreview_id": "or:123",
            }
        },
        "audit": {
            "created_at": datetime.now(timezone.utc),
            "job_id": "job_1",
            "created_by_run_id": str(uuid4()),
            "current_version": 1,
            "last_updated_at": datetime.now(timezone.utc),
            "last_updated_by_run_id": str(uuid4()),
        },
    }


def test_paper_document_accepts_top_level_dedup_key():
    payload = _minimal_paper_payload()
    payload["dedup_key"] = "normalized-paper-fingerprint"

    doc = PaperDocument.model_validate(payload)

    assert doc.dedup_key == "normalized-paper-fingerprint"
