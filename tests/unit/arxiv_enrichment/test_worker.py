from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.modules.stage2_secondary.arxiv_enrichment.client import (
    ArxivRateLimitExceededError,
)
from skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker import process_batch


@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMapper")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMatcher")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivClient")
def test_worker_builds_raw_response_correctly(
    mock_client_cls, mock_matcher_cls, mock_mapper_cls
):
    del mock_client_cls
    mock_matcher = MagicMock()
    mock_matcher_cls.return_value = mock_matcher
    mock_matcher.match.return_value = {
        "match_status": "NOT_FOUND",
        "candidate": None,
        "scores": None,
        "strategy_used": None,
    }

    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper
    mock_mapper.map_record.return_value = {
        "source": {"arxiv_match_details": {"match_status": "NOT_FOUND"}},
        "audit": {"last_updated_by_run_id": "run_1"},
    }

    projected = [
        {
            "paper_id": "paper_1",
            "core_title": "No Match Title",
            "core_authors": ["Alice Smith"],
            "audit_job_id": "job_from_audit",
        }
    ]

    batches = list(
        process_batch(
            projected_papers=projected,
            job_id=None,
            run_id="run_1",
            batch_size=10,
        )
    )

    assert len(batches) == 1
    raw_doc = batches[0]["raw_responses"][0]
    assert raw_doc.response_id == "api_arxiv_job_from_audit_paper_1"
    assert raw_doc.job_id == "job_from_audit"
    assert raw_doc.is_success is True
    assert raw_doc.response_payload["match_result"]["match_status"] == "NOT_FOUND"


@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMapper")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMatcher")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivClient")
def test_worker_uses_global_job_id_fallback(
    mock_client_cls, mock_matcher_cls, mock_mapper_cls
):
    del mock_client_cls
    mock_matcher = MagicMock()
    mock_matcher_cls.return_value = mock_matcher
    mock_matcher.match.return_value = {
        "match_status": "NOT_FOUND",
        "candidate": None,
        "scores": None,
        "strategy_used": None,
    }

    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper
    mock_mapper.map_record.return_value = {
        "source": {"arxiv_match_details": {"match_status": "NOT_FOUND"}},
        "audit": {"last_updated_by_run_id": "run_1"},
    }

    batches = list(
        process_batch(
            projected_papers=[
                {
                    "paper_id": "paper_no_job",
                    "core_title": "Untitled",
                    "core_authors": [],
                }
            ],
            job_id=None,
            run_id="run_1",
            batch_size=10,
        )
    )

    raw_doc = batches[0]["raw_responses"][0]
    assert raw_doc.response_id == "api_arxiv_global_paper_no_job"
    assert raw_doc.job_id == "global"


@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMapper")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMatcher")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivClient")
def test_micro_batching_yields(mock_client_cls, mock_matcher_cls, mock_mapper_cls):
    del mock_client_cls
    mock_matcher = MagicMock()
    mock_matcher_cls.return_value = mock_matcher
    mock_matcher.match.return_value = {
        "match_status": "MATCHED",
        "candidate": {"short_id": "2104.02341v1"},
        "scores": {
            "title_similarity": 1.0,
            "author_similarity": 1.0,
            "final_score": 1.0,
        },
        "strategy_used": "exact_title_and_first_author",
    }

    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper
    mock_mapper.map_record.return_value = {
        "source": {"arxiv": {"arxiv_id": "2104.02341"}},
        "audit": {"last_updated_by_run_id": "run_1"},
    }

    projected = [
        {
            "paper_id": f"paper_{idx}",
            "core_title": f"title_{idx}",
            "core_authors": ["Alice Smith"],
            "audit_job_id": "job_1",
        }
        for idx in range(25)
    ]

    batches = list(
        process_batch(
            projected_papers=projected,
            job_id="job_1",
            run_id="run_1",
            batch_size=10,
        )
    )

    assert len(batches) == 3
    assert [len(batch["domain_data"]) for batch in batches] == [10, 10, 5]


@pytest.mark.parametrize(
    "halt_error",
    [KeyboardInterrupt, ArxivRateLimitExceededError],
)
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMapper")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMatcher")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivClient")
def test_worker_yields_pending_data_on_graceful_halt(
    mock_client_cls, mock_matcher_cls, mock_mapper_cls, halt_error, caplog
):
    del mock_client_cls
    mock_matcher = MagicMock()
    mock_matcher_cls.return_value = mock_matcher
    mock_matcher.match.side_effect = [
        {
            "match_status": "MATCHED",
            "candidate": {"short_id": "1234.5678v1"},
            "scores": {"final_score": 1.0},
            "strategy_used": "test",
        },
        {
            "match_status": "MATCHED",
            "candidate": {"short_id": "1234.5678v2"},
            "scores": {"final_score": 1.0},
            "strategy_used": "test",
        },
        halt_error("stop"),
    ]

    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper
    mock_mapper.map_record.side_effect = [
        {
            "source": {"arxiv": {"arxiv_id": "1234.5678"}},
            "audit": {"last_updated_by_run_id": "run_1"},
        },
        {
            "source": {"arxiv": {"arxiv_id": "1234.5679"}},
            "audit": {"last_updated_by_run_id": "run_1"},
        },
    ]

    projected = [
        {
            "paper_id": "paper_1",
            "core_title": "title_1",
            "core_authors": ["Alice Smith"],
            "audit_job_id": "job_1",
        },
        {
            "paper_id": "paper_2",
            "core_title": "title_2",
            "core_authors": ["Bob Jones"],
            "audit_job_id": "job_1",
        },
        {
            "paper_id": "paper_3",
            "core_title": "title_3",
            "core_authors": ["Carol White"],
            "audit_job_id": "job_1",
        },
    ]

    batches = list(
        process_batch(
            projected_papers=projected,
            job_id="job_1",
            run_id="run_1",
            batch_size=10,
        )
    )

    assert len(batches) == 1
    assert len(batches[0]["domain_data"]) == 2
    assert len(batches[0]["raw_responses"]) == 2
    assert batches[0]["interrupted"] is True
    assert batches[0]["domain_data"][0]["paper_id"] == "paper_1"
    assert batches[0]["domain_data"][1]["paper_id"] == "paper_2"
    assert mock_matcher.match.call_count == 3
    assert mock_mapper.map_record.call_count == 2
    events = [getattr(record, "event", None) for record in caplog.records]
    assert "stage2_arxiv_enrichment_worker_interrupted" in events


@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMapper")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMatcher")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivClient")
def test_worker_re_raises_rate_limit_from_matcher_error_dict(
    mock_client_cls, mock_matcher_cls, mock_mapper_cls
):
    """Matcher returns ERROR dict with _exception → worker re-raises → interrupt handler."""
    del mock_client_cls
    rate_limit_exc = ArxivRateLimitExceededError("Max 429 pauses exceeded")

    mock_matcher = MagicMock()
    mock_matcher_cls.return_value = mock_matcher
    mock_matcher.match.side_effect = [
        {
            "match_status": "MATCHED",
            "candidate": {"short_id": "1234.5678v1"},
            "scores": {"final_score": 1.0},
            "strategy_used": "test",
        },
        {
            "match_status": "MATCHED",
            "candidate": {"short_id": "1234.5678v2"},
            "scores": {"final_score": 1.0},
            "strategy_used": "test",
        },
        {
            "match_status": "ERROR",
            "candidate": None,
            "scores": {"error": str(rate_limit_exc), "_exception": rate_limit_exc},
            "strategy_used": None,
        },
    ]

    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper
    mock_mapper.map_record.side_effect = [
        {
            "source": {"arxiv": {"arxiv_id": "1234.5678"}},
            "audit": {"last_updated_by_run_id": "run_1"},
        },
        {
            "source": {"arxiv": {"arxiv_id": "1234.5679"}},
            "audit": {"last_updated_by_run_id": "run_1"},
        },
    ]

    projected = [
        {
            "paper_id": "paper_1",
            "core_title": "title_1",
            "core_authors": ["Alice Smith"],
            "audit_job_id": "job_1",
        },
        {
            "paper_id": "paper_2",
            "core_title": "title_2",
            "core_authors": ["Bob Jones"],
            "audit_job_id": "job_1",
        },
        {
            "paper_id": "paper_3",
            "core_title": "title_3",
            "core_authors": ["Carol White"],
            "audit_job_id": "job_1",
        },
    ]

    batches = list(
        process_batch(
            projected_papers=projected,
            job_id="job_1",
            run_id="run_1",
            batch_size=10,
        )
    )

    assert len(batches) == 1
    assert len(batches[0]["domain_data"]) == 2
    assert len(batches[0]["raw_responses"]) == 2
    assert batches[0]["interrupted"] is True
    assert len(batches[0]["errors"]) == 0
    assert mock_matcher.match.call_count == 3
    assert mock_mapper.map_record.call_count == 2
    assert batches[0]["domain_data"][0]["paper_id"] == "paper_1"
    assert batches[0]["domain_data"][1]["paper_id"] == "paper_2"


@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMapper")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMatcher")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivClient")
def test_worker_handles_mapper_validation_error(
    mock_client_cls, mock_matcher_cls, mock_mapper_cls
):
    """Mapper ValidationError is caught → error appended → batch continues."""
    import pydantic
    from pydantic import BaseModel

    # Create a real pydantic.ValidationError for the mock to raise
    try:

        class _DummyModel(BaseModel):
            x: int

        _DummyModel(x="not_an_int")  # type: ignore[arg-type]
    except pydantic.ValidationError as e:
        mapper_validation_error = e

    del mock_client_cls
    mock_matcher = MagicMock()
    mock_matcher_cls.return_value = mock_matcher
    mock_matcher.match.return_value = {
        "match_status": "MATCHED",
        "candidate": {"short_id": "1234.5678v1"},
        "scores": {"final_score": 1.0},
        "strategy_used": "test",
    }

    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper
    # First: success, Second: ValidationError, Third: success
    mock_mapper.map_record.side_effect = [
        {
            "source": {"arxiv": {"arxiv_id": "1234.5678"}},
            "audit": {"last_updated_by_run_id": "run_1"},
        },
        mapper_validation_error,
        {
            "source": {"arxiv": {"arxiv_id": "1234.5680"}},
            "audit": {"last_updated_by_run_id": "run_1"},
        },
    ]

    projected = [
        {
            "paper_id": "paper_1",
            "core_title": "title_1",
            "core_authors": ["Alice Smith"],
            "audit_job_id": "job_1",
        },
        {
            "paper_id": "paper_2",
            "core_title": "title_2",
            "core_authors": ["Bob Jones"],
            "audit_job_id": "job_1",
        },
        {
            "paper_id": "paper_3",
            "core_title": "title_3",
            "core_authors": ["Carol White"],
            "audit_job_id": "job_1",
        },
    ]

    batches = list(
        process_batch(
            projected_papers=projected,
            job_id="job_1",
            run_id="run_1",
            batch_size=10,
        )
    )

    assert len(batches) == 1
    # paper_1 and paper_3 succeed, paper_2 fails
    assert len(batches[0]["domain_data"]) == 2
    assert len(batches[0]["raw_responses"]) == 2
    assert len(batches[0]["errors"]) == 1
    assert batches[0]["errors"][0]["paper_id"] == "paper_2"
    assert batches[0]["errors"][0]["error_code"] == "MAPPER_VALIDATION"
    assert isinstance(batches[0]["errors"][0]["error"], pydantic.ValidationError)
    assert mock_mapper.map_record.call_count == 3


@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMapper")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMatcher")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivClient")
def test_worker_includes_errors_key_in_all_yields(
    mock_client_cls, mock_matcher_cls, mock_mapper_cls
):
    """All yield dicts include the errors key, even when empty."""
    del mock_client_cls
    mock_matcher = MagicMock()
    mock_matcher_cls.return_value = mock_matcher
    mock_matcher.match.return_value = {
        "match_status": "NOT_FOUND",
        "candidate": None,
        "scores": None,
        "strategy_used": None,
    }

    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper
    mock_mapper.map_record.return_value = {
        "source": {"arxiv_match_details": {"match_status": "NOT_FOUND"}},
        "audit": {"last_updated_by_run_id": "run_1"},
    }

    projected = [
        {
            "paper_id": f"paper_{idx}",
            "core_title": f"title_{idx}",
            "core_authors": ["Alice Smith"],
            "audit_job_id": "job_1",
        }
        for idx in range(25)
    ]

    batches = list(
        process_batch(
            projected_papers=projected,
            job_id="job_1",
            run_id="run_1",
            batch_size=10,
        )
    )

    assert len(batches) == 3
    for batch in batches:
        assert "errors" in batch
        assert len(batch["errors"]) == 0


@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMapper")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivMatcher")
@patch("skg_pipeline.modules.stage2_secondary.arxiv_enrichment.worker.ArXivClient")
def test_worker_routes_non_rate_limit_matcher_errors_to_errors(
    mock_client_cls, mock_matcher_cls, mock_mapper_cls
):
    """Non-ArxivRateLimitExceededError matcher errors should be routed to errors[]."""
    del mock_client_cls
    mock_matcher = MagicMock()
    mock_matcher_cls.return_value = mock_matcher
    # First paper succeeds, second has generic matcher error, third succeeds
    mock_matcher.match.side_effect = [
        {
            "match_status": "MATCHED",
            "candidate": {"short_id": "1234.5678v1"},
            "scores": {"final_score": 1.0},
            "strategy_used": "test",
        },
        {
            "match_status": "ERROR",
            "candidate": None,
            "scores": {
                "error": "HTTP 400: Bad request",
                "_exception": ValueError("HTTP 400: Bad request"),
            },
            "strategy_used": None,
        },
        {
            "match_status": "MATCHED",
            "candidate": {"short_id": "1234.5680v1"},
            "scores": {"final_score": 1.0},
            "strategy_used": "test",
        },
    ]

    mock_mapper = MagicMock()
    mock_mapper_cls.return_value = mock_mapper
    mock_mapper.map_record.side_effect = [
        {
            "source": {"arxiv": {"arxiv_id": "1234.5678"}},
            "audit": {"last_updated_by_run_id": "run_1"},
        },
        {
            "source": {"arxiv": {"arxiv_id": "1234.5680"}},
            "audit": {"last_updated_by_run_id": "run_1"},
        },
    ]

    projected = [
        {
            "paper_id": "paper_1",
            "core_title": "title_1",
            "core_authors": ["Alice Smith"],
            "audit_job_id": "job_1",
        },
        {
            "paper_id": "paper_2",
            "core_title": "title_2",
            "core_authors": ["Bob Jones"],
            "audit_job_id": "job_1",
        },
        {
            "paper_id": "paper_3",
            "core_title": "title_3",
            "core_authors": ["Carol White"],
            "audit_job_id": "job_1",
        },
    ]

    batches = list(
        process_batch(
            projected_papers=projected,
            job_id="job_1",
            run_id="run_1",
            batch_size=10,
        )
    )

    assert len(batches) == 1
    # paper_1 and paper_3 succeed, paper_2 has matcher error
    assert len(batches[0]["domain_data"]) == 2
    assert len(batches[0]["raw_responses"]) == 2
    assert len(batches[0]["errors"]) == 1
    assert batches[0]["errors"][0]["paper_id"] == "paper_2"
    assert batches[0]["errors"][0]["error_code"] == "MATCHER_ERROR"
    assert batches[0]["errors"][0]["match_status"] == "ERROR"
    assert isinstance(batches[0]["errors"][0]["error"], ValueError)
    assert str(batches[0]["errors"][0]["error"]) == "HTTP 400: Bad request"
    # Mapper should not have been called for the errored paper
    assert mock_mapper.map_record.call_count == 2
    assert mock_matcher.match.call_count == 3
    # Verify the errored paper was NOT mapped
    mapped_papers = [d["paper_id"] for d in batches[0]["domain_data"]]
    assert "paper_2" not in mapped_papers
    assert mapped_papers == ["paper_1", "paper_3"]
