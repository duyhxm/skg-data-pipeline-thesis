from skg_pipeline.modules.stage2_secondary.arxiv_enrichment.mapper import ArXivMapper


def test_arxiv_id_and_version_extraction():
    mapper = ArXivMapper()
    result = mapper.map_record(
        match_result={
            "match_status": "MATCHED",
            "candidate": {
                "short_id": "2104.02341v3",
                "entry_id": "http://arxiv.org/abs/2104.02341v3",
                "pdf_url": "http://arxiv.org/pdf/2104.02341v3",
                "categories": ["cs.AI"],
                "primary_category": "cs.AI",
            },
            "scores": {
                "title_similarity": 1.0,
                "author_similarity": 1.0,
                "final_score": 1.0,
            },
            "strategy_used": "exact_title_and_first_author",
        },
        job_id="job_1",
        run_id="run_1",
        paper_id="paper_1",
    )

    assert result["source"].arxiv is not None
    assert result["source"].arxiv.arxiv_id == "2104.02341"
    assert result["source"].arxiv.latest_version == 3


def test_category_name_resolution():
    mapper = ArXivMapper()
    result = mapper.map_record(
        match_result={
            "match_status": "MATCHED",
            "candidate": {
                "short_id": "2104.02341v1",
                "entry_id": "http://arxiv.org/abs/2104.02341v1",
                "primary_category": "cs.AI",
                "categories": ["cs.AI", "cs.NEW"],
                "pdf_url": None,
            },
            "scores": {
                "title_similarity": 0.9,
                "author_similarity": 0.8,
                "final_score": 0.87,
            },
            "strategy_used": "fuzzy_title_and_first_author",
        },
        job_id="job_1",
        run_id="run_1",
        paper_id="paper_2",
    )

    assert result["source"].arxiv is not None
    assert result["source"].arxiv.primary_category.code == "cs.AI"
    assert result["source"].arxiv.primary_category.name == "Artificial Intelligence"
    assert [item.name for item in result["source"].arxiv.categories] == [
        "Artificial Intelligence",
        "cs.NEW",
    ]


def test_not_found_produces_no_arxiv_data():
    mapper = ArXivMapper()
    result = mapper.map_record(
        match_result={
            "match_status": "NOT_FOUND",
            "candidate": None,
            "scores": None,
            "strategy_used": None,
        },
        job_id="job_9",
        run_id="run_9",
        paper_id="paper_9",
    )

    assert result["source"].arxiv is None
    assert result["source"].arxiv_match_details is not None
    assert result["source"].arxiv_match_details.match_status == "NOT_FOUND"


def test_mapper_preserves_existing_source_raw_references():
    mapper = ArXivMapper()
    result = mapper.map_record(
        match_result={
            "match_status": "NOT_FOUND",
            "candidate": None,
            "scores": None,
            "strategy_used": None,
        },
        job_id="job_1",
        run_id="run_1",
        paper_id="paper_1",
        existing_raw_references={"openreview_collection": "api_openreview_abc"},
    )

    assert result["source"].raw_references["openreview_collection"] == "api_openreview_abc"
    assert result["source"].raw_references["arxiv_enrichment"] == "api_arxiv_job_1_paper_1"
