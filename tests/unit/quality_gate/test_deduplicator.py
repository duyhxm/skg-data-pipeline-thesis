from unittest.mock import Mock

from skg_pipeline.contracts.models.enums import QCIssueSeverityEnum
from skg_pipeline.modules.stage3_quality_gate.quality_assurance.deduplicator import (
    EXTERNAL_DUP_RULE_ID,
    INTERNAL_DUP_RULE_ID,
    Deduplicator,
    compute_dedup_key,
)


def test_compute_dedup_key_normalizes_case_spacing_and_author_order():
    key_a = compute_dedup_key(
        "  A   Study On  Graph Learning  ",
        [" Alice   Smith ", "Bob Lee"],
    )
    key_b = compute_dedup_key(
        "a study on graph learning",
        ["bob lee", "alice smith"],
    )

    assert key_a == key_b


def test_external_lookup_uses_single_bulk_in_query_and_tags_non_self_dupes():
    batch = [
        {
            "paper_id": "paper-a",
            "core": {"title": "Graph Foundation Models", "authors": ["Alice", "Bob"]},
            "governance": {"qc_issues": []},
        },
        {
            "paper_id": "paper-b",
            "core": {"title": "Graph Foundation Models", "authors": ["Bob", "Alice"]},
            "governance": {"qc_issues": []},
        },
        {
            "paper_id": "paper-c",
            "core": {"title": "Different Paper", "authors": ["Carol"]},
            "governance": {"qc_issues": []},
        },
    ]
    external_key = compute_dedup_key("Graph Foundation Models", ["Alice", "Bob"])
    repo = Mock()
    repo.find_many_cursor.return_value = [
        {"paper_id": "existing-paper", "dedup_key": external_key},
        {"paper_id": "paper-a", "dedup_key": external_key},
    ]
    deduplicator = Deduplicator(
        paper_repo=repo,
        rule_configs={
            INTERNAL_DUP_RULE_ID: {"enabled": False},
            EXTERNAL_DUP_RULE_ID: {"enabled": True, "severity": "ERROR"},
        },
    )

    result = deduplicator.process_batch(batch)

    repo.find_many_cursor.assert_called_once()
    called_filter = repo.find_many_cursor.call_args.args[0]
    called_projection = repo.find_many_cursor.call_args.kwargs["projection"]
    assert called_projection == ["paper_id", "dedup_key"]
    assert set(called_filter["dedup_key"]["$in"]) == {paper["dedup_key"] for paper in result}

    issues_a = result[0]["governance"]["qc_issues"]
    issues_b = result[1]["governance"]["qc_issues"]
    issues_c = result[2]["governance"]["qc_issues"]

    assert issues_a == []
    assert len(issues_b) == 1
    assert issues_b[0].rule_id == EXTERNAL_DUP_RULE_ID
    assert issues_b[0].severity == QCIssueSeverityEnum.ERROR
    assert issues_c == []
