from __future__ import annotations

import logging

import pytest

from skg_pipeline.contracts.models.paper_blocks.affiliations import (
    AuthorAffiliationLink,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_matching import (
    AffiliationMatchingWorker,
)

LOGGER_NAME = (
    "skg_pipeline.modules.stage5_semantic_extraction.affiliation_matching.worker"
)


def _author(
    name: str,
    *,
    affiliation_id_refs: list[str] | None = None,
    author_id: str | None = None,
) -> dict:
    payload = {"name": name}
    if affiliation_id_refs is not None:
        payload["affiliation_id_refs"] = affiliation_id_refs
    if author_id is not None:
        payload["author_id"] = author_id
    return payload


def _affiliation(country: str | None) -> dict:
    return {"parsed": {"country": country}}


def test_match_runs_full_cascade_and_returns_contract_compatible_links(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker = AffiliationMatchingWorker(
        fuzzy_threshold=0.85,
        positional_confidence=0.6,
        positional_min_similarity=0.5,
    )
    extracted_authors = [
        _author("Alice Johnson", affiliation_id_refs=["aff-1"]),
        _author("Bob Smith", affiliation_id_refs=["aff-2"]),
        _author("José García", affiliation_id_refs=["aff-3"]),
        _author("John Smyth", affiliation_id_refs=["aff-4"]),
        _author("M. Lee", affiliation_id_refs=["aff-5"]),
    ]
    extracted_affiliations = {
        "aff-1": _affiliation("United States"),
        "aff-2": _affiliation("United Kingdom"),
        "aff-3": _affiliation("Spain"),
        "aff-4": _affiliation("Canada"),
        "aff-5": _affiliation("Korea"),
    }
    core_authors = [
        _author("Alice Johnson", author_id="core-1"),
        _author("Bob Smith", author_id="core-2"),
        _author("Jose Garcia", author_id="core-3"),
        _author("John Smith", author_id="core-4"),
        _author("Mary Ann Lee", author_id="core-5"),
    ]

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        links = worker.match(
            extracted_authors=extracted_authors,
            extracted_affiliations=extracted_affiliations,
            core_authors=core_authors,
            paper_id="paper-001",
        )

    assert [(link["author_id"], link["raw_affiliation_id"]) for link in links] == [
        ("core-1", "aff-1"),
        ("core-2", "aff-2"),
        ("core-3", "aff-3"),
        ("core-4", "aff-4"),
        ("core-5", "aff-5"),
    ]
    assert [link["author_matching_strategy"] for link in links] == [
        "exact_match",
        "exact_match",
        "exact_match",
        "fuzzy_match",
        "positional_heuristic",
    ]
    assert links[0]["author_match_confidence"] == 1.0
    assert links[3]["author_match_confidence"] >= 0.85
    assert links[4]["author_match_confidence"] == 0.6
    for link in links:
        AuthorAffiliationLink.model_validate(link)

    exact_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None)
        == "stage5_affiliation_matching_exact_applied"
    )
    fuzzy_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None)
        == "stage5_affiliation_matching_fuzzy_applied"
    )
    positional_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None)
        == "stage5_affiliation_matching_positional_applied"
    )
    completed_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None)
        == "stage5_affiliation_matching_completed"
    )

    assert exact_event.matched_count == 3
    assert fuzzy_event.matched_count == 1
    assert positional_event.matched_count == 1
    assert completed_event.paper_id == "paper-001"
    assert completed_event.matched_count == 5
    assert completed_event.unmatched_count == 0


def test_match_returns_empty_for_empty_extracted_authors() -> None:
    worker = AffiliationMatchingWorker()

    links = worker.match(
        extracted_authors=[],
        extracted_affiliations={"aff-1": _affiliation("US")},
        core_authors=[_author("Alice Johnson", author_id="core-1")],
        paper_id="paper-empty-extracted",
    )

    assert links == []


def test_match_warns_but_does_not_raise_when_core_authors_are_empty(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker = AffiliationMatchingWorker()

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        links = worker.match(
            extracted_authors=[_author("Alice Example", affiliation_id_refs=["aff-1"])],
            extracted_affiliations={"aff-1": _affiliation("US")},
            core_authors=[],
            paper_id="paper-empty-core",
        )

    assert links == []
    warning_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None)
        == "stage5_affiliation_matching_unmatched_authors"
    )
    assert warning_event.paper_id == "paper-empty-core"
    assert warning_event.unmatched_names == ["Alice Example"]


def test_match_warns_for_unmatched_authors_with_unequal_counts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker = AffiliationMatchingWorker()

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        links = worker.match(
            extracted_authors=[
                _author("Alice Example", affiliation_id_refs=["aff-1"]),
                _author("Bob Example", affiliation_id_refs=["aff-2"]),
            ],
            extracted_affiliations={
                "aff-1": _affiliation("US"),
                "aff-2": _affiliation("Canada"),
            },
            core_authors=[_author("Alice Example", author_id="core-1")],
            paper_id="paper-extra-author",
        )

    assert len(links) == 1
    assert links[0]["author_id"] == "core-1"
    assert links[0]["raw_affiliation_id"] == "aff-1"
    warning_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None)
        == "stage5_affiliation_matching_unmatched_authors"
    )
    assert warning_event.unmatched_names == ["Bob Example"]


def test_match_supports_single_author_exact_match() -> None:
    worker = AffiliationMatchingWorker()

    links = worker.match(
        extracted_authors=[_author("Solo Author", affiliation_id_refs=["aff-1"])],
        extracted_affiliations={"aff-1": _affiliation("France")},
        core_authors=[_author("Solo Author", author_id="core-1")],
        paper_id="paper-single-author",
    )

    assert len(links) == 1
    assert links[0]["author_id"] == "core-1"
    assert links[0]["author_matching_strategy"] == "exact_match"
    AuthorAffiliationLink.model_validate(links[0])


def test_match_creates_one_link_per_affiliation_reference() -> None:
    worker = AffiliationMatchingWorker()

    links = worker.match(
        extracted_authors=[
            _author("Alice Example", affiliation_id_refs=["aff-1", "aff-2"])
        ],
        extracted_affiliations={
            "aff-1": _affiliation("US"),
            "aff-2": _affiliation("Canada"),
        },
        core_authors=[_author("Alice Example", author_id="core-1")],
        paper_id="paper-multi-aff",
    )

    assert [(link["author_id"], link["raw_affiliation_id"]) for link in links] == [
        ("core-1", "aff-1"),
        ("core-1", "aff-2"),
    ]
    for link in links:
        AuthorAffiliationLink.model_validate(link)


def test_match_warns_when_affiliation_reference_is_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker = AffiliationMatchingWorker()

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        links = worker.match(
            extracted_authors=[
                _author("Alice Example", affiliation_id_refs=["aff-1", "aff-missing"])
            ],
            extracted_affiliations={
                "aff-1": _affiliation("US"),
            },
            core_authors=[_author("Alice Example", author_id="core-1")],
            paper_id="paper-missing-aff-ref",
        )

    assert [(link["author_id"], link["raw_affiliation_id"]) for link in links] == [
        ("core-1", "aff-1"),
    ]
    warning_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None)
        == "stage5_affiliation_matching_missing_affiliation_refs"
    )
    assert warning_event.missing_ref_count == 1
    assert warning_event.missing_refs == [
        {
            "extracted_author_index": 0,
            "author_name": "Alice Example",
            "missing_affiliation_id": "aff-missing",
        }
    ]


def test_match_returns_empty_when_nothing_matches(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker = AffiliationMatchingWorker()

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        links = worker.match(
            extracted_authors=[_author("Totally Different", affiliation_id_refs=["aff-1"])],
            extracted_affiliations={"aff-1": _affiliation("US")},
            core_authors=[_author("Alice Example", author_id="core-1")],
            paper_id="paper-no-match",
        )

    assert links == []
    warning_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None)
        == "stage5_affiliation_matching_unmatched_authors"
    )
    completed_event = next(
        record
        for record in caplog.records
        if getattr(record, "event", None)
        == "stage5_affiliation_matching_completed"
    )
    assert warning_event.unmatched_names == ["Totally Different"]
    assert completed_event.matched_count == 0
    assert completed_event.unmatched_count == 1


def test_match_does_not_mutate_extracted_affiliations_payload() -> None:
    worker = AffiliationMatchingWorker()
    extracted_affiliations = {"aff-1": _affiliation("US")}
    extracted_authors = [_author("Alice Johnson", affiliation_id_refs=["aff-1"])]
    core_authors = [_author("Alice Johnson", author_id="core-1")]

    worker.match(
        extracted_authors=extracted_authors,
        extracted_affiliations=extracted_affiliations,
        core_authors=core_authors,
        paper_id="paper-no-mutate",
    )

    assert extracted_affiliations == {"aff-1": _affiliation("US")}
