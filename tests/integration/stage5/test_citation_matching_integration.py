"""Integration tests for CitationMatchingWorkflow.

Tests the full citation matching pipeline end-to-end using an in-memory
PaperRepository that follows the same patterns established by the
affiliation matching integration tests.

If a real MongoDB is available, these tests may be extended with real
database fixtures, but the in-memory pattern captures the full
orchestration logic: corpus loading, dual-index matcher construction,
target query selection, matching cascade execution, bulk write, and
audit timestamp updates.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest

from skg_pipeline.app.workflows.stage5_semantic_extraction.citation_matching_flow import (
    CitationMatchingWorkflow,
)
from skg_pipeline.contracts.models.paper_blocks.citations import ResolvedCitation


# ── In-Memory Repository ────────────────────────────────────────────────────


class InMemoryPaperRepo:
    """In-memory PaperRepository for citation matching integration tests.

    Supports ``find_projections`` (corpus loading), ``find_projection_page``
    (paginated target selection with ``_id``-based cursor), and
    ``bulk_patch_blocks`` (document mutation).  Always includes ``_id`` in
    projections (mirrors MongoDB behaviour) since the workflow relies on it
    for pagination.
    """

    def __init__(self, papers: list[dict[str, Any]]) -> None:
        self._papers: dict[str, dict[str, Any]] = {}
        self._by_id: dict[int, dict[str, Any]] = {}
        self.patch_calls: list[list[dict[str, Any]]] = []

        for i, paper in enumerate(papers):
            doc = deepcopy(paper)
            doc["_id"] = i + 1
            self._papers[doc["paper_id"]] = doc
            self._by_id[i + 1] = doc

    # ── query helpers ──────────────────────────────────────────────────

    @staticmethod
    def _resolve_path(document: dict[str, Any], dotted_path: str) -> tuple[bool, Any]:
        current: Any = document
        for part in dotted_path.split("."):
            if not isinstance(current, dict) or part not in current:
                return False, None
            current = current[part]
        return True, current

    @staticmethod
    def _matches_condition(exists: bool, value: Any, condition: Any) -> bool:
        if not isinstance(condition, dict):
            return exists and value == condition
        if "$gt" in condition:
            return exists and value > condition["$gt"]
        if "$ne" in condition:
            # $ne matches when field doesn't exist or value != condition value
            if not exists:
                return True  # MongoDB: $ne matches absent keys
            return value != condition["$ne"]
        if "$exists" in condition:
            return exists is condition["$exists"]
        if "$or" in condition:
            return False  # handled by _matches_query
        raise AssertionError(f"Unsupported query condition in test: {condition}")

    @classmethod
    def _matches_query(cls, document: dict[str, Any], query: dict[str, Any]) -> bool:
        for key, condition in query.items():
            if key == "$or":
                if not any(cls._matches_query(document, branch) for branch in condition):
                    return False
                continue
            exists, value = cls._resolve_path(document, key)
            if not cls._matches_condition(exists, value, condition):
                return False
        return True

    @staticmethod
    def _set_dotted(document: dict[str, Any], dotted_path: str, value: Any) -> None:
        current = document
        parts = dotted_path.split(".")
        for part in parts[:-1]:
            current = current.setdefault(part, {})
        current[parts[-1]] = value

    @staticmethod
    def _project(document: dict[str, Any], fields: list[str]) -> dict[str, Any]:
        projected: dict[str, Any] = {"_id": document["_id"]}
        for field in fields:
            exists, value = InMemoryPaperRepo._resolve_path(document, field)
            if exists:
                InMemoryPaperRepo._set_dotted(projected, field, deepcopy(value))
        return projected

    # ── repository interface ───────────────────────────────────────────

    def find_projections(
        self,
        *,
        query_filter: dict[str, Any],
        fields: list[str],
        batch_size: int,
    ) -> list[dict[str, Any]]:
        return [
            self._project(paper, fields)
            for paper in self._papers.values()
            if self._matches_query(paper, query_filter)
        ]

    def find_projection_page(
        self,
        query_filter: dict[str, Any],
        fields: list[str],
        page_size: int,
        last_seen_id: Any | None = None,
    ) -> list[dict[str, Any]]:
        effective_filter = dict(query_filter)
        if last_seen_id is not None:
            effective_filter["_id"] = {"$gt": last_seen_id}

        matching = [
            paper
            for paper in self._papers.values()
            if self._matches_query(paper, effective_filter)
        ]
        matching.sort(key=lambda p: p["_id"])
        limit = max(1, int(page_size))
        return [self._project(paper, fields) for paper in matching[:limit]]

    def bulk_patch_blocks(
        self,
        patches: list[dict[str, Any]],
        upsert_core: bool = False,
    ) -> None:
        self.patch_calls.append(deepcopy(patches))
        for patch in patches:
            paper = self._papers[patch["paper_id"]]
            for dotted_path, value in patch["blocks"].items():
                self._set_dotted(paper, dotted_path, deepcopy(value))

    def get_paper(self, paper_id: str) -> dict[str, Any]:
        return deepcopy(self._papers[paper_id])


# ── Helpers ─────────────────────────────────────────────────────────────────


def _make_runtime_config() -> MagicMock:
    """Build a mock RuntimeConfig with NeurIPS internal_venues."""
    runtime_config = MagicMock()
    runtime_config.stages.semantic.citation_matching.model_dump.return_value = {
        "enabled": True,
        "batch_size": 200,
        "internal_venues": {
            "neurips": {
                "match_keywords": [
                    "neurips",
                    "nips",
                    "advances in neural information processing systems",
                    "neural information processing systems",
                ],
                "match_mode": "word_boundary",
            },
        },
        "title_weight": 0.7,
        "author_weight": 0.3,
        "title_min_threshold": 0.75,
        "author_min_threshold": 0.3,
        "final_score_threshold": 0.85,
        "ambiguous_margin": 0.03,
    }
    return runtime_config


def _make_audit_entry(job_id: str) -> dict[str, Any]:
    return {"job_id": job_id, "created_at": datetime.now(timezone.utc)}


def _make_core(
    title: str,
    authors: list[str],
    publication_year: int,
) -> dict[str, Any]:
    return {
        "title": title,
        "authors": authors,
        "publication_year": publication_year,
    }


def _make_source(arxiv_id: str | None = None) -> dict[str, Any]:
    source: dict[str, Any] = {}
    if arxiv_id:
        source["arxiv"] = {"arxiv_id": arxiv_id}
    else:
        source["arxiv"] = {}
    return source


def _make_bibliography(
    *,
    refs: list[dict[str, Any]] | None = None,
    reference_count: int | None = None,
) -> dict[str, Any]:
    if refs is None:
        refs = []
    count = reference_count if reference_count is not None else len(refs)
    return {
        "extracted_references": refs,
        "reference_count": count,
        "extracted_at": datetime.now(timezone.utc),
        "extraction_method": "grobid_citation_extraction_v1",
        "extraction_status": "complete",
    }


def _make_ref(
    *,
    reference_id: str,
    title: str | None = None,
    authors: list[str] | None = None,
    year: int | None = None,
    venue_name: str | None = None,
    arxiv_id: str | None = None,
) -> dict[str, Any]:
    return {
        "reference_id": reference_id,
        "audit_info": {
            "raw_text": title or "",
            "confidence": "High",
        },
        "paper_info": {
            "title": title,
            "authors": authors or [],
            "has_et_al": False,
            "year": year,
        },
        "venue": {
            "name": venue_name,
        },
        "identifiers": {
            "arxiv_id": arxiv_id,
        },
    }


# ── Tests ───────────────────────────────────────────────────────────────────


@pytest.mark.integration
@pytest.mark.slow
def test_full_matching_workflow() -> None:
    """Verify the full citation matching pipeline with realistic test data.

    - Corpus: 3 NeurIPS papers (A, B, C)
    - Targets: 2 papers with bibliography (D, E) + 1 paper with zero refs (F)
    - Ref 1 matches Paper A via exact arxiv_id (Step 1)
    - Ref 2 matches Paper B via fuzzy title+author (Step 2)
    - Ref 3 is pre-filtered as external venue (Step 0)
    - Paper F is skipped (reference_count == 0)
    """
    job_id = "test_job_cm_integration"

    # ── seed papers ────────────────────────────────────────────────────

    # Corpus papers (no bibliography — they are the matching targets)
    paper_a = {
        "paper_id": "p-2021-a",
        "audit": _make_audit_entry(job_id),
        "core": _make_core(
            title="Attention Is All You Need",
            authors=["Ashish Vaswani", "Noam Shazeer"],
            publication_year=2021,
        ),
        "source": _make_source(arxiv_id="1706.03762"),
    }
    paper_b = {
        "paper_id": "p-2021-b",
        "audit": _make_audit_entry(job_id),
        "core": _make_core(
            title="BERT: Pre-training of Deep Bidirectional Transformers",
            authors=["Jacob Devlin", "Ming-Wei Chang"],
            publication_year=2021,
        ),
        "source": _make_source(arxiv_id="1810.04805"),
    }
    paper_c = {
        "paper_id": "p-2022-c",
        "audit": _make_audit_entry(job_id),
        "core": _make_core(
            title="Generative Adversarial Networks",
            authors=["Ian Goodfellow", "Jean Pouget-Abadie"],
            publication_year=2022,
        ),
        "source": _make_source(arxiv_id=None),
    }

    # Target paper D — 2 references that should match Paper A and Paper B
    paper_d = {
        "paper_id": "p-2022-d",
        "audit": _make_audit_entry(job_id),
        "core": _make_core(
            title="some downstream paper",
            authors=["Alice Researcher"],
            publication_year=2022,
        ),
        "source": _make_source(arxiv_id=None),
        "citations": {
            "bibliography": _make_bibliography(
                refs=[
                    _make_ref(
                        reference_id="ref-1",
                        title="Attention Is All You Need",
                        arxiv_id="1706.03762",
                        venue_name="NeurIPS",
                    ),
                    _make_ref(
                        reference_id="ref-2",
                        title="BERT: Pre-training of Deep Bidirectional Transformers",
                        authors=["Jacob Devlin", "Ming-Wei Chang"],
                        year=2021,
                        venue_name="Advances in Neural Information Processing Systems",
                    ),
                ],
            ),
        },
    }

    # Target paper E — 1 external-venue reference → pre-filtered
    paper_e = {
        "paper_id": "p-2022-e",
        "audit": _make_audit_entry(job_id),
        "core": _make_core(
            title="another downstream paper",
            authors=["Bob Analyst"],
            publication_year=2022,
        ),
        "source": _make_source(arxiv_id=None),
        "citations": {
            "bibliography": _make_bibliography(
                refs=[
                    _make_ref(
                        reference_id="ref-3",
                        title="Some CVPR Paper",
                        year=2021,
                        venue_name="CVPR",
                    ),
                ],
            ),
        },
    }

    # Target paper F — zero references → skipped by query filter
    paper_f = {
        "paper_id": "p-2022-f",
        "audit": _make_audit_entry(job_id),
        "core": _make_core(
            title="empty bibliography paper",
            authors=["Charlie Null"],
            publication_year=2022,
        ),
        "source": _make_source(arxiv_id=None),
        "citations": {
            "bibliography": _make_bibliography(reference_count=0),
        },
    }

    paper_repo = InMemoryPaperRepo([paper_a, paper_b, paper_c, paper_d, paper_e, paper_f])

    workflow = CitationMatchingWorkflow(
        runtime_config=_make_runtime_config(),
        paper_repo=paper_repo,
    )

    # ── execute ────────────────────────────────────────────────────────

    result = workflow.execute(
        job_id=job_id,
        run_id="test-run-001",
        config={"execution_mode": "run"},
    )

    # ── assert: counts ─────────────────────────────────────────────────

    # Paper D (2 refs) + Paper E (1 external ref pre-filtered) = 2 processed
    # Paper F skipped by query filter (reference_count == 0)
    assert result["processed_count"] == 2, (
        f"Expected 2 processed (D, E), got {result['processed_count']}"
    )

    # ── assert: Paper D ────────────────────────────────────────────────

    saved_d = paper_repo.get_paper("p-2022-d")
    resolved_block_d = saved_d["citations"]["resolved_citations"]
    assert resolved_block_d["matched_count"] == 2, (
        f"Paper D should have 2 matches, got {resolved_block_d['matched_count']}"
    )

    matched_paper_ids = {
        c["matched_paper_id"] for c in resolved_block_d["resolved_citations"]
    }
    assert matched_paper_ids == {"p-2021-a", "p-2021-b"}, (
        f"Expected matched_paper_ids ['p-2021-a', 'p-2021-b'], got {matched_paper_ids}"
    )

    # Ref 1 should be matched via exact arxiv_id (Step 1)
    ref1_match = next(
        c for c in resolved_block_d["resolved_citations"]
        if c["reference_id"] == "ref-1"
    )
    assert ref1_match["matched_paper_id"] == "p-2021-a"
    assert ref1_match["match_confidence"] == 1.0
    assert ref1_match["matching_strategy"] == "exact_identifier"

    # Ref 2 should be matched via fuzzy title+author (Step 2)
    ref2_match = next(
        c for c in resolved_block_d["resolved_citations"]
        if c["reference_id"] == "ref-2"
    )
    assert ref2_match["matched_paper_id"] == "p-2021-b"
    assert ref2_match["matching_strategy"] == "fuzzy_title_author"
    assert ref2_match["match_confidence"] > 0.85  # above final_score_threshold

    # ── assert: Paper E — all refs pre-filtered ────────────────────────

    saved_e = paper_repo.get_paper("p-2022-e")
    resolved_block_e = saved_e["citations"]["resolved_citations"]
    assert resolved_block_e["matched_count"] == 0, (
        f"Paper E should have 0 matches (external venue), got {resolved_block_e['matched_count']}"
    )
    assert resolved_block_e["resolved_citations"] == []

    # ── assert: Paper F — not touched ──────────────────────────────────

    saved_f = paper_repo.get_paper("p-2022-f")
    assert "resolved_citations" not in saved_f.get("citations", {}), (
        "Paper F should not have resolved_citations (skipped by query filter)"
    )

    # ── assert: audit timestamps ───────────────────────────────────────

    for paper_id in ("p-2022-d", "p-2022-e"):
        saved = paper_repo.get_paper(paper_id)
        assert "last_updated_at" in saved.get("audit", {}), (
            f"audit.last_updated_at missing for {paper_id}"
        )
        assert saved["audit"]["last_updated_by_run_id"] == "test-run-001", (
            f"audit.last_updated_by_run_id mismatch for {paper_id}"
        )
        # Verify timestamp is set (datetime object or ISO string)
        audited_at = saved["audit"]["last_updated_at"]
        if isinstance(audited_at, str):
            datetime.fromisoformat(audited_at)
        elif isinstance(audited_at, datetime):
            pass  # already a datetime — valid
        else:
            raise AssertionError(f"Unexpected last_updated_at type: {type(audited_at)}")

    # ── assert: control-plane writes ────────────────────────────
    for paper_id in ("p-2022-d", "p-2022-e"):
        saved = paper_repo.get_paper(paper_id)
        assert saved.get("governance", {}).get("module_completion", {}).get("citation_matching") is True, (
            f"module_completion.citation_matching should be True for {paper_id}"
        )

    # ── assert: ResolvedCitation models validate ───────────────────────

    for paper_id in ("p-2022-d",):
        saved = paper_repo.get_paper(paper_id)
        for rc in saved["citations"]["resolved_citations"]["resolved_citations"]:
            ResolvedCitation.model_validate(rc)


@pytest.mark.integration
@pytest.mark.slow
def test_reprocess_workflow() -> None:
    """Verify that ``reprocess`` overwrites stale resolved_citations blocks.

    In reprocess mode, the query filter removes the ``$or`` clause that
    normally skips already-matched papers.  Every paper with
    ``reference_count > 0`` is selected regardless of existing matches.
    """
    job_id = "test_job_cm_integration"

    # ── seed: one corpus paper + one target with stale matches ─────────

    corpus_paper = {
        "paper_id": "p-2021-x",
        "audit": _make_audit_entry(job_id),
        "core": _make_core(
            title="Deep Learning Basics",
            authors=["Anh Nguyen"],
            publication_year=2021,
        ),
        "source": _make_source(arxiv_id="1901.00001"),
    }

    target_paper = {
        "paper_id": "p-2022-y",
        "audit": _make_audit_entry(job_id),
        "core": _make_core(
            title="Reference Paper",
            authors=["Bob Writer"],
            publication_year=2022,
        ),
        "source": _make_source(arxiv_id=None),
        "citations": {
            "bibliography": _make_bibliography(
                refs=[
                    _make_ref(
                        reference_id="ref-stale",
                        title="Deep Learning Basics",
                        arxiv_id="1901.00001",
                        venue_name="NeurIPS",
                    ),
                ],
            ),
            # Pre-existing stale data that should be overwritten
            "resolved_citations": {
                "resolved_citations": [
                    {
                        "matched_paper_id": "p-wrong-id",
                        "reference_id": "ref-stale",
                        "match_confidence": 0.55,
                        "matching_strategy": "legacy_v0",
                        "matched_at": "2020-01-01T00:00:00+00:00",
                        "is_ambiguous": False,
                    }
                ],
                "matched_count": 1,
                "resolved_at": "2020-01-01T00:00:00+00:00",
                "resolution_method": "legacy_v0",
            },
        },
    }

    paper_repo = InMemoryPaperRepo([corpus_paper, target_paper])

    workflow = CitationMatchingWorkflow(
        runtime_config=_make_runtime_config(),
        paper_repo=paper_repo,
    )

    # ── execute in reprocess mode ──────────────────────────────────────

    result = workflow.execute(
        job_id=job_id,
        run_id="test-run-002",
        config={"execution_mode": "reprocess"},
    )

    assert result["processed_count"] == 1, (
        f"Expected 1 processed in reprocess, got {result['processed_count']}"
    )

    # ── assert: stale data overwritten ─────────────────────────────────

    saved = paper_repo.get_paper("p-2022-y")
    resolved_block = saved["citations"]["resolved_citations"]

    assert resolved_block["matched_count"] == 1, (
        f"Expected 1 match after reprocess, got {resolved_block['matched_count']}"
    )

    stale_citation = resolved_block["resolved_citations"][0]
    assert stale_citation["matched_paper_id"] == "p-2021-x", (
        f"Expected p-2021-x, got {stale_citation['matched_paper_id']}"
    )
    assert stale_citation["matching_strategy"] == "exact_identifier"
    assert stale_citation["match_confidence"] == 1.0
    # The resolution method should be the v1 method, not the stale legacy_v0
    assert resolved_block["resolution_method"] == "gestalt_citation_matching_v1"

    # ── assert: control-plane writes ────────────────────────────
    assert saved.get("governance", {}).get("module_completion", {}).get("citation_matching") is True, (
        "module_completion.citation_matching should be True for p-2022-y"
    )

    # ── assert: audit updated ──────────────────────────────────────────

    assert saved["audit"]["last_updated_by_run_id"] == "test-run-002"
    audited_at = saved["audit"]["last_updated_at"]
    if isinstance(audited_at, str):
        datetime.fromisoformat(audited_at)
    elif isinstance(audited_at, datetime):
        pass
    else:
        raise AssertionError(f"Unexpected last_updated_at type: {type(audited_at)}")
    ResolvedCitation.model_validate(stale_citation)


@pytest.mark.integration
@pytest.mark.slow
def test_empty_corpus_is_no_op() -> None:
    """Workflow should complete successfully even when no corpus papers exist."""
    job_id = "test_job_cm_empty"

    target_paper = {
        "paper_id": "p-empty-tgt",
        "audit": _make_audit_entry(job_id),
        "core": _make_core(
            title="target with no corpus",
            authors=["Tester"],
            publication_year=2023,
        ),
        "source": _make_source(arxiv_id=None),
        "citations": {
            "bibliography": _make_bibliography(
                refs=[
                    _make_ref(
                        reference_id="ref-orphan",
                        title="Nonexistent Paper",
                        venue_name="NeurIPS",
                    ),
                ],
            ),
        },
    }

    paper_repo = InMemoryPaperRepo([target_paper])

    workflow = CitationMatchingWorkflow(
        runtime_config=_make_runtime_config(),
        paper_repo=paper_repo,
    )

    result = workflow.execute(
        job_id=job_id,
        run_id="test-run-003",
        config={"execution_mode": "run"},
    )

    # Target fetched, processed, but no matches found
    assert result["processed_count"] == 1
    saved = paper_repo.get_paper("p-empty-tgt")
    assert saved["citations"]["resolved_citations"]["matched_count"] == 0

    # ── assert: control-plane writes ────────────────────────────
    assert saved.get("governance", {}).get("module_completion", {}).get("citation_matching") is True, (
        "module_completion.citation_matching should be True for p-empty-tgt"
    )


@pytest.mark.integration
@pytest.mark.slow
def test_reprocess_rollback_compatibility() -> None:
    """Reprocess correctly selects a paper whose resolved_citations was rolled back.

    After a rollback operation, the ``resolved_citations`` block is unset
    from MongoDB.  The reprocess query filter does NOT require
    ``resolved_citations`` to exist — it only checks
    ``reference_count > 0``.  This test verifies that compatibility.
    """
    job_id = "test_job_cm_rb"

    corpus_paper = {
        "paper_id": "p-rb-c1",
        "audit": _make_audit_entry(job_id),
        "core": _make_core(
            title="Rollback Corpus",
            authors=["Alice RB"],
            publication_year=2021,
        ),
        "source": _make_source(arxiv_id="2001.09999"),
    }

    # Target where resolved_citations has been rolled back (field unset)
    target_paper = {
        "paper_id": "p-rb-t1",
        "audit": _make_audit_entry(job_id),
        "core": _make_core(
            title="Rollback Target",
            authors=["Bob RB"],
            publication_year=2022,
        ),
        "source": _make_source(arxiv_id=None),
        "citations": {
            "bibliography": _make_bibliography(
                refs=[
                    _make_ref(
                        reference_id="ref-rb-1",
                        title="Rollback Corpus",
                        arxiv_id="2001.09999",
                        venue_name="NeurIPS",
                    ),
                ],
            ),
        },
        # NOTE: NO resolved_citations block at all (simulates rollback)
    }

    paper_repo = InMemoryPaperRepo([corpus_paper, target_paper])

    workflow = CitationMatchingWorkflow(
        runtime_config=_make_runtime_config(),
        paper_repo=paper_repo,
    )

    result = workflow.execute(
        job_id=job_id,
        run_id="test-run-rb",
        config={"execution_mode": "reprocess"},
    )

    assert result["processed_count"] == 1, (
        f"Rollback-compatible reprocess should process 1, got {result['processed_count']}"
    )

    saved = paper_repo.get_paper("p-rb-t1")
    resolved = saved["citations"]["resolved_citations"]
    assert resolved["matched_count"] == 1
    assert resolved["resolved_citations"][0]["matched_paper_id"] == "p-rb-c1"

    # ── assert: control-plane writes ────────────────────────────
    assert saved.get("governance", {}).get("module_completion", {}).get("citation_matching") is True, (
        "module_completion.citation_matching should be True for p-rb-t1"
    )


@pytest.mark.integration
@pytest.mark.slow
def test_disabled_short_circuit() -> None:
    """When enabled=False, workflow returns immediately without processing."""
    job_id = "test_job_cm_disabled"
    paper = {
        "paper_id": "p-disabled",
        "audit": _make_audit_entry(job_id),
        "core": _make_core("some paper", ["Author"], 2023),
        "source": _make_source(arxiv_id="2001.09999"),
        "citations": {
            "bibliography": _make_bibliography(reference_count=1),
        },
    }
    paper_repo = InMemoryPaperRepo([paper])
    workflow = CitationMatchingWorkflow(
        runtime_config=_make_runtime_config(),
        paper_repo=paper_repo,
    )
    result = workflow.execute(
        job_id=job_id,
        run_id="test-run-disabled",
        config={"execution_mode": "run", "enabled": False},
    )
    assert result["processed_count"] == 0
    assert result["failed_count"] == 0
    assert "disabled" in result["message"].lower()
    # Paper should not have resolved_citations
    saved = paper_repo.get_paper("p-disabled")
    assert "resolved_citations" not in saved.get("citations", {})
