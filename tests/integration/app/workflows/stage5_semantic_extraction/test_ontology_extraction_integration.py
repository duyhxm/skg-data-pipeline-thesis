"""Integration tests for OntologyExtractionWorkflow.

Scenarios per design spec §11.2 and §11.3:
  1. Full workflow: query → process → verify semantics.entities/relationships written
  2. Raw response persistence: verify raw_responses has 2 docs (extract + audit)
  3. Marker prevents reprocessing: second run skips already-processed papers
  4. Storage URI fallback: paper with empty abstract triggers download_by_uri
  5. enabled=False: short-circuit with no processing

Pattern reference: test_affiliation_extraction_aff10_integration.py
"""

from __future__ import annotations

import json
import os
import time
from typing import Any
from unittest.mock import MagicMock

import pytest

from skg_pipeline.app.workflows.stage5_semantic_extraction.ontology_flow import (
    OntologyExtractionWorkflow,
)
from skg_pipeline.config.models import OntologyExtractionStageConfig
from skg_pipeline.infrastructure.base_clients.llm.port import LlmResponse, LlmUsage
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.infrastructure.persistence.raw_response_repository import (
    RawResponseRepository,
)

# ---------------------------------------------------------------------------
# Test data helpers
# ---------------------------------------------------------------------------


def _valid_extract_response_json() -> str:
    """Valid JSON for the extract step.

    Contains entities and relationships at the top level. The structure
    validator (L7) checks predicates against PREDICATE_CONSTRAINTS, and
    (L10) checks domain/range type compatibility.
    """
    return json.dumps({
        "reasoning_trace": (
            "This paper proposes a novel CNN architecture for image classification."
        ),
        "audit": {
            "overall_confidence": "High",
            "connectivity_note": "clean extraction",
        },
        "entities": [
            {
                "local_id": "e1",
                "type": "Model",
                "normalized_name": "ProposedCNN",
                "paper_relation": "proposes",
                "raw_text_evidence": "novel CNN architecture",
            },
            {
                "local_id": "e2",
                "type": "Dataset",
                "normalized_name": "CIFAR-10",
                "paper_relation": "uses",
                "raw_text_evidence": "evaluated on CIFAR-10",
            },
        ],
        "relationships": [
            {
                "subject_id": "e1",
                "predicate": "isEvaluatedOn",
                "object_id": "e2",
                "raw_text_evidence": "evaluated on CIFAR-10",
            },
        ],
    })


def _valid_audit_response_json() -> str:
    """Valid JSON for the audit step.

    Contains a ``corrected_kg`` wrapper with entities and relationships.
    The audit response is parsed by ``parse_kg`` step 3, which extracts
    ``corrected_kg.entities`` and ``corrected_kg.relationships``.
    """
    return json.dumps({
        "audit_trace": "Reviewing the extraction output for consistency.",
        "scores": {
            "schema_compliance": 9,
            "grounding_fidelity": 8,
            "semantic_accuracy": 9,
        },
        "critical_errors": [],
        "overall_verdict": "PASS",
        "confidence": "High",
        "corrected_kg": {
            "entities": [
                {
                    "local_id": "e1",
                    "type": "Model",
                    "normalized_name": "ProposedCNN",
                    "paper_relation": "proposes",
                    "raw_text_evidence": "novel CNN architecture",
                },
                {
                    "local_id": "e2",
                    "type": "Dataset",
                    "normalized_name": "CIFAR-10",
                    "paper_relation": "uses",
                    "raw_text_evidence": "evaluated on CIFAR-10",
                },
            ],
            "relationships": [
                {
                    "subject_id": "e1",
                    "predicate": "isEvaluatedOn",
                    "object_id": "e2",
                    "raw_text_evidence": "evaluated on CIFAR-10",
                },
            ],
        },
    })


# ---------------------------------------------------------------------------
# Mock LLM
# ---------------------------------------------------------------------------


class StubLlm:
    """Mock LLM that returns pre-configured responses for ontology extraction.

    Returns 2 responses per paper (extract + audit). Tracks all calls for
    verification in test assertions.
    """

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self._llm_response_index = 0

    def complete(
        self,
        *,
        model: str,
        messages: list[Any],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> LlmResponse:
        idx = len(self.calls)
        self.calls.append({
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": response_format,
            "extra_body": extra_body,
        })
        content = (
            self._responses[idx]
            if idx < len(self._responses)
            else self._responses[-1]
        )
        return LlmResponse(
            content=content,
            model=model,
            usage=LlmUsage(prompt_tokens=50, completion_tokens=80, total_tokens=130),
            latency_ms=100,
            finish_reason="stop",
            metadata={},
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mongodb_available() -> bool:
    try:
        import pymongo

        client: pymongo.MongoClient = pymongo.MongoClient(
            os.environ.get("TEST_MONGODB_URI", "mongodb://localhost:27017"),
            serverSelectionTimeoutMS=2000,
        )
        client.admin.command("ping")
        client.close()
        return True
    except Exception:
        return False


@pytest.fixture
def test_mongodb(mongodb_available: bool):
    if not mongodb_available:
        pytest.skip("MongoDB not available")

    import pymongo

    database = f"test_ont18_stage5_{int(time.time())}"
    client: pymongo.MongoClient = pymongo.MongoClient(
        os.environ.get("TEST_MONGODB_URI", "mongodb://localhost:27017")
    )
    db = client[database]
    db.create_collection("skg_papers")
    db.create_collection("raw_responses")
    db["skg_papers"].create_index("paper_id", unique=True)
    db["raw_responses"].create_index("response_id", unique=True)

    yield db

    client.drop_database(database)
    client.close()


def _make_runtime_config(
    *,
    enabled: bool = True,
    model_name: str = "qwen3.6-27b",
    max_retries: int = 1,
    use_guided_decoding: bool = False,
    enable_audit: bool = True,
    batch_size: int = 10,
    workers: int = 1,
    concurrency_batch_size: int = 25,
) -> MagicMock:
    """Build a MagicMock that mimics RuntimeConfig for the ontology_extraction module."""
    config = OntologyExtractionStageConfig(
        enabled=enabled,
        model_name=model_name,
        max_retries=max_retries,
        use_guided_decoding=use_guided_decoding,
        enable_audit=enable_audit,
        batch_size=batch_size,
        workers=workers,
        concurrency_batch_size=concurrency_batch_size,
    )
    runtime_config = MagicMock()
    runtime_config.stages.semantic.ontology_extraction = config
    return runtime_config


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestOntologyExtractionWorkflow:
    """Integration tests for OntologyExtractionWorkflow.

    Uses a real MongoDB test database with mock LLM and mock storage.
    """

    @pytest.mark.integration
    def test_full_workflow_entities_and_relationships_written(
        self,
        test_mongodb,
    ) -> None:
        """Scenario 1: Full workflow writes semantics.entities/relationships."""
        paper_repo = PaperRepository(collection=test_mongodb["skg_papers"])
        raw_repo = RawResponseRepository(collection=test_mongodb["raw_responses"])

        paper_id = "a" * 64
        paper_repo.collection.insert_one({
            "paper_id": paper_id,
            "core": {
                "title": "Image Classification with CNNs",
                "abstract": (
                    "We propose a novel CNN architecture for image classification "
                    "evaluated on CIFAR-10."
                ),
            },
            "audit": {"job_id": "job_ont18"},
            "artifacts": {
                "markdown": {
                    "metadata": {"parsed_parts": {"p1": "gdrive://test/p1.md"}},
                },
            },
            "governance": {},
        })

        runtime_config = _make_runtime_config()
        storage = MagicMock()
        llm = StubLlm([
            _valid_extract_response_json(),
            _valid_audit_response_json(),
        ])

        workflow = OntologyExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )

        result = workflow.execute(job_id="job_ont18", run_id="run_ont18", config={})

        # ── Workflow result ──
        assert result["processed_count"] == 1, (
            f"Expected 1 processed paper, got {result['processed_count']}"
        )
        assert result["failed_count"] == 0, (
            f"Expected 0 failed papers, got {result['failed_count']}"
        )

        # ── Persisted semantics blocks ──
        saved = paper_repo.get_paper(paper_id)
        assert saved is not None, "Paper should exist after workflow"

        semantics = saved.get("semantics", {})
        assert len(semantics.get("entities", [])) == 2, (
            f"Expected 2 entities, got {len(semantics.get('entities', []))}"
        )
        assert len(semantics.get("relationships", [])) == 1, (
            f"Expected 1 relationship, got {len(semantics.get('relationships', []))}"
        )

        # Check specific entity content
        entity_names = {e["normalized_name"] for e in semantics["entities"]}
        assert "ProposedCNN" in entity_names, (
            f"Expected 'ProposedCNN' in entities, got {entity_names}"
        )
        assert "CIFAR-10" in entity_names, (
            f"Expected 'CIFAR-10' in entities, got {entity_names}"
        )

        # Check relationship
        rel = semantics["relationships"][0]
        assert rel["subject_id"] == "e1", (
            f"Expected subject_id 'e1', got '{rel['subject_id']}'"
        )
        assert rel["predicate"] == "isEvaluatedOn", (
            f"Expected predicate 'isEvaluatedOn', got '{rel['predicate']}'"
        )
        assert rel["object_id"] == "e2", (
            f"Expected object_id 'e2', got '{rel['object_id']}'"
        )

        # ── Extraction tracking fields ──
        assert semantics.get("extraction_completed_at") is not None, (
            "extraction_completed_at should be set"
        )
        assert semantics.get("extraction_model") == "qwen3.6-27b", (
            f"Expected model 'qwen3.6-27b', got '{semantics.get('extraction_model')}'"
        )

        # ── Control-plane ──
        governance = saved.get("governance", {})
        assert governance.get("module_completion", {}).get("ontology_extraction") is True, (
            "module_completion.ontology_extraction should be True"
        )

        # ── Audit fields ──
        assert saved.get("audit", {}).get("last_updated_by_run_id") == "run_ont18", (
            "audit.last_updated_by_run_id should be 'run_ont18'"
        )

        # ── Storage not called (abstract was used) ──
        storage.download_by_uri.assert_not_called()

    @pytest.mark.integration
    def test_raw_response_persistence_two_docs(
        self,
        test_mongodb,
    ) -> None:
        """Scenario 2: Raw response collection has 2 docs (extract + audit)."""
        paper_repo = PaperRepository(collection=test_mongodb["skg_papers"])
        raw_repo = RawResponseRepository(collection=test_mongodb["raw_responses"])

        paper_id = "b" * 64
        paper_repo.collection.insert_one({
            "paper_id": paper_id,
            "core": {
                "title": "Deep Learning for NLP",
                "abstract": "We present a transformer model for text classification.",
            },
            "audit": {"job_id": "job_ont18"},
            "artifacts": {
                "markdown": {
                    "metadata": {"parsed_parts": {"p1": "gdrive://test/p1.md"}},
                },
            },
            "governance": {},
        })

        runtime_config = _make_runtime_config()
        storage = MagicMock()
        llm = StubLlm([
            _valid_extract_response_json(),
            _valid_audit_response_json(),
        ])

        workflow = OntologyExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )

        workflow.execute(job_id="job_ont18", run_id="run_ont18", config={})

        # ── Verify raw responses ──
        saved = paper_repo.get_paper(paper_id)
        assert saved is not None

        raw_refs = saved.get("semantics", {}).get("raw_references", {}).get(
            "ontology_extraction", []
        )
        assert len(raw_refs) == 2, (
            f"Expected 2 raw references (extract + audit), got {len(raw_refs)}"
        )

        # Verify each raw response document exists and has correct fields
        for ref_id in raw_refs:
            raw_doc = raw_repo.collection.find_one({"response_id": ref_id})
            assert raw_doc is not None, (
                f"Raw response document {ref_id} should exist"
            )
            assert raw_doc.get("source_type") == "llm", (
                f"Expected source_type 'llm', got '{raw_doc.get('source_type')}'"
            )
            assert raw_doc.get("is_success") is True, (
                f"Expected is_success True, got {raw_doc.get('is_success')}"
            )

        # Verify that one doc has _extract suffix and one has _audit_ suffix
        extract_refs = [r for r in raw_refs if r.endswith("_extract")]
        audit_refs = [r for r in raw_refs if "_audit_" in r]
        assert len(extract_refs) == 1, (
            f"Expected 1 extract raw ref, got {len(extract_refs)}"
        )
        assert len(audit_refs) == 1, (
            f"Expected 1 audit raw ref, got {len(audit_refs)}"
        )

    @pytest.mark.integration
    def test_marker_prevents_reprocessing(
        self,
        test_mongodb,
    ) -> None:
        """Scenario 3: Second run skips papers already processed."""
        paper_repo = PaperRepository(collection=test_mongodb["skg_papers"])
        raw_repo = RawResponseRepository(collection=test_mongodb["raw_responses"])

        paper_id = "c" * 64
        paper_repo.collection.insert_one({
            "paper_id": paper_id,
            "core": {
                "title": "Graph Neural Networks",
                "abstract": "We propose a GNN for node classification.",
            },
            "audit": {"job_id": "job_ont18"},
            "artifacts": {
                "markdown": {
                    "metadata": {"parsed_parts": {"p1": "gdrive://test/p1.md"}},
                },
            },
            "governance": {},
        })

        runtime_config = _make_runtime_config()
        storage = MagicMock()
        # Provide enough responses for two runs (4 total: 2 per run)
        extract_resp = _valid_extract_response_json()
        audit_resp = _valid_audit_response_json()
        llm = StubLlm([
            extract_resp,
            audit_resp,
        ])

        workflow = OntologyExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )

        # ── First run: process the paper ──
        result1 = workflow.execute(
            job_id="job_ont18", run_id="run_ont18_first", config={}
        )
        assert result1["processed_count"] == 1, (
            f"First run: expected 1 processed, got {result1['processed_count']}"
        )
        assert result1["failed_count"] == 0
        first_llm_call_count = len(llm.calls)

        # ── Second run: all papers already processed ──
        result2 = workflow.execute(
            job_id="job_ont18", run_id="run_ont18_second", config={}
        )
        assert result2["processed_count"] == 0, (
            f"Second run: expected 0 processed (already done), "
            f"got {result2['processed_count']}"
        )
        assert result2["failed_count"] == 0

        # LLM should NOT have been called again (no new papers to process)
        assert len(llm.calls) == first_llm_call_count, (
            f"Expected {first_llm_call_count} LLM calls (no new processing), "
            f"got {len(llm.calls)}"
        )

    @pytest.mark.integration
    def test_storage_uri_fallback_empty_abstract(
        self,
        test_mongodb,
    ) -> None:
        """Scenario 4: Paper with empty abstract downloads p1 markdown.

        Verifies that ``storage.download_by_uri`` is called and the downloaded
        markdown content is used as the LLM input.
        """
        paper_repo = PaperRepository(collection=test_mongodb["skg_papers"])
        raw_repo = RawResponseRepository(collection=test_mongodb["raw_responses"])

        paper_id = "d" * 64
        paper_repo.collection.insert_one({
            "paper_id": paper_id,
            "core": {
                "title": "Reinforcement Learning for Robotics",
                "abstract": "",  # Empty abstract → triggers fallback
            },
            "audit": {"job_id": "job_ont18"},
            "artifacts": {
                "markdown": {
                    "metadata": {
                        "parsed_parts": {
                            "p1": "gdrive://test/p1.md",
                        },
                    },
                },
            },
            "governance": {},
        })

        runtime_config = _make_runtime_config()
        storage = MagicMock()
        # Simulate storage returning markdown bytes
        storage.download_by_uri.return_value = (
            b"# Reinforcement Learning for Robotics\n\n"
            b"We present a RL approach using a Deep Q-Network "
            b"evaluated on the MuJoCo benchmark."
        )
        llm = StubLlm([
            _valid_extract_response_json(),
            _valid_audit_response_json(),
        ])

        workflow = OntologyExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )

        result = workflow.execute(job_id="job_ont18", run_id="run_ont18", config={})

        assert result["processed_count"] == 1, (
            f"Expected 1 processed paper, got {result['processed_count']}"
        )
        assert result["failed_count"] == 0

        # ── Storage was called with the p1 URI ──
        storage.download_by_uri.assert_called_once_with(uri="gdrive://test/p1.md")

        # ── Semantics still written correctly ──
        saved = paper_repo.get_paper(paper_id)
        assert saved is not None
        semantics = saved.get("semantics", {})
        assert len(semantics.get("entities", [])) == 2
        assert len(semantics.get("relationships", [])) == 1

    @pytest.mark.integration
    def test_enabled_false_skips_processing(
        self,
        test_mongodb,
    ) -> None:
        """Scenario 5: enabled=False short-circuits without any processing."""
        paper_repo = PaperRepository(collection=test_mongodb["skg_papers"])
        raw_repo = RawResponseRepository(collection=test_mongodb["raw_responses"])

        paper_id = "e" * 64
        paper_repo.collection.insert_one({
            "paper_id": paper_id,
            "core": {
                "title": "Some Paper",
                "abstract": "This is a test paper.",
            },
            "audit": {"job_id": "job_ont18"},
            "artifacts": {
                "markdown": {
                    "metadata": {"parsed_parts": {"p1": "gdrive://test/p1.md"}},
                },
            },
            "governance": {},
        })

        runtime_config = _make_runtime_config(enabled=False)
        storage = MagicMock()
        llm = StubLlm([
            _valid_extract_response_json(),
            _valid_audit_response_json(),
        ])

        workflow = OntologyExtractionWorkflow(
            runtime_config=runtime_config,
            paper_repo=paper_repo,
            raw_repo=raw_repo,
            llm=llm,
            storage=storage,
        )

        result = workflow.execute(job_id="job_ont18", run_id="run_ont18", config={})

        assert result["processed_count"] == 0, (
            f"Expected 0 processed (disabled), got {result['processed_count']}"
        )
        assert result["failed_count"] == 0

        # ── No LLM calls ──
        assert len(llm.calls) == 0, (
            f"Expected 0 LLM calls (disabled), got {len(llm.calls)}"
        )

        # ── Storage not called ──
        storage.download_by_uri.assert_not_called()

        # ── Paper should NOT have been modified ──
        saved = paper_repo.get_paper(paper_id)
        assert saved is not None
        assert "semantics" not in saved, (
            "semantics block should not exist when disabled"
        )
