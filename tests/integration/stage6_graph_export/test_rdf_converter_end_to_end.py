"""End-to-end integration tests for rdf_converter with mocked repository.

Tests the RdfConverterWorkflow.execute() method with various paper fixtures,
verifying the full mapper chain, serialization, and manifest output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyoxigraph import RdfFormat, parse as oxi_parse

from skg_pipeline.app.workflows.stage6_graph_export.rdf_converter_flow import (
    RdfConverterWorkflow,
)


# ---------------------------------------------------------------------------
# Paper fixtures
# ---------------------------------------------------------------------------

# Full paper fixture: all data blocks present
FULL_PAPER: dict[str, Any] = {
    "paper_id": "aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111aaaa1111",
    "core": {
        "title": "Deep Learning for NLP",
        "abstract": "We present a novel approach.",
        "publication_year": 2024,
        "venue": {"name": "NeurIPS", "track": "main"},
        "primary_source": "openreview",
        "authors": [{"author_id": "alice", "name": "Alice Smith"}],
        "keywords": ["deep learning", "nlp"],
    },
    "source": {
        "openreview": {
            "openreview_id": "OR123",
            "landing_page_url": "https://openreview.net/forum?id=123",
        },
        "arxiv": {
            "arxiv_id": "2401.001",
            "categories": [{"code": "cs.CL"}, {"code": "cs.AI"}],
        },
    },
    "affiliations": {
        "extracted_affiliations": {
            "aff1": {
                "parsed": {"institution": "MIT", "country": "US"},
                "raw_string": "MIT",
            },
        },
        "author_affiliation_links": [
            {
                "author_id": "alice",
                "raw_affiliation_id": "aff1",
                "confidence": 0.95,
                "matching_strategy": "exact_match",
            },
        ],
    },
    "semantics": {
        "cso_topics": [{"topic": "Deep Learning", "confidence_score": "0.9"}],
        "entities": [
            {
                "entity_id": "e1",
                "entity_type": "Model",
                "normalized_name": "BERT",
            },
        ],
        "relationships": [
            {
                "subject_id": "e1",
                "predicate": "solves",
                "object_id": "e1",
            },
        ],
        "paper_relation": "proposes",
    },
    "citations": {
        "resolved_citations": {
            "resolved_citations": [
                {
                    "matched_paper_id": (
                        "bbbb2222bbbb2222bbbb2222bbbb2222"
                        "bbbb2222bbbb2222bbbb2222bbbb2222"
                    ),
                    "confidence": 0.85,
                },
            ],
        },
    },
}

# Partial paper: missing some blocks
PARTIAL_PAPER: dict[str, Any] = {
    "paper_id": "cccc3333cccc3333cccc3333cccc3333cccc3333cccc3333cccc3333cccc3333",
    "core": {
        "title": "Simple Paper",
        "publication_year": 2024,
        "venue": {"name": "NeurIPS"},
        "authors": [],
    },
}

# Control-plane paper: should be excluded by run/continue filter
CONTROL_PLANE_PAPER: dict[str, Any] = {
    "paper_id": "dddd4444dddd4444dddd4444dddd4444dddd4444dddd4444dddd4444dddd4444",
    "core": {"title": "Already Processed"},
    "governance": {
        "module_completion": {"rdf_converter": True},
    },
}


# ---------------------------------------------------------------------------
# Base config fixture helper
# ---------------------------------------------------------------------------

def _make_config(tmp_path: Path) -> dict[str, Any]:
    """Build a complete config dict for RdfConverterWorkflow.execute()."""
    return {
        "enabled": True,
        "batch_size": 200,
        "store_backend": "memory",
        "output": {
            "output_dir": str(tmp_path),
            "base_iri_resource": "https://example.org/resource/",
        },
        "mappers": {
            "core": {"enabled": True, "emit_author_keywords": True},
            "source": {"enabled": True},
            "affiliations": {"enabled": True, "emit_organization_type": True},
            "semantics": {"enabled": True},
            "citations": {"enabled": True},
        },
    }


def _make_mock_runtime_config() -> MagicMock:
    """Create a mock RuntimeConfig wired for rdf_converter execution.

    The mock provides ``runtime_config.stages.export.rdf_converter``
    which the workflow uses to extract runtime defaults.
    """
    mock_rdf_cfg = MagicMock()
    mock_rdf_cfg.model_dump.return_value = {
        "enabled": True,
        "batch_size": 200,
        "store_backend": "memory",
        "output": {
            "output_dir": "/tmp/test_e2e",
            "base_iri_resource": "https://example.org/resource/",
        },
        "mappers": {
            "core": {"enabled": True, "emit_author_keywords": True},
            "source": {"enabled": True},
            "affiliations": {"enabled": True, "emit_organization_type": True},
            "semantics": {"enabled": True},
            "citations": {"enabled": True},
        },
    }

    mock_export = MagicMock()
    mock_export.rdf_converter = mock_rdf_cfg

    mock_stages = MagicMock()
    mock_stages.export = mock_export

    mock_runtime = MagicMock()
    mock_runtime.stages = mock_stages

    return mock_runtime


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRdfConverterEndToEnd:
    """End-to-end tests for rdf_converter with mocked repository."""

    @pytest.fixture
    def workflow(self, tmp_path: Path) -> tuple[RdfConverterWorkflow, MagicMock, Path]:
        """Create workflow with output path set to tmp_path."""
        mock_repo: MagicMock = MagicMock()
        mock_runtime = _make_mock_runtime_config()

        wf = RdfConverterWorkflow(
            runtime_config=mock_runtime,
            paper_repo=mock_repo,
        )

        return wf, mock_repo, tmp_path

    def test_full_paper_produces_valid_ttls(
        self,
        workflow: tuple[RdfConverterWorkflow, MagicMock, Path],
    ) -> None:
        """Full paper fixture should produce parseable .ttls."""
        wf, mock_repo, tmp_path = workflow
        mock_repo.find_projections.return_value = [FULL_PAPER]

        result = wf.execute(
            job_id="test",
            run_id="e2e_full",
            config=_make_config(tmp_path),
        )

        assert result["processed_count"] == 1
        assert result["failed_count"] == 0
        assert "output_path" in result

        # Parse .ttls — should be valid Turtle
        ttls_path = Path(result["output_path"])
        assert ttls_path.exists(), f"TTLS file not found: {ttls_path}"
        quads = list(oxi_parse(ttls_path.read_bytes(), format=RdfFormat.TURTLE))

        # Should have some triples
        assert len(quads) > 0, "TTLS should contain triples"

        # Manifest should exist
        manifest_path = ttls_path.parent / "manifest.json"
        assert manifest_path.exists(), f"Manifest not found: {manifest_path}"
        with open(manifest_path) as f:
            manifest = json.load(f)
        assert manifest["papers_processed"] == 1
        assert manifest["papers_failed"] == 0

    def test_partial_paper_no_crash(
        self,
        workflow: tuple[RdfConverterWorkflow, MagicMock, Path],
    ) -> None:
        """Partial paper (missing blocks) should not crash."""
        wf, mock_repo, tmp_path = workflow
        mock_repo.find_projections.return_value = [PARTIAL_PAPER]

        result = wf.execute(
            job_id="test",
            run_id="e2e_partial",
            config=_make_config(tmp_path),
        )

        # Should succeed even with minimal data
        assert result["processed_count"] == 1
        assert result["failed_count"] == 0

    def test_control_plane_paper_excluded_in_run_mode(
        self,
        workflow: tuple[RdfConverterWorkflow, MagicMock, Path],
    ) -> None:
        """Paper with module_completion=True should be excluded by filter.

        The mock repository returns an empty list to simulate the MongoDB
        filter excluding the already-processed paper in RUN mode.
        """
        wf, mock_repo, tmp_path = workflow
        mock_repo.find_projections.return_value = []  # Filter excludes paper

        result = wf.execute(
            job_id="test",
            run_id="e2e_cp",
            config=_make_config(tmp_path),
        )

        # Empty corpus — no papers pass filter
        assert result["processed_count"] == 0
        assert result["failed_count"] == 0

    def test_multiple_papers_aggregate_counters(
        self,
        workflow: tuple[RdfConverterWorkflow, MagicMock, Path],
    ) -> None:
        """Multiple papers should aggregate counters correctly."""
        wf, mock_repo, tmp_path = workflow
        mock_repo.find_projections.return_value = [FULL_PAPER, PARTIAL_PAPER]

        result = wf.execute(
            job_id="test",
            run_id="e2e_multi",
            config=_make_config(tmp_path),
        )

        assert result["processed_count"] == 2
        assert result["failed_count"] == 0
        assert result["quads_total"] > 0

    def test_return_dict_structure(
        self,
        workflow: tuple[RdfConverterWorkflow, MagicMock, Path],
    ) -> None:
        """Return dict should contain all expected keys."""
        wf, mock_repo, tmp_path = workflow
        mock_repo.find_projections.return_value = [FULL_PAPER]

        result = wf.execute(
            job_id="test",
            run_id="e2e_shape",
            config=_make_config(tmp_path),
        )

        expected = {
            "processed_count",
            "failed_count",
            "quads_total",
            "quoted_triples_total",
            "predicate_invalid_count",
            "output_path",
            "message",
        }
        assert expected.issubset(result.keys())
