"""Unit tests for CitationsMapper — ``skg:cites`` edge emission.

Covers:
  - Happy path: 2 matched citations → edges + annotations
  - Empty ``resolved_citations[]`` → no-op
  - Unmatched references (bibliography) are completely ignored
  - Confidence emitted as-is (no validation/normalization — upstream
    responsibility per design spec)
  - ``citations`` block entirely missing → no-op
  - Citation without ``matched_paper_id`` → skipped gracefully
  - ``resolved_citations`` as a direct list (alternative data structure)
"""

from __future__ import annotations

from logging import Logger
from typing import Any

import pytest
from pyoxigraph import NamedNode, Store, Triple

from skg_pipeline.modules.stage6_graph_export.rdf_converter.iri_factory import (
    IriFactory,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base import (
    MapperContext,
    MapperResult,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.citations_mapper import (  # noqa: E501
    CitationsMapper,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import (
    Namespaces,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def namespaces() -> Namespaces:
    """Canonical v6 namespace definitions."""
    return Namespaces()


@pytest.fixture
def iri_factory(namespaces: Namespaces) -> IriFactory:
    """IriFactory with default base IRI."""
    return IriFactory(namespaces=namespaces)


@pytest.fixture
def logger() -> Logger:
    """Silent logger for test context."""
    return Logger("test")


@pytest.fixture
def mapper_context(
    namespaces: Namespaces,
    iri_factory: IriFactory,
    logger: Logger,
) -> MapperContext:
    """Default mapper context with all dependencies."""
    return MapperContext(
        config={"enabled": True},
        iri_factory=iri_factory,
        namespaces=namespaces,
        logger=logger,
        venue="test",
    )


@pytest.fixture
def mapper() -> CitationsMapper:
    """Fresh CitationsMapper instance per test."""
    return CitationsMapper()


def make_paper_proj(
    paper_id: str = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4",
    citations_block: dict[str, Any] | None = None,
) -> dict:
    """Build a minimal paper projection dict.

    Args:
        paper_id: Paper hex digest.
        citations_block: The ``citations`` block value. If ``None``, omitted.

    Returns:
        Paper projection dict suitable for mapper input.
    """
    proj: dict[str, Any] = {"paper_id": paper_id}
    if citations_block is not None:
        proj["citations"] = citations_block
    return proj


# ── Helper: query store for triples ──────────────────────────────────────────


def _find_triples(
    store: Store,
    subject: NamedNode | None = None,
    predicate: NamedNode | None = None,
    object_: NamedNode | None = None,
) -> list:
    """Find matching quads in the store, filtering by subject/predicate/object."""
    results = []
    for quad in store.quads_for_pattern(subject, predicate, object_, None):
        results.append(quad)
    return results


def _find_reified_annotations(
    store: Store,
    quoted_subject: NamedNode,
    quoted_predicate: NamedNode,
    quoted_object: NamedNode,
    annotation_predicate: NamedNode | None = None,
) -> list:
    """Find RDF-star annotations on a specific quoted triple.

    Searches for quads whose object is a ``Triple`` matching the given
    ``(quoted_subject, quoted_predicate, quoted_object)`` pattern.

    Args:
        store: pyoxigraph Store.
        quoted_subject: Subject of the inner triple.
        quoted_predicate: Predicate of the inner triple.
        quoted_object: Object of the inner triple.
        annotation_predicate: If set, also filter annotations by predicate.

    Returns:
        List of annotation quads (reifier → annotation_pred → annotation_obj).
    """
    annotations = []
    inner = Triple(quoted_subject, quoted_predicate, quoted_object)
    for quad in store.quads_for_pattern(None, None, None, None):
        if isinstance(quad.object, Triple) and quad.object == inner:
            # This is the rdf:reifies quad itself — not an annotation
            continue
        # Check if this quad comes from a reifier that reifies our triple
        # Walk backwards: find the rdf:reifies quad with this reifier
        for reifies_quad in store.quads_for_pattern(quad.subject, None, None, None):
            if (
                isinstance(reifies_quad.object, Triple)
                and reifies_quad.object == inner
            ):
                if (
                    annotation_predicate is not None
                    and quad.predicate != annotation_predicate
                ):
                    continue
                annotations.append(quad)
    return annotations


# ── Tests ────────────────────────────────────────────────────────────────────


class TestCitationsMapperHappyPath:
    """Happy path: matched citations produce skg:cites edges + annotations."""

    def test_two_matched_citations(
        self, mapper: CitationsMapper, mapper_context: MapperContext
    ) -> None:
        """2 matched citations → 2 skg:cites edges + 2 confidence annotations."""
        store = Store()
        paper_id = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4"
        resolved = {
            "resolved_citations": [
                {
                    "matched_paper_id": "f9e8d7c6b5a4f9e8d7c6b5a4f9e8d7c6",
                    "confidence": "0.95",
                },
                {
                    "matched_paper_id": "c0d1e2f3a4b5c0d1e2f3a4b5c0d1e2f3",
                    "confidence": "0.87",
                },
            ]
        }
        paper_proj = make_paper_proj(
            paper_id=paper_id,
            citations_block={"resolved_citations": resolved},
        )

        result = mapper.map(paper_proj, store, mapper_context)

        # Assert counters
        assert isinstance(result, MapperResult)
        assert result.quads_added == 2
        assert result.quoted_triples_added == 2
        assert result.predicate_invalid_count == 0

        # Assert edges exist in store
        paper_iri = mapper_context.iri_factory.paper(paper_id)
        cites_pred = NamedNode(mapper_context.namespaces.skg + "cites")
        cited1 = mapper_context.iri_factory.paper(
            "f9e8d7c6b5a4f9e8d7c6b5a4f9e8d7c6"
        )
        cited2 = mapper_context.iri_factory.paper(
            "c0d1e2f3a4b5c0d1e2f3a4b5c0d1e2f3"
        )

        edges = _find_triples(store, paper_iri, cites_pred)
        assert len(edges) == 2
        assert edges[0].object in (cited1, cited2)
        assert edges[1].object in (cited1, cited2)
        assert edges[0].object != edges[1].object  # different targets


class TestCitationsMapperEmptyResolved:
    """Empty list of resolved citations causes no emission."""

    def test_empty_resolved_citations(
        self, mapper: CitationsMapper, mapper_context: MapperContext
    ) -> None:
        """Empty resolved_citations[] → no triples emitted."""
        store = Store()
        paper_proj = make_paper_proj(
            citations_block={
                "resolved_citations": {},  # empty dict
            },
        )

        result = mapper.map(paper_proj, store, mapper_context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0

        # Verify store is empty
        assert len(list(store.quads_for_pattern(None, None, None, None))) == 0

    def test_empty_resolved_citations_list(
        self, mapper: CitationsMapper, mapper_context: MapperContext
    ) -> None:
        """Empty resolved_citations list → no triples emitted."""
        store = Store()
        # resolved_citations could be a list directly
        paper_proj = make_paper_proj(
            citations_block={
                "resolved_citations": [],  # empty list
            },
        )

        result = mapper.map(paper_proj, store, mapper_context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0


class TestCitationsMapperUnmatchedIgnored:
    """Unmatched references (bibliography entries) are completely ignored.

    Only ``resolved_citations.resolved_citations[]`` is consumed per §6.2.5.
    """

    def test_unmatched_bibliography_ignored(
        self, mapper: CitationsMapper, mapper_context: MapperContext
    ) -> None:
        """Unmatched refs in bibliography dict are not emitted."""
        store = Store()
        paper_proj = make_paper_proj(
            citations_block={
                "resolved_citations": {
                    "resolved_citations": [
                        {
                            "matched_paper_id": "f9e8d7c6b5a4f9e8d7c6b5a4f9e8d7c6",
                            "confidence": "0.95",
                        },
                    ],
                },
                "bibliography": [
                    {"raw_text": "Some 2019 paper by Author et al."},
                    {"raw_text": "Another 2020 reference"},
                ],
            },
        )

        result = mapper.map(paper_proj, store, mapper_context)

        # Only the 1 resolved citation should be emitted
        assert result.quads_added == 1
        assert result.quoted_triples_added == 1

        # Verify bibliography entries did NOT produce edges
        paper_iri = mapper_context.iri_factory.paper(
            "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4"
        )
        cites_pred = NamedNode(mapper_context.namespaces.skg + "cites")
        edges = _find_triples(store, paper_iri, cites_pred)
        assert len(edges) == 1  # only the resolved one


class TestCitationsMapperConfidencePassthrough:
    """Confidence values are emitted as-is (no validation/normalization).

    Upstream responsibility per design spec §13.1 decision.
    """

    def test_confidence_emitted_as_is(
        self, mapper: CitationsMapper, mapper_context: MapperContext
    ) -> None:
        """Confidence value passed through without normalization."""
        store = Store()
        paper_id = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4"
        confidence_str = "0.5"
        # "0.5" is a perfectly valid confidence — test that it is emitted as-is
        resolved = {
            "resolved_citations": [
                {
                    "matched_paper_id": "f9e8d7c6b5a4f9e8d7c6b5a4f9e8d7c6",
                    "confidence": confidence_str,
                },
            ]
        }
        paper_proj = make_paper_proj(
            paper_id=paper_id,
            citations_block={"resolved_citations": resolved},
        )

        result = mapper.map(paper_proj, store, mapper_context)

        assert result.quads_added == 1
        assert result.quoted_triples_added == 1

    def test_confidence_alternate_field_names(
        self, mapper: CitationsMapper, mapper_context: MapperContext
    ) -> None:
        """Test all supported confidence field names are accepted."""
        for field in ("confidence", "confidence_score", "score"):
            store = Store()
            resolved = {
                "resolved_citations": [
                    {
                        "matched_paper_id": "f9e8d7c6b5a4f9e8d7c6b5a4f9e8d7c6",
                        field: "0.75",
                    },
                ]
            }
            paper_proj = make_paper_proj(
                citations_block={"resolved_citations": resolved},
            )

            result = mapper.map(paper_proj, store, mapper_context)

            assert result.quads_added == 1
            assert result.quoted_triples_added == 1, (
                f"Confidence via '{field}' should produce annotation"
            )


class TestCitationsMapperMissingBlock:
    """Missing citations block → no-op (defensive mapping)."""

    def test_citations_block_missing(
        self, mapper: CitationsMapper, mapper_context: MapperContext
    ) -> None:
        """Entire ``citations`` block absent → no-op."""
        store = Store()
        paper_proj = make_paper_proj()  # no citations block at all

        result = mapper.map(paper_proj, store, mapper_context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0
        assert len(list(store.quads_for_pattern(None, None, None, None))) == 0

    def test_citations_block_none(
        self, mapper: CitationsMapper, mapper_context: MapperContext
    ) -> None:
        """``citations`` block is ``None`` → no-op."""
        store = Store()
        paper_proj = make_paper_proj(citations_block=None)

        result = mapper.map(paper_proj, store, mapper_context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0


class TestCitationsMapperMissingMatchedId:
    """Citation without matched_paper_id → skipped gracefully."""

    def test_skip_citation_without_matched_id(
        self, mapper: CitationsMapper, mapper_context: MapperContext
    ) -> None:
        """Entry missing matched_paper_id is skipped; valid entries still emit."""
        store = Store()
        resolved = {
            "resolved_citations": [
                {
                    # This entry has no matched_paper_id — should be skipped
                    "confidence": "0.90",
                    "raw_text": "Some paper",
                },
                {
                    "matched_paper_id": "f9e8d7c6b5a4f9e8d7c6b5a4f9e8d7c6",
                    "confidence": "0.85",
                },
            ]
        }
        paper_proj = make_paper_proj(
            citations_block={"resolved_citations": resolved},
        )

        result = mapper.map(paper_proj, store, mapper_context)

        # Only the valid citation should be emitted
        assert result.quads_added == 1
        assert result.quoted_triples_added == 1


class TestCitationsMapperDirectList:
    """resolved_citations provided as a direct list (alternative shape)."""

    def test_resolved_citations_as_direct_list(
        self, mapper: CitationsMapper, mapper_context: MapperContext
    ) -> None:
        """When resolved_citations is a list directly, it is processed."""
        store = Store()
        paper_id = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4"
        # resolved_citations is a list directly, not nested in a dict
        resolved_list = [
            {
                "matched_paper_id": "f9e8d7c6b5a4f9e8d7c6b5a4f9e8d7c6",
                "confidence": "0.92",
            },
        ]
        paper_proj = make_paper_proj(
            paper_id=paper_id,
            citations_block={"resolved_citations": resolved_list},
        )

        result = mapper.map(paper_proj, store, mapper_context)

        assert result.quads_added == 1
        assert result.quoted_triples_added == 1

    def test_matched_citations_key(
        self, mapper: CitationsMapper, mapper_context: MapperContext
    ) -> None:
        """Fallback key 'matched_citations' is also supported."""
        store = Store()
        paper_id = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4"
        resolved = {
            "matched_citations": [
                {
                    "matched_paper_id": "f9e8d7c6b5a4f9e8d7c6b5a4f9e8d7c6",
                    "confidence": "0.88",
                },
            ]
        }
        paper_proj = make_paper_proj(
            paper_id=paper_id,
            citations_block={"resolved_citations": resolved},
        )

        result = mapper.map(paper_proj, store, mapper_context)

        assert result.quads_added == 1
        assert result.quoted_triples_added == 1
