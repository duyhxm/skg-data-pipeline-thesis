"""Tests for AffiliationsMapper — organization nodes and hasAuthor RDF 1.2 annotations.

Covers spec §6.2.3:
  - Full link → Organization node + RDF 1.2 reifier annotation
  - Missing ``core.publication_year`` → no ``dcterms:issued``
  - ``author_id`` not matching any core author → link skipped
  - ``emit_organization_type: false`` → ``skg:Organization`` omitted
  - ``author_affiliation_links`` empty/missing → no-op
  - Missing ``extracted_affiliations`` dict → link gracefully skipped
  - ``core.authors`` missing → no author IRIs resolved → no annotations
"""

from __future__ import annotations

import logging
from typing import Any

from pyoxigraph import Literal, NamedNode, Store, Triple

from skg_pipeline.modules.stage6_graph_export.rdf_converter.iri_factory import (
    IriFactory,
    slug,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.affiliations_mapper import (
    AffiliationsMapper,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base import (
    MapperContext,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import (
    Namespaces,
)

# ── Module-level constants ──────────────────────────────────────────────────────

PAPER_ID = "ab" * 32  # 64-char hex digest
PAPER_BASE = Namespaces().skgr  # skgr namespace for resource IRIs
AUTHOR_ID = "auth_001"
AFF_ID = "aff_001"


# ── Test helpers ────────────────────────────────────────────────────────────────


def make_context(
    *,
    emit_org_type: bool = True,
    extra_config: dict[str, Any] | None = None,
) -> MapperContext:
    """Build a minimal MapperContext for testing.

    Args:
        emit_org_type: Value for ``mappers.affiliations.emit_organization_type``.
        extra_config: Additional config keys to merge.

    Returns:
        A MapperContext with a dict-based config.
    """
    config: dict[str, Any] = {
        "mappers": {
            "affiliations": {
                "emit_organization_type": emit_org_type,
            },
        },
    }
    if extra_config:
        _deep_merge(config, extra_config)

    ns = Namespaces()
    return MapperContext(
        config=config,
        iri_factory=IriFactory(namespaces=ns),
        namespaces=ns,
        logger=logging.getLogger("test"),
        venue="test",
    )


def _deep_merge(base: dict, overrides: dict) -> None:
    """Recursively merge ``overrides`` into ``base``."""
    for key, value in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def make_aff_link(
    *,
    author_id: str = AUTHOR_ID,
    raw_aff_id: str = AFF_ID,
    confidence: str | None = "0.95",
    strategy: str | None = "exact_match",
) -> dict[str, Any]:
    """Build an ``author_affiliation_link`` dict."""
    link: dict[str, Any] = {
        "author_id": author_id,
        "raw_affiliation_id": raw_aff_id,
    }
    if confidence is not None:
        link["match_confidence"] = confidence
    if strategy is not None:
        link["matching_strategy"] = strategy
    return link


def make_extracted_aff(
    *,
    institution: str | None = "Stanford University",
    country: str | None = "US",
    raw_string: str | None = "Stanford University (US)",
) -> dict[str, Any]:
    """Build an ``extracted_affiliations`` entry dict."""
    parsed: dict[str, Any] = {}
    if institution is not None:
        parsed["institution"] = institution
    if country is not None:
        parsed["country"] = country

    entry: dict[str, Any] = {}
    if parsed:
        entry["parsed"] = parsed
    if raw_string is not None:
        entry["raw_string"] = raw_string
    return entry


def make_paper_proj(
    *,
    authors: list[dict[str, Any]] | None = None,
    aff_links: list[dict[str, Any]] | None = None,
    extracted_affs: dict[str, Any] | None = None,
    pub_year: int | None = 2024,
    primary_source: str = "openreview",
) -> dict[str, Any]:
    """Build a minimal paper projection dict for affiliations mapper testing.

    Args:
        authors: List of author dicts. Defaults to one author (AUTHOR_ID).
        aff_links: List of author_affiliation_link dicts. Defaults to one link.
        extracted_affs: Dict of extracted_affiliations. Defaults to one entry.
        pub_year: Publication year (None to omit).
        primary_source: Primary source identifier.

    Returns:
        A flat-dict paper projection matching the MongoDB projection shape.
    """
    if authors is None:
        authors = [
            {
                "author_id": AUTHOR_ID,
                "name": "Alice Test",
            },
        ]
    if aff_links is None:
        aff_links = [make_aff_link()]
    if extracted_affs is None:
        extracted_affs = {AFF_ID: make_extracted_aff()}

    proj: dict[str, Any] = {
        "paper_id": PAPER_ID,
        "core": {
            "authors": authors,
            "primary_source": primary_source,
            "publication_year": pub_year,
        },
        "affiliations": {
            "author_affiliation_links": aff_links,
            "extracted_affiliations": extracted_affs,
        },
    }
    return proj


def find_quad_for_pattern(
    store: Store,
    subject: NamedNode | None = None,
    predicate: NamedNode | None = None,
    object_: NamedNode | Literal | None = None,
) -> list:
    """List quads matching the given pattern.

    Returns flat list of quad-like objects for assertion convenience.
    """
    return list(store.quads_for_pattern(subject, predicate, object_, None))


def has_triple(
    store: Store,
    subject: NamedNode,
    predicate: NamedNode,
    object_: NamedNode | Literal,
) -> bool:
    """Check if a triple (s, p, o) exists in the store (any graph)."""
    quads = find_quad_for_pattern(store, subject, predicate, object_)
    return len(quads) > 0


def count_reified_annotations(store: Store) -> int:
    """Count RDF 1.2 reified triple annotations in the store.

    Counts quads where the object is a ``Triple`` (reified via ``rdf:reifies``).
    """
    count = 0
    for quad in store.quads_for_pattern(None, None, None, None):
        if isinstance(quad.object, Triple):
            count += 1
    return count


# ── Resolved CURIE helpers for assertions ──────────────────────────────────────


def _resolved(ns: Namespaces, curie: str) -> NamedNode:
    """Resolve a CURIE to a NamedNode using ``ns.curie()``.

    Args:
        ns: Namespaces instance.
        curie: CURIE string (e.g. ``"skg:Organization"``).

    Returns:
        NamedNode for the resolved IRI.
    """
    if ":" in curie:
        prefix, local = curie.split(":", 1)
        result = ns.curie(prefix, local)
        if result is not None:
            return result
    return NamedNode(curie)


# ── Tests ───────────────────────────────────────────────────────────────────────


class TestAffiliationsMapperFull:
    """Full data path: resolved author→org link produces org node + annotation."""

    def test_emits_organization_node(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj()

        result = mapper.map(proj, store, context)

        assert result.quads_added > 0

        ns = context.namespaces
        org_iri = NamedNode(f"{PAPER_BASE}org_{slug('Stanford University')}")

        # skg:Organization type
        assert has_triple(
            store,
            org_iri,
            _resolved(ns, "rdf:type"),
            _resolved(ns, "skg:Organization"),
        )
        # foaf:Organization type
        assert has_triple(
            store,
            org_iri,
            _resolved(ns, "rdf:type"),
            _resolved(ns, "foaf:Organization"),
        )
        # schema:Organization type
        assert has_triple(
            store,
            org_iri,
            _resolved(ns, "rdf:type"),
            _resolved(ns, "schema:Organization"),
        )
        # schema:name
        assert has_triple(
            store,
            org_iri,
            _resolved(ns, "schema:name"),
            Literal("Stanford University"),
        )
        # schema:addressCountry
        assert has_triple(
            store,
            org_iri,
            _resolved(ns, "schema:addressCountry"),
            Literal("US"),
        )

    def test_emits_reifier_annotation(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj()

        result = mapper.map(proj, store, context)

        assert result.quoted_triples_added > 0
        assert count_reified_annotations(store) > 0

    def test_annotation_contains_expected_predicates(self) -> None:
        """Verify annotation predicates appear on reifier blank nodes."""
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj()

        mapper.map(proj, store, context)

        ns = context.namespaces
        aff_with = _resolved(ns, "skg:affiliatedWith")
        issued = _resolved(ns, "dcterms:issued")
        confidence = _resolved(ns, "skg:confidenceScore")
        source = _resolved(ns, "skg:sourceSystem")

        found_aff_with = False
        found_issued = False
        found_confidence = False
        found_source = False
        for quad in store.quads_for_pattern(None, None, None, None):
            if quad.predicate == aff_with:
                found_aff_with = True
            if quad.predicate == issued:
                found_issued = True
            if quad.predicate == confidence:
                found_confidence = True
            if quad.predicate == source:
                found_source = True

        assert found_aff_with, "Missing skg:affiliatedWith annotation"
        assert found_issued, "Missing dcterms:issued annotation"
        assert found_confidence, "Missing skg:confidenceScore annotation"
        assert found_source, "Missing skg:sourceSystem annotation"

    def test_annotation_confidence_has_xsd_decimal(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj()

        mapper.map(proj, store, context)

        ns = context.namespaces
        xsd_decimal = _resolved(ns, "xsd:decimal")
        conf_pred = _resolved(ns, "skg:confidenceScore")

        found = False
        for quad in store.quads_for_pattern(None, None, None, None):
            if (
                quad.predicate == conf_pred
                and isinstance(quad.object, Literal)
                and quad.object.datatype == xsd_decimal
            ):
                found = True
        assert found, "confidenceScore should have xsd:decimal datatype"


class TestAffiliationsMapperMissingPubYear:
    """Missing ``core.publication_year`` → no ``dcterms:issued`` annotation."""

    def test_omits_dcterms_issued(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj(pub_year=None)

        mapper.map(proj, store, context)

        ns = context.namespaces
        issued = _resolved(ns, "dcterms:issued")
        for quad in store.quads_for_pattern(None, None, None, None):
            assert quad.predicate != issued, (
                "dcterms:issued should not appear when pub_year is missing"
            )

    def test_other_annotations_still_present(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj(pub_year=None)

        mapper.map(proj, store, context)

        ns = context.namespaces
        assert has_triple(
            store,
            NamedNode(f"{PAPER_BASE}org_{slug('Stanford University')}"),
            _resolved(ns, "schema:name"),
            Literal("Stanford University"),
        )


class TestAffiliationsMapperAuthorIdNotFound:
    """``author_id`` not matching any core author → link skipped."""

    def test_skips_link_with_unmatched_author(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        # Author in core has different author_id than the one in the link
        authors = [{"author_id": "other_auth", "name": "Bob Other"}]
        links = [make_aff_link(author_id="unmatched_id")]
        proj = make_paper_proj(authors=authors, aff_links=links)

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0

    def test_skips_link_with_no_author_id(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        links = [{"raw_affiliation_id": AFF_ID}]  # no author_id
        proj = make_paper_proj(aff_links=links)

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0, "No org quads should be added"
        assert result.quoted_triples_added == 0, "No annotations should be added"


class TestAffiliationsMapperNoOrgType:
    """``emit_organization_type: false`` → ``skg:Organization`` omitted."""

    def test_skg_organization_omitted(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context(emit_org_type=False)
        proj = make_paper_proj()

        mapper.map(proj, store, context)

        ns = context.namespaces
        org_iri = NamedNode(f"{PAPER_BASE}org_{slug('Stanford University')}")

        # skg:Organization should NOT be emitted
        assert not has_triple(
            store,
            org_iri,
            _resolved(ns, "rdf:type"),
            _resolved(ns, "skg:Organization"),
        )

    def test_foaf_and_schema_organization_still_emitted(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context(emit_org_type=False)
        proj = make_paper_proj()

        mapper.map(proj, store, context)

        ns = context.namespaces
        org_iri = NamedNode(f"{PAPER_BASE}org_{slug('Stanford University')}")

        assert has_triple(
            store,
            org_iri,
            _resolved(ns, "rdf:type"),
            _resolved(ns, "foaf:Organization"),
        )
        assert has_triple(
            store,
            org_iri,
            _resolved(ns, "rdf:type"),
            _resolved(ns, "schema:Organization"),
        )


class TestAffiliationsMapperEmptyLinks:
    """``author_affiliation_links`` empty/missing → no-op."""

    def test_empty_links_list(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj(aff_links=[])

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0

    def test_missing_links_key(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj()
        # Remove the key entirely
        del proj["affiliations"]["author_affiliation_links"]

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0


class TestAffiliationsMapperMissingExtractedAffs:
    """Missing ``extracted_affiliations`` → link gracefully skipped."""

    def test_link_aff_id_not_in_extracted(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        extracted = {"other_aff": make_extracted_aff()}
        links = [make_aff_link(raw_aff_id="missing_aff")]
        proj = make_paper_proj(aff_links=links, extracted_affs=extracted)

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0

    def test_extracted_affiliations_is_empty_dict(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        links = [make_aff_link()]
        proj = make_paper_proj(aff_links=links, extracted_affs={})

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0

    def test_extracted_affiliations_key_missing(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj()
        del proj["affiliations"]["extracted_affiliations"]

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0


class TestAffiliationsMapperMissingCoreAuthors:
    """``core.authors`` missing → no author IRIs → no annotations."""

    def test_authors_list_empty(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj(authors=[])

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0

    def test_authors_key_missing(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj()
        del proj["core"]["authors"]

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0

    def test_authors_not_a_list(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj(authors="not_a_list")  # type: ignore[arg-type]

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0


class TestAffiliationsMapperEdgeCases:
    """Additional edge cases for defensive mapping."""

    def test_empty_paper_id(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj()
        proj["paper_id"] = ""

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0

    def test_missing_core_block(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj()
        del proj["core"]

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0

    def test_missing_affiliations_block(self) -> None:
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        proj = make_paper_proj()
        del proj["affiliations"]

        result = mapper.map(proj, store, context)

        assert result.quads_added == 0
        assert result.quoted_triples_added == 0

    def test_confidence_and_strategy_optional(self) -> None:
        """Links without confidence/strategy still produce annotation."""
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()
        links = [make_aff_link(confidence=None, strategy=None)]
        proj = make_paper_proj(aff_links=links)

        result = mapper.map(proj, store, context)

        # Org node should still be emitted
        assert result.quads_added > 0
        # Annotation should exist (affiliatedWith + dcterms:issued)
        assert result.quoted_triples_added > 0

        ns = context.namespaces
        confidence_pred = _resolved(ns, "skg:confidenceScore")
        source_pred = _resolved(ns, "skg:sourceSystem")
        for quad in store.quads_for_pattern(None, None, None, None):
            assert quad.predicate != confidence_pred, (
                "confidenceScore should not appear when confidence is None"
            )
            assert quad.predicate != source_pred, (
                "sourceSystem should not appear when strategy is None"
            )

    def test_multiple_authors_multiple_links(self) -> None:
        """Multiple author→org links each produce their own annotations."""
        mapper = AffiliationsMapper()
        store = Store()
        context = make_context()

        authors = [
            {"author_id": "auth_01", "name": "Alice"},
            {"author_id": "auth_02", "name": "Bob"},
        ]
        extracted = {
            "aff_01": make_extracted_aff(institution="MIT", country="US", raw_string="MIT US"),
            "aff_02": make_extracted_aff(
                institution="Stanford", country="US", raw_string="Stanford US"
            ),
        }
        links = [
            make_aff_link(author_id="auth_01", raw_aff_id="aff_01"),
            make_aff_link(author_id="auth_02", raw_aff_id="aff_02"),
        ]
        proj = make_paper_proj(authors=authors, aff_links=links, extracted_affs=extracted)

        result = mapper.map(proj, store, context)

        assert result.quads_added >= 6  # 3 type triples per org (emit_org_type=True)
        assert result.quoted_triples_added >= 8  # 4 annotations per link


class TestAffiliationsMapperDeterminism:
    """Same input + config = same output (deterministic)."""

    def test_deterministic_output(self) -> None:
        mapper = AffiliationsMapper()
        context = make_context()
        proj = make_paper_proj()

        store1 = Store()
        mapper.map(proj, store1, context)

        store2 = Store()
        mapper.map(proj, store2, context)

        quads1 = list(store1.quads_for_pattern(None, None, None, None))
        quads2 = list(store2.quads_for_pattern(None, None, None, None))

        assert len(quads1) == len(quads2)
