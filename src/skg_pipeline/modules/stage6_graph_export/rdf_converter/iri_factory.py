"""Deterministic IRI minting for all entity types in the SKG pipeline.

See ``docs/designs/pipelines/06-graph-export/modules/rdf-converter.md`` §5.4
for the class contract and §6.1 for the IRI pattern table.
"""

from __future__ import annotations

import unicodedata
from hashlib import blake2s
from typing import Literal

from pyoxigraph import NamedNode

from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import (
    IDENTIFIER_SCHEMES,
    Namespaces,
)


def slug(s: str) -> str:
    """Convert a string to a URL-safe slug.

    Steps: lowercase, NFKD normalize, remove non-``[a-z0-9]`` characters,
    replace runs of non-matching chars with ``_``, strip leading/trailing ``_``.

    Args:
        s: Input string to slugify.

    Returns:
        Slug string safe for use in IRIs. Returns ``"_"`` when the result
        would be empty.
    """
    normalized = unicodedata.normalize("NFKD", s.lower())
    ascii_chars: list[str] = []
    for c in normalized:
        if "a" <= c <= "z" or "0" <= c <= "9":
            ascii_chars.append(c)
        else:
            if ascii_chars and ascii_chars[-1] != "_":
                ascii_chars.append("_")
    # Strip leading/trailing underscores
    result = "".join(ascii_chars).strip("_")
    return result if result else "_"


def short_hash(s: str, length: int = 8) -> str:
    """Compute a short hex hash of the input string.

    Uses BLAKE2s and returns the first ``length`` hex characters.

    Args:
        s: Input string to hash.
        length: Number of hex characters to return (default 8).

    Returns:
        Hex digest prefix.
    """
    return blake2s(s.encode("utf-8"), digest_size=length).hexdigest()[:length]


class IriFactory:
    """Deterministic IRI minting factory.

    Most public methods return ``pyoxigraph.NamedNode | None`` — returning
    ``None`` when inputs are insufficient to mint a meaningful IRI.
    The following methods always return a ``NamedNode`` (their inputs are
    assumed non-empty at call sites): ``paper()``, ``venue_track()``,
    ``venue_presentation()``, ``identifier_scheme()``.

    Attributes:
        base_iri: Base IRI for core ABox resources (defaults to ``skgr:``).
        namespaces: Canonical namespace definitions.
    """

    def __init__(
        self,
        base_iri: str | None = None,
        namespaces: Namespaces | None = None,
    ) -> None:
        """Initialize the IRI factory.

        Args:
            base_iri: Base IRI for minting resource IRIs. If ``None``, uses
                ``namespaces.skgr``.
            namespaces: Canonical namespace definitions. Creates default if
                ``None``.
        """
        self._ns = namespaces or Namespaces()
        self._base = base_iri or self._ns.skgr

    def _nn(self, iri: str) -> NamedNode:
        """Create a NamedNode from an IRI string.

        Args:
            iri: Full IRI string.

        Returns:
            NamedNode for the given IRI.
        """
        return NamedNode(iri)

    def paper(self, paper_id: str) -> NamedNode | None:
        """Mint a ScholarlyWork IRI.

        Pattern: ``skgr:paper_{paper_id}``

        Args:
            paper_id: 64-char hex digest.

        Returns:
            NamedNode for the paper, or ``None`` if paper_id is empty.
        """
        if not paper_id:
            return None
        return self._nn(f"{self._base}paper_{paper_id}")

    def author(
        self,
        *,
        author_id: str | None = None,
        primary_source: str | None = None,
        name: str | None = None,
    ) -> NamedNode | None:
        """Mint a Person (author) IRI.

        Preferred pattern (has both ``author_id`` and ``primary_source``)::

            skgr:author_{primary_source}_{author_id}

        Fallback pattern (only ``name``)::

            skgr:author_{slug(name)}_{shortHash(name)}

        Args:
            author_id: Author identifier from upstream system.
            primary_source: Source system name (e.g., ``"openreview"``).
            name: Author display name.

        Returns:
            NamedNode if inputs are sufficient, ``None`` otherwise.
        """
        if author_id and primary_source:
            return self._nn(f"{self._base}author_{primary_source}_{author_id}")
        if name:
            name_slug = slug(name)
            name_hash = short_hash(name)
            return self._nn(f"{self._base}author_{name_slug}_{name_hash}")
        return None

    def organization(
        self,
        *,
        institution: str | None = None,
        raw_string: str | None = None,
    ) -> NamedNode | None:
        """Mint an Organization IRI.

        Preferred pattern (has ``institution``)::

            skgr:org_{slug(institution)}

        Fallback pattern (only ``raw_string``)::

            skgr:org_{slug(raw_string)}_{shortHash(raw_string)}

        Args:
            institution: Clean institution name.
            raw_string: Raw affiliation string.

        Returns:
            NamedNode if inputs are sufficient, ``None`` otherwise.
        """
        if institution:
            return self._nn(f"{self._base}org_{slug(institution)}")
        if raw_string:
            raw_slug = slug(raw_string)
            raw_hash = short_hash(raw_string)
            if raw_slug or raw_hash:
                return self._nn(f"{self._base}org_{raw_slug}_{raw_hash}")
        return None

    def venue(
        self, name: str | None = None, year: int | None = None
    ) -> NamedNode | None:
        """Mint a Conference (venue) IRI.

        Pattern: ``skgr:venue_{slug(name)}_{publication_year}``

        Args:
            name: Venue name (e.g., ``"NeurIPS"``).
            year: Publication year.

        Returns:
            NamedNode if both ``name`` and ``year`` are present, ``None``
            otherwise.
        """
        if not name or year is None or year <= 0:
            return None
        return self._nn(f"{self._base}venue_{slug(name)}_{year}")

    def venue_track(self, track_label: str, *, venue: str) -> NamedNode:
        """Mint a venue track seed IRI.

        Pattern: ``skgr-{venue}:track{safe_label}`` where ``safe_label`` is the
        track label with spaces removed and ``&`` replaced by ``And``.

        Args:
            track_label: Track label (e.g., ``"Main"``, ``"Workshop"``).
            venue: Lowercase venue identifier (e.g., ``"neurips"``, ``"icml"``).

        Returns:
            NamedNode for the track seed individual.

        Raises:
            ValueError: If the venue is not registered in the namespace config.
        """
        ns = self._ns.resource_ns(venue)
        if ns is None:
            raise ValueError(f"Venue '{venue}' not found in resource namespaces")
        safe_label = track_label.replace(" ", "").replace("&", "And")
        return self._nn(f"{ns}track{safe_label}")

    def venue_presentation(self, presentation_type: str, *, venue: str) -> NamedNode:
        """Mint a venue presentation type seed IRI.

        Pattern: ``skgr-{venue}:presentation{presentation_type}``.

        Args:
            presentation_type: Presentation type label (e.g., ``"Oral"``, ``"Poster"``).
            venue: Lowercase venue identifier (e.g., ``"neurips"``, ``"icml"``).

        Returns:
            NamedNode for the presentation type seed individual.

        Raises:
            ValueError: If the venue is not registered in the namespace config.
        """
        ns = self._ns.resource_ns(venue)
        if ns is None:
            raise ValueError(f"Venue '{venue}' not found in resource namespaces")
        return self._nn(f"{ns}presentation{presentation_type}")

    def venue_resource_ns(self, venue: str) -> str:
        """Return the resource base IRI for a given venue.

        Args:
            venue: Lowercase venue identifier (e.g. ``"neurips"``, ``"icml"``).

        Returns:
            Resource base IRI string.

        Raises:
            ValueError: If the venue is not registered in
                ``base_iri_by_venue`` config.
        """
        ns = self._ns.resource_ns(venue)
        if ns is None:
            raise ValueError(
                f"Venue '{venue}' not found in base_iri_by_venue config. "
                f"Registered venues: {list(self._ns.venue_resource_ns.keys())}"
            )
        return ns

    def source_topic(
        self, scheme: Literal["arxiv", "cso"], code: str
    ) -> NamedNode | None:
        """Mint a SourceTopic IRI.

        Pattern: ``skgr:{scheme}_{slug(code)}``

        Args:
            scheme: Topic source scheme (``"arxiv"`` or ``"cso"``).
            code: Topic code or label.

        Returns:
            NamedNode if ``code`` is non-empty, ``None`` otherwise.
        """
        if not code:
            return None
        return self._nn(f"{self._base}{scheme}_{slug(code)}")

    def ml_entity(
        self, entity_type: str, normalized_name: str
    ) -> NamedNode | None:
        """Mint an ML entity IRI.

        Pattern::

            skgr:{entity_type}_{slug(normalized_name)}_{shortHash(normalized_name)}

        Args:
            entity_type: Semantic entity type (e.g., ``"Task"``, ``"Model"``,
                ``"Dataset"``).
            normalized_name: Normalized entity name.

        Returns:
            NamedNode if ``normalized_name`` is non-empty, ``None`` otherwise.
        """
        if not normalized_name:
            return None
        return self._nn(
            f"{self._base}{slug(entity_type)}_{slug(normalized_name)}_{short_hash(normalized_name)}"
        )

    def identifier_scheme(self, scheme_name: str) -> NamedNode:
        """Mint an IdentifierScheme IRI.

        Two-tier resolution:
        1. Core schemes (doi, arxiv, openreview) are resolved via the
           ``IDENTIFIER_SCHEMES`` mapping into the core ``skgr:`` namespace.
        2. Venue-specific schemes use ``venue:localName`` format, resolved
           via ``resource_ns(venue)``.

        Args:
            scheme_name: Scheme identifier, e.g. ``"doi"``, ``"arxiv"``,
                ``"openreview"``, or ``"neurips:customScheme"``.

        Returns:
            NamedNode for the identifier scheme.

        Raises:
            ValueError: If the scheme name is unknown or the venue is not
                registered in ``base_iri_by_venue`` config.
        """
        # Tier 1: Core identifier schemes (doi, arxiv, openreview)
        if scheme_name in IDENTIFIER_SCHEMES:
            curie = IDENTIFIER_SCHEMES[scheme_name]
            prefix, local = curie.split(":", 1)
            if prefix == "skgr":
                return self._nn(f"{self._ns.skgr}{local}")
            if prefix == "skg":
                return self._nn(f"{self._ns.skg}{local}")
            raise ValueError(
                f"Unknown namespace prefix '{prefix}' in IDENTIFIER_SCHEMES for "
                f"scheme '{scheme_name}'"
            )

        # Tier 2: Venue-specific identifier schemes (venue:localName)
        if ":" in scheme_name:
            venue, local = scheme_name.split(":", 1)
            ns = self._ns.resource_ns(venue)
            if ns is not None:
                return self._nn(f"{ns}{local}")
            raise ValueError(
                f"Venue '{venue}' not found in resource namespaces for "
                f"identifier scheme '{scheme_name}'. "
                f"Registered venues: {list(self._ns.venue_resource_ns.keys())}"
            )

        # Unknown scheme
        raise ValueError(
            f"Unknown identifier scheme: '{scheme_name}'. "
            f"Expected a core scheme ({', '.join(IDENTIFIER_SCHEMES)}) or "
            f"a venue-specific scheme (venue:localName)."
        )
