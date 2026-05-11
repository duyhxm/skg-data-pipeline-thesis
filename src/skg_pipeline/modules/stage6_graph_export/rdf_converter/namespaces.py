"""Canonical namespace prefix→IRI mappings and ontology version constants."""

from __future__ import annotations

from dataclasses import dataclass, field

from pyoxigraph import NamedNode


@dataclass(frozen=True)
class Namespaces:
    """Canonical namespace prefix→IRI mappings for the SKG ontology v6.

    Venue-specific namespaces are populated dynamically from config via
    ``from_config()``, enabling per-venue resource and extension IRIs.

    Note on Python→Turtle prefix naming:
    - Hyphens in Turtle prefixes (e.g., ``skg-neurips:``) are mapped to
      underscores in Python attribute names (``skg_neurips``).
    - The ``prefixes()`` method handles the hyphen→underscore conversion
      automatically.
    """

    # TBox namespaces
    skg: str = "https://duyhxm.github.io/skg-ontology/core#"

    # Standard vocabularies
    dcterms: str = "http://purl.org/dc/terms/"
    schema: str = "https://schema.org/"
    foaf: str = "http://xmlns.com/foaf/0.1/"
    skos: str = "http://www.w3.org/2004/02/skos/core#"
    fabio: str = "http://purl.org/spar/fabio/"
    rdf: str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    rdfs: str = "http://www.w3.org/2000/01/rdf-schema#"
    xsd: str = "http://www.w3.org/2001/XMLSchema#"

    # Resource ABox namespaces
    skgr: str = "https://duyhxm.github.io/skg-ontology/resource/core/"

    # Venue-specific namespace dicts — populated from config
    venue_extension_ns: dict[str, str] = field(default_factory=dict)
    venue_resource_ns: dict[str, str] = field(default_factory=dict)

    def resource_ns(self, venue: str) -> str | None:
        """Return the resource IRI for a given venue key.

        Args:
            venue: Lowercase venue identifier (e.g. ``"neurips"``, ``"icml"``).

        Returns:
            Resource base IRI (e.g. ``"https://example.org/resource/neurips/"``)
            or ``None`` if the venue is unknown.
        """
        return self.venue_resource_ns.get(venue.lower())

    def extension_ns(self, venue: str) -> str | None:
        """Return the extension (TBox) IRI for a given venue key.

        Args:
            venue: Lowercase venue identifier (e.g. ``"neurips"``, ``"icml"``).

        Returns:
            Extension base IRI ending with ``#``
            (e.g. ``"https://example.org/neurips#"``)
            or ``None`` if the venue is unknown.
        """
        return self.venue_extension_ns.get(venue.lower())

    @classmethod
    def from_config(cls, output_config: dict) -> "Namespaces":
        """Build a Namespaces instance from the output stage configuration.

        Reads ``base_iri_by_venue`` from the config dict and populates
        the venue-specific resource and extension namespace dicts.

        The resource IRI is the raw base IRI (e.g.
        ``"http://example.org/neurips/"``). The extension IRI appends ``#``
        (replacing the trailing ``/`` if present).

        Args:
            output_config: Stage output configuration dict. Must contain
                ``base_iri_by_venue`` mapping venue keys to base IRIs.

        Returns:
            A new ``Namespaces`` instance with venue namespaces populated.
        """
        iris = output_config.get("base_iri_by_venue", {})
        resources: dict[str, str] = {}
        extensions: dict[str, str] = {}
        for venue_key, iri in iris.items():
            resources[venue_key] = iri
            extensions[venue_key] = iri.rstrip("/") + "#"
        return cls(venue_resource_ns=resources, venue_extension_ns=extensions)

    def prefixes(self) -> str:
        """Return Turtle ``@prefix`` declarations for all namespaces.

        Core prefixes (skg, dcterms, schema, etc.) are always included.
        Venue-specific prefixes (``skg-{venue}``, ``skgr-{venue}``) are
        added dynamically from the venue namespace dicts.
        """
        prefix_map: dict[str, str] = {
            "skg": self.skg,
            "dcterms": self.dcterms,
            "schema": self.schema,
            "foaf": self.foaf,
            "skos": self.skos,
            "fabio": self.fabio,
            "rdf": self.rdf,
            "rdfs": self.rdfs,
            "xsd": self.xsd,
            "skgr": self.skgr,
        }
        # Venue-specific TBox prefixes: skg-{venue}
        for venue_key in self.venue_extension_ns:
            prefix_map[f"skg-{venue_key}"] = self.venue_extension_ns[venue_key]
        # Venue-specific resource prefixes: skgr-{venue}
        for venue_key in self.venue_resource_ns:
            prefix_map[f"skgr-{venue_key}"] = self.venue_resource_ns[venue_key]

        lines = []
        for prefix, iri in prefix_map.items():
            lines.append(f"@prefix {prefix}: <{iri}> .")
        return "\n".join(lines) + "\n"

    def curie(self, prefix: str, local: str) -> NamedNode | None:
        """Resolve a CURIE (prefix:local) to a pyoxigraph NamedNode.

        Core prefixes (skg, dcterms, schema, foaf, skos, fabio, rdf, rdfs, xsd, skgr)
        are resolved from class fields. Venue-specific prefixes (skg-{venue}, skgr-{venue})
        are resolved from the venue namespace dicts.

        Args:
            prefix: CURIE prefix (e.g. ``"skg"``, ``"skg-neurips"``, ``"skgr-neurips"``).
            local: Local name (e.g. ``"hasTrack"``, ``"trackMain"``).

        Returns:
            NamedNode with full IRI, or ``None`` if the prefix is unknown.
        """
        core: dict[str, str] = {
            "skg": self.skg,
            "dcterms": self.dcterms,
            "schema": self.schema,
            "foaf": self.foaf,
            "skos": self.skos,
            "fabio": self.fabio,
            "rdf": self.rdf,
            "rdfs": self.rdfs,
            "xsd": self.xsd,
            "skgr": self.skgr,
        }
        if prefix in core:
            return NamedNode(f"{core[prefix]}{local}")

        # Venue-specific: skg-{venue}, skgr-{venue}
        parts = prefix.split("-", 1)
        if len(parts) != 2:
            return None
        tag, venue_key = parts
        if tag == "skg":
            iri = self.venue_extension_ns.get(venue_key)
        elif tag == "skgr":
            iri = self.venue_resource_ns.get(venue_key)
        else:
            iri = None
        if iri is None:
            return None
        return NamedNode(f"{iri}{local}")


# Ontology version constants — matches frozen v6.0.0
ONTOLOGY_VERSIONS: dict[str, str] = {
    "skg-core": "6.0.0",
    "skg-neurips-extension": "6.0.0",
    "skg-neurips-seed": "6.0.0",
}


# Well-known identifier scheme IRIs
IDENTIFIER_SCHEMES = {
    "doi": "skgr:doiScheme",
    "arxiv": "skgr:arxivScheme",
    "openreview": "skgr:openReviewScheme",
}
