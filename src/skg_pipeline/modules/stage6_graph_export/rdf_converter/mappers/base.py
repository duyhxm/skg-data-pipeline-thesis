"""Base mapper port, context, result types, and configuration models for the rdf_converter module.

All concrete mappers (core, source, affiliations, semantics, citations) follow the
protocol defined in this module.

See ``docs/designs/pipelines/06-graph-export/modules/rdf-converter.md`` §5.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from logging import Logger
from typing import Any, Protocol

from pyoxigraph import Store

from skg_pipeline.modules.stage6_graph_export.rdf_converter.iri_factory import (
    IriFactory,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import (
    Namespaces,
)


@dataclass
class MapperResult:
    """Result of a single mapper invocation.

    Attributes:
        quads_added: Number of regular triples (quads) added to the store.
        quoted_triples_added: Number of RDF 1.2 reifier annotation triples added.
        predicate_invalid_count: Number of domain/range validation failures
            (only used by semantics_mapper).
    """

    quads_added: int = 0
    quoted_triples_added: int = 0
    predicate_invalid_count: int = 0

    def __iadd__(self, other: MapperResult) -> MapperResult:
        """Accumulate counters from another result (``+=`` support)."""
        self.quads_added += other.quads_added
        self.quoted_triples_added += other.quoted_triples_added
        self.predicate_invalid_count += other.predicate_invalid_count
        return self


@dataclass(frozen=True)
class MapperContext:
    """Context passed to every mapper invocation.

    Attributes:
        config: Effective configuration dict for the rdf_converter module
            (merged from YAML defaults and runtime overrides). Mappers access
            their own sub-config via ``config.get("mappers", {}).get("<name>", {})``.
        iri_factory: Deterministic IRI minting factory.
        namespaces: Canonical namespace prefix->IRI mappings.
        logger: Structured logger instance.
        venue: Canonical venue name for the pipeline run (e.g. "NeurIPS").
            Passed to IriFactory methods for venue-specific IRI minting.
    """

    config: dict[str, Any]
    iri_factory: IriFactory
    namespaces: Namespaces
    logger: Logger
    venue: str


class BaseMapper(Protocol):
    """Protocol for all rdf_converter mappers.

    Each mapper is a stateless lookup+emit function: read fields from the
    paper projection dict, convert to RDF triples/annotations, add to the
    shared pyoxigraph Store. Missing data -> no-op (never raises).

    Attributes:
        name: Unique mapper name (used in config lookups and event payloads).
    """

    name: str

    def map(
        self,
        paper_proj: dict[str, Any],
        store: Store,
        context: MapperContext,
    ) -> MapperResult:
        """Map a paper projection to RDF triples in the shared store.

        Args:
            paper_proj: Data projection of a PaperDocument (dict with keys
                matching the projection fields list).
            store: Shared pyoxigraph Store (all mappers write to the same store).
            context: Mapper context with config, IRI factory, namespaces, logger.

        Returns:
            MapperResult with counters for quads and quoted triples added.
        """
        ...
