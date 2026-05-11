"""Tests for rdf_converter worker.

Covers both happy-path and failure scenarios from
``docs/designs/pipelines/06-graph-export/modules/rdf-converter.md``
§5.2 (dependency gating, mapper isolation) and §7.6 (failure classification).
"""

from __future__ import annotations

from logging import Logger

import pytest
from pyoxigraph import Store

from skg_pipeline.modules.stage6_graph_export.rdf_converter.iri_factory import IriFactory
from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base import (
    MapperContext,
    MapperResult,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.namespaces import Namespaces
from skg_pipeline.modules.stage6_graph_export.rdf_converter.worker import (
    RdfConverterWorker,
)


# ── Mock Mappers ───────────────────────────────────────────────────────────────


class MockMapper:
    """A deterministic mock mapper for testing worker behavior."""

    def __init__(
        self,
        name: str,
        quads: int = 1,
        quoted: int = 0,
        invalid: int = 0,
        raise_on_map: bool = False,
    ) -> None:
        self.name = name
        self._quads = quads
        self._quoted = quoted
        self._invalid = invalid
        self._raise = raise_on_map

    def map(
        self,
        paper_proj: dict,
        store: Store,
        context: MapperContext,
    ) -> MapperResult:
        """Return a fixed MapperResult or raise if configured."""
        if self._raise:
            msg = f"Mock {self.name} mapper failed"
            raise ValueError(msg)
        return MapperResult(
            quads_added=self._quads,
            quoted_triples_added=self._quoted,
            predicate_invalid_count=self._invalid,
        )


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def ns() -> Namespaces:
    return Namespaces()


@pytest.fixture
def iri_factory(ns: Namespaces) -> IriFactory:
    return IriFactory(base_iri=ns.skgr, namespaces=ns)


@pytest.fixture
def default_config() -> dict:
    """Config with all 5 mappers enabled by default."""
    return {
        "mappers": {
            "core": {"enabled": True},
            "source": {"enabled": True},
            "affiliations": {"enabled": True},
            "semantics": {"enabled": True},
            "citations": {"enabled": True},
        },
    }


@pytest.fixture
def context(
    ns: Namespaces,
    iri_factory: IriFactory,
    default_config: dict,
) -> MapperContext:
    return MapperContext(
        config=default_config,
        iri_factory=iri_factory,
        namespaces=ns,
        logger=Logger("test_worker"),
        venue="test",
    )


@pytest.fixture
def paper_proj() -> dict:
    return {"paper_id": "test123", "core": {"title": "Test Paper"}}


@pytest.fixture
def store() -> Store:
    return Store()


# ── Tests: Happy Path ─────────────────────────────────────────────────────────


class TestHappyPath:
    """Tests for normal operation: mappers chain correctly, counters aggregate."""

    def test_chains_mappers_aggregates_counters(
        self,
        context: MapperContext,
        paper_proj: dict,
        store: Store,
    ) -> None:
        """Five mappers run in order; total counters are summed correctly."""
        mappers = [
            MockMapper("core", quads=3, quoted=1),
            MockMapper("source", quads=5, quoted=2),
            MockMapper("affiliations", quads=4, quoted=0, invalid=1),
            MockMapper("semantics", quads=4, quoted=0, invalid=1),
            MockMapper("citations", quads=2, quoted=1),
        ]
        worker = RdfConverterWorker(mappers, context, Logger("test"))
        result = worker.process_paper(paper_proj, store)

        assert result.success is True
        assert result.total_quads == 18  # 3+5+4+4+2
        assert result.total_quoted == 4  # 1+2+0+0+1
        assert result.predicate_invalid_count == 2  # 1+1
        assert result.failed_mappers == []

    def test_empty_mapper_list(
        self,
        context: MapperContext,
        paper_proj: dict,
        store: Store,
    ) -> None:
        """Empty mapper list yields zero counters and no error."""
        worker = RdfConverterWorker([], context, Logger("test"))
        result = worker.process_paper(paper_proj, store)

        assert result.success is True
        assert result.total_quads == 0
        assert result.total_quoted == 0
        assert result.predicate_invalid_count == 0
        assert result.failed_mappers == []

    def test_missing_block_results_in_noop(
        self,
        context: MapperContext,
        store: Store,
    ) -> None:
        """Paper with minimal data produces zero triples but is still SUCCESS."""
        worker = RdfConverterWorker(
            [MockMapper("core", quads=0)],
            context,
            Logger("test"),
        )
        result = worker.process_paper({"paper_id": "empty"}, store)

        assert result.success is True
        assert result.total_quads == 0


# ── Tests: Mapper Failure Isolation ───────────────────────────────────────────


class TestMapperFailureIsolation:
    """Per-mapper exceptions are caught; paper remains SUCCESS."""

    def test_internal_mapper_error_caught_remaining_mappers_run(
        self,
        context: MapperContext,
        paper_proj: dict,
        store: Store,
    ) -> None:
        """A failing mapper is caught; subsequent mappers still execute."""
        mappers = [
            MockMapper("core", quads=3),
            MockMapper("failing", quads=0, raise_on_map=True),
            MockMapper("citations", quads=2),
        ]
        worker = RdfConverterWorker(mappers, context, Logger("test"))
        result = worker.process_paper(paper_proj, store)

        # Internal catch = paper SUCCESS
        assert result.success is True
        # core (3) + failing (0) + citations (2)
        assert result.total_quads == 5
        assert "failing" in result.failed_mappers
        assert len(result.failed_mappers) == 1

    def test_multiple_mapper_failures_accumulate(
        self,
        context: MapperContext,
        paper_proj: dict,
        store: Store,
    ) -> None:
        """Multiple failing mappers are all recorded."""
        mappers = [
            MockMapper("m1", quads=2, raise_on_map=True),
            MockMapper("m2", quads=3, raise_on_map=True),
            MockMapper("m3", quads=4),
        ]
        worker = RdfConverterWorker(mappers, context, Logger("test"))
        result = worker.process_paper(paper_proj, store)

        assert result.success is True
        # Both failing mappers recorded
        assert "m1" in result.failed_mappers
        assert "m2" in result.failed_mappers
        # Only m3 contributed quads
        assert result.total_quads == 4


# ── Tests: Worker Crash Propagation ───────────────────────────────────────────


class TestWorkerCrashPropagation:
    """Unhandled exceptions outside the per-mapper try/except propagate."""

    def test_crash_on_non_dict_paper_proj(
        self,
        context: MapperContext,
        store: Store,
    ) -> None:
        """A non-dict paper_proj triggers AttributeError before mapper loop."""
        mappers = [MockMapper("core", quads=3)]
        worker = RdfConverterWorker(mappers, context, Logger("test"))

        with pytest.raises(AttributeError):
            worker.process_paper(None, store)  # type: ignore[arg-type]

    def test_crash_on_memory_error(
        self,
        context: MapperContext,
        paper_proj: dict,
        store: Store,
    ) -> None:
        """MemoryError in a mapper propagates (TERMINAL, not caught)."""
        class OomMapper:
            name = "oom"
            def map(self, paper_proj, store, context):
                raise MemoryError("Out of memory")

        mappers = [OomMapper()]
        worker = RdfConverterWorker(mappers, context, Logger("test"))

        with pytest.raises(MemoryError):
            worker.process_paper(paper_proj, store)


# ── Tests: Dependency Gating ──────────────────────────────────────────────────


class TestDependencyGating:
    """affiliations_mapper auto-skips when core_mapper is missing or disabled."""

    def test_affiliations_skipped_when_core_mapper_disabled(
        self,
        context: MapperContext,
        paper_proj: dict,
        store: Store,
    ) -> None:
        """Affiliations mapper skipped when core_mapper is disabled."""
        context.config["mappers"]["core"]["enabled"] = False  # type: ignore[index]
        mappers = [
            MockMapper("core", quads=0),
            MockMapper("affiliations", quads=5),
            MockMapper("citations", quads=2),
        ]
        worker = RdfConverterWorker(mappers, context, Logger("test"))
        result = worker.process_paper(paper_proj, store)

        # core disabled + affiliations skipped + citations ran
        assert result.success is True
        assert result.total_quads == 2  # only citations contributed

    def test_affiliations_skipped_when_core_mapper_missing(
        self,
        context: MapperContext,
        paper_proj: dict,
        store: Store,
    ) -> None:
        """Affiliations mapper skipped when core_mapper is not in the list."""
        # Remove core mapper config entry to simulate mapper not being in the list
        context.config["mappers"].pop("core", None)  # type: ignore[attr-defined]
        mappers = [
            # No core mapper in the list
            MockMapper("affiliations", quads=5),
            MockMapper("citations", quads=2),
        ]
        worker = RdfConverterWorker(mappers, context, Logger("test"))
        result = worker.process_paper(paper_proj, store)

        # affiliations skipped (no core mapper found), citations ran
        assert result.success is True
        assert result.total_quads == 2

    def test_affiliations_runs_when_core_enabled(
        self,
        context: MapperContext,
        paper_proj: dict,
        store: Store,
    ) -> None:
        """Affiliations mapper runs normally when core_mapper is enabled."""
        mappers = [
            MockMapper("core", quads=3),
            MockMapper("affiliations", quads=5),
            MockMapper("citations", quads=2),
        ]
        worker = RdfConverterWorker(mappers, context, Logger("test"))
        result = worker.process_paper(paper_proj, store)

        assert result.success is True
        assert result.total_quads == 10  # 3 + 5 + 2


# ── Tests: Config-driven Mapper Enable/Disable ────────────────────────────────


class TestMapperEnableDisable:
    """Mappers respect the enabled/disabled flag in config."""

    def test_disabled_mapper_skipped(
        self,
        context: MapperContext,
        paper_proj: dict,
        store: Store,
    ) -> None:
        """A mapper with enabled=False in config is skipped."""
        context.config["mappers"]["source"]["enabled"] = False  # type: ignore[index]
        mappers = [
            MockMapper("core", quads=3),
            MockMapper("source", quads=5),
            MockMapper("citations", quads=2),
        ]
        worker = RdfConverterWorker(mappers, context, Logger("test"))
        result = worker.process_paper(paper_proj, store)

        # core + citations only (source disabled)
        assert result.total_quads == 5

    def test_is_mapper_enabled_default_true(self, store: Store) -> None:
        """Mapper defaults to enabled when config lacks its entry."""
        ns = Namespaces()
        iri = IriFactory()
        config: dict = {"mappers": {}}
        ctx = MapperContext(
            config=config,
            iri_factory=iri,
            namespaces=ns,
            logger=Logger("test_default"),
            venue="test",
        )
        mappers = [MockMapper("core", quads=1)]
        worker = RdfConverterWorker(mappers, ctx, Logger("test"))

        assert worker._is_mapper_enabled("core") is True

    def test_all_mappers_disabled_skips_all(
        self,
        context: MapperContext,
        paper_proj: dict,
        store: Store,
    ) -> None:
        """All mappers disabled yields zero quads."""
        for cfg in context.config.get("mappers", {}).values():  # type: ignore[union-attr]
            cfg["enabled"] = False
        mappers = [
            MockMapper("core", quads=3),
            MockMapper("source", quads=5),
            MockMapper("affiliations", quads=4),
            MockMapper("semantics", quads=4),
            MockMapper("citations", quads=2),
        ]
        worker = RdfConverterWorker(mappers, context, Logger("test"))
        result = worker.process_paper(paper_proj, store)

        assert result.total_quads == 0
        assert result.success is True
