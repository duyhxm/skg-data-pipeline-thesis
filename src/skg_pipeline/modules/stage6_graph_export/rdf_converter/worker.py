"""RdfConverterWorker: chains mappers in order, handles failure isolation.

See ``docs/designs/pipelines/06-graph-export/modules/rdf-converter.md`` §5.2
for the class contract and §7.6 for failure scenario classification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from logging import Logger
from typing import Any

from pyoxigraph import Store

from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base import (
    MapperContext,
    MapperResult,
)


@dataclass
class WorkerPaperResult:
    """Result of processing a single paper through the mapper chain.

    Attributes:
        paper_id: The paper identifier.
        success: Whether processing succeeded (all mappers completed or
            failed internally without crashing the worker).
        total_quads: Total regular triples emitted.
        total_quoted: Total reified triple annotations emitted.
        predicate_invalid_count: Total domain/range validation failures.
        failed_mappers: Names of mappers that raised internal exceptions.
        error: Error details if the worker itself crashed.
    """

    paper_id: str
    success: bool = True
    total_quads: int = 0
    total_quoted: int = 0
    predicate_invalid_count: int = 0
    failed_mappers: list[str] = field(default_factory=list)
    error: str | None = None


class RdfConverterWorker:
    """Process one paper through the mapper chain.

    The worker manages:

    - Ordered execution of all mappers
    - Dependency gating (e.g., affiliations_mapper needs core_mapper)
    - Mapper internal failure isolation (catch -> log -> continue -> paper SUCCESS)
    - Worker crash propagation (unhandled exception -> paper TERMINAL)
    """

    def __init__(
        self,
        mappers: list[Any],
        context: MapperContext,
        logger: Logger,
    ) -> None:
        """Initialize the worker.

        Args:
            mappers: List of mapper instances implementing BaseMapper protocol.
            context: Immutable mapper context.
            logger: Logger instance.
        """
        self._mappers = mappers
        self._context = context
        self._logger = logger

        # Build mapper name lookup for dependency checks.
        # Uses getattr with default so that mappers with property-based name
        # access do not crash __init__ when the property raises.
        self._mapper_names = {}
        for m in mappers:
            mname = getattr(m, "name", None)
            if mname is not None:
                self._mapper_names[mname] = m

    def process_paper(
        self, paper_proj: dict[str, Any], store: Store
    ) -> WorkerPaperResult:
        """Process one paper through the mapper chain.

        Args:
            paper_proj: Paper projection dict from MongoDB.
            store: Shared pyoxigraph Store.

        Returns:
            WorkerPaperResult with aggregated counters.

        Raises:
            Exception: If an unhandled error occurs (worker crash -> TERMINAL).
                Internal mapper exceptions are caught and do NOT propagate.
        """
        paper_id = paper_proj.get("paper_id", "unknown")
        result = WorkerPaperResult(paper_id=paper_id)

        try:
            for mapper in self._mappers:
                mapper_name = getattr(mapper, "name", "unknown")

                # Dependency gating: affiliations_mapper requires core_mapper
                if mapper_name == "affiliations":
                    core_mapper = self._mapper_names.get("core")
                    if core_mapper is None or not self._is_mapper_enabled("core"):
                        self._logger.warning(
                            "Affiliations mapper requires core_mapper -- skipping "
                            "(core_mapper not found or disabled)"
                        )
                        continue

                # Check if mapper is enabled in config
                if not self._is_mapper_enabled(mapper_name):
                    continue

                try:
                    mapper_result = mapper.map(
                        paper_proj, store, self._context
                    )
                    if isinstance(mapper_result, MapperResult):
                        result.total_quads += mapper_result.quads_added
                        result.total_quoted += (
                            mapper_result.quoted_triples_added
                        )
                        result.predicate_invalid_count += (
                            mapper_result.predicate_invalid_count
                        )
                except MemoryError:
                    # MemoryError propagates -- TERMINAL paper, not internal failure
                    raise
                except Exception as e:
                    # Mapper internal failure -- caught, logged, paper still SUCCESS
                    self._logger.error(
                        "Mapper '%s' failed internally for paper %s: %s",
                        mapper_name,
                        paper_id,
                        str(e),
                        extra={
                            "error_class": type(e).__name__,
                            "error_message": str(e),
                        },
                    )
                    result.failed_mappers.append(mapper_name)
                    # Continue to next mapper

            return result

        except MemoryError:
            # Memory errors propagate -- these are TERMINAL
            result.success = False
            result.error = f"Out of memory processing paper {paper_id}"
            raise

        except Exception:
            # Any other unhandled error -- worker crash = TERMINAL paper
            result.success = False
            result.error = f"Worker crashed processing paper {paper_id}"
            raise

    def _is_mapper_enabled(self, mapper_name: str) -> bool:
        """Check if a mapper is enabled in the config.

        Args:
            mapper_name: Name of the mapper (e.g., 'core', 'source').

        Returns:
            True if the mapper is enabled (defaults to True when config is
            missing or incomplete).
        """
        config = self._context.config or {}
        mappers_config = config.get("mappers", {}) or {}
        mapper_cfg = mappers_config.get(mapper_name, {}) or {}
        if isinstance(mapper_cfg, dict):
            return mapper_cfg.get("enabled", True)
        return True
