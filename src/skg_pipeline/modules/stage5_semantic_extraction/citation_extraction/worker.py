"""Worker logic for citation extraction.

The worker delegates all extraction logic to :class:`ExtractionOrchestrator`
via the :func:`build_citation_orchestrator` factory.  The worker is
responsible for:

* Initialising the orchestration context from caller-provided parameters.
* Building the orchestrator and running it.
* Extracting results (``parsed_refs``) and telemetry from the context.

Per-step lifecycle events are emitted by :class:`LoggingOrchestrationHook`
inside the orchestrator.
"""

from __future__ import annotations

from typing import Any

from skg_pipeline.infrastructure.base_clients.llm.port import LlmPort
from skg_pipeline.infrastructure.logging import get_logger
from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.orchestrator import (
    CitationOrchestrationContext,
    build_citation_orchestrator,
)

logger = get_logger(__name__)


class CitationExtractionWorker:
    """Extract structured citation data from raw reference text using LLM.

    The worker is a thin adaptor between the workflow and the
    :class:`ExtractionOrchestrator`.  It owns the LLM port and model
    configuration, and delegates per-chunk extraction to the orchestrator.
    """

    def __init__(
        self,
        *,
        llm: LlmPort,
        model_name: str,
        use_guided_decoding: bool = True,
        run_id: str | None = None,
    ) -> None:
        """Initialise the worker.

        Args:
            llm: LLM port for inference.
            model_name: Model identifier passed to the LLM port.
            use_guided_decoding: Whether to use structured-output / JSON-mode
                decoding on the LLM (vLLM ``structured_outputs``).
            run_id: Pipeline run identifier (for logging hook context).
        """
        self._llm = llm
        self._model_name = model_name
        self._use_guided_decoding = use_guided_decoding
        self._run_id = run_id

    def extract_chunk(
        self,
        raw_reference_text: str,
        paper_id: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Extract structured citations from a chunk via LLM orchestrator.

        Delegates the full extraction pipeline to
        :class:`ExtractionOrchestrator` which executes two steps:

        1. ``llm_extract`` — build system+user messages, call LLM with
           guided decoding.
        2. ``validate`` — parse JSON + Pydantic schema check.

        Per-step lifecycle events are emitted by
        :class:`LoggingOrchestrationHook`.

        Args:
            raw_reference_text: Raw reference block text for one chunk.
            paper_id: The paper identifier for logging context.

        Returns:
            Tuple of (extracted_references: list[dict], raw_payload: dict).
            extracted_references is empty if extraction or validation failed.
            raw_payload always includes ``validation_passed``, and on success
            also includes ``model``, ``usage``, ``latency_ms``,
            ``finish_reason``.
        """
        ctx = CitationOrchestrationContext(
            paper_id=paper_id,
            chunk_index=0,  # Single-chunk call — index managed by workflow
            chunk_text=raw_reference_text,
            model_name=self._model_name,
            use_guided_decoding=self._use_guided_decoding,
        )
        orchestrator = build_citation_orchestrator(
            llm=self._llm,
            model_name=self._model_name,
            use_guided_decoding=self._use_guided_decoding,
            paper_id=paper_id,
            run_id=self._run_id or "",
        )
        ctx = orchestrator.run(ctx)

        # Build raw_payload from step results
        validate_result = ctx.step_results.get("validate")
        validation_passed = (
            validate_result is not None and validate_result.status == "succeeded"
        )

        raw_payload: dict[str, Any] = {
            "validation_passed": validation_passed,
        }
        if ctx.llm_response:
            raw_payload.update({
                "model": ctx.llm_response.get("model", ""),
                "usage": ctx.llm_response.get("usage", {}),
                "latency_ms": ctx.llm_response.get("latency_ms", 0),
                "finish_reason": ctx.llm_response.get("finish_reason", ""),
            })
        if not validation_passed and validate_result:
            raw_payload["error"] = (
                validate_result.error_message or "Validation failed"
            )

        return ctx.parsed_refs, raw_payload
