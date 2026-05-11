"""Thin orchestrator adapter for ontology extraction."""

from __future__ import annotations

from typing import Any

from skg_pipeline.infrastructure.base_clients.llm.port import LlmPort

from .orchestrator import (
    OntologyOrchestrationContext,
    build_ontology_orchestrator,
)


class OntologyExtractionWorker:
    """Thin adapter — delegates to ExtractionOrchestrator.

    Holds only config and infrastructure dependencies. Stateless across
    invocations — all state lives in OntologyOrchestrationContext.
    """

    def __init__(
        self,
        *,
        llm: LlmPort,
        model_name: str,
        use_guided_decoding: bool = False,
        enable_thinking: bool = False,
        enable_audit: bool = True,
        max_retries: int = 1,
        max_attempts: int = 3,
    ) -> None:
        self._llm = llm
        self._model_name = model_name
        self._use_guided_decoding = use_guided_decoding
        self._enable_thinking = enable_thinking
        self._enable_audit = enable_audit
        self._max_retries = max_retries
        self._max_attempts = max_attempts

    def extract(
        self,
        *,
        title: str,
        source_text: str,
        paper_id: str,
        run_id: str,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Orchestrate extraction, return (extracted_data, outcome).

        Args:
            title: Paper title.
            source_text: Paper content (abstract or p1 markdown).
            paper_id: Unique paper identifier.
            run_id: Current pipeline run identifier.

        Returns:
            (extracted_data, outcome) where:
            - extracted_data: ``{"entities": [...], "relationships": [...]}``
              or ``None`` on failure.
            - outcome: dict with status, entity_count, relationship_count,
              step_results, raw_responses, error details (if failed).
        """
        ctx = OntologyOrchestrationContext(
            paper_id=paper_id,
            title=title,
            source_text=source_text,
            model_name=self._model_name,
            use_guided_decoding=self._use_guided_decoding,
            enable_thinking=self._enable_thinking,
            enable_audit=self._enable_audit,
            max_retries=self._max_retries,
            max_attempts=self._max_attempts,
            run_id=run_id,
        )

        orchestrator = build_ontology_orchestrator(
            llm=self._llm,
            model_name=self._model_name,
            use_guided_decoding=self._use_guided_decoding,
            enable_thinking=self._enable_thinking,
            enable_audit=self._enable_audit,
            max_retries=self._max_retries,
            paper_id=paper_id,
            run_id=run_id,
        )

        orchestrator.run(ctx)

        # Determine outcome from step_results
        validate_result = ctx.step_results.get("validate_structure")
        map_result = ctx.step_results.get("map_to_contracts")

        success = (
            validate_result is not None and validate_result.status == "succeeded"
            and map_result is not None and map_result.status == "succeeded"
        )

        outcome: dict[str, Any] = {
            "status": "ok" if success else "failed",
            "entity_count": ctx.entity_count,
            "relationship_count": ctx.relationship_count,
            "step_results": {
                name: {
                    "status": r.status,
                    "duration_ms": r.duration_ms,
                    "error_class": r.error_class,
                    "error_code": r.error_code,
                    "error_message": r.error_message,
                }
                for name, r in ctx.step_results.items()
            },
            "raw_responses": {
                "extract": ctx.llm_extract_response,
                "audit_responses": ctx.llm_audit_responses,
            },
        }

        if not success:
            # Collect error details from step_results for workflow-level classification
            for step_name in [
                "llm_extract", "llm_audit",
                "parse_kg", "validate_structure", "map_to_contracts",
            ]:
                result = ctx.step_results.get(step_name)
                if result and result.status == "failed":
                    outcome["error_class"] = result.error_class
                    outcome["error_code"] = result.error_code
                    outcome["error_message"] = result.error_message
                    break

        return ctx.extracted_data, outcome
