"""Worker logic for stage5 affiliation extraction.

The worker delegates all extraction logic to :class:`ExtractionOrchestrator`
via the :func:`build_affiliation_orchestrator` factory.  The worker is
responsible for:

* Initialising the orchestration context from caller-provided parameters.
* Building the orchestrator and running it.
* Extracting results (``extracted_data``) and telemetry from the context.
* Logging top-level lifecycle events.

Per-step lifecycle events are emitted by :class:`LoggingOrchestrationHook`
inside the orchestrator.
"""

from __future__ import annotations

from typing import Any

from skg_pipeline.infrastructure.base_clients.llm.port import LlmPort
from skg_pipeline.infrastructure.logging import (
    build_event_extra,
    get_logger,
    scoped_log_context,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.orchestrator import (
    AffiliationOrchestrationContext,
    build_affiliation_orchestrator,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.prompts import (
    AffiliationExtractionPrompts,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_schema import (
    AffiliationExtractionResponse,
)
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_validator import (
    ResponseValidator,
)

logger = get_logger(__name__)


class AffiliationExtractionWorker:
    """Extract author affiliations from page-1 markdown content.

    The worker is a thin adaptor between the workflow and the
    :class:`ExtractionOrchestrator`.  It owns the dependencies (prompts,
    validator, schema) and passes them to the orchestrator factory on every
    ``extract()`` call.
    """

    def __init__(
        self,
        *,
        llm: LlmPort,
        model_name: str,
        max_retries: int = 1,
        max_attempts: int = 3,
        use_guided_decoding: bool = False,
        enable_thinking: bool = False,
    ) -> None:
        """Initialise the worker.

        Args:
            llm:          LLM port for inference.
            model_name:   Model identifier passed to the LLM port.
            max_retries:  Maximum number of within-run retries for the LLM
                          extraction step (applied via ``RetryErrorPolicy``).
            max_attempts: Maximum number of cross-run fix attempts for the
                          fix-prompt gate (``_needs_fix_gate`` uses this to
                          decide whether the fix step should run).
            use_guided_decoding: Whether to use structured-output / JSON-mode
                          decoding on the LLM (vLLM ``structured_outputs``).
            enable_thinking: Whether to enable chain-of-thought reasoning
                          tokens in the LLM response.
        """
        self._llm = llm
        self._model_name = model_name
        self._max_retries = max(0, int(max_retries))
        self._max_attempts = max(1, int(max_attempts))
        self._use_guided_decoding = use_guided_decoding
        self._enable_thinking = enable_thinking
        self._prompts = AffiliationExtractionPrompts()
        self._validator = ResponseValidator()
        self._schema = AffiliationExtractionResponse.model_json_schema()

    def extract(
        self,
        page1_markdown: str,
        *,
        paper_id: str = "",
        run_id: str = "",
        attempt_count: int = 0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run LLM Step Orchestration for affiliation extraction.

        Delegates the full extraction pipeline to
        :class:`ExtractionOrchestrator` which executes up to five steps:

        1. ``llm_extract`` — invoke the LLM with the extraction prompt.
        2. ``validate`` — run the 4-layer response validator.
        3. ``llm_fix`` (conditional gate) — if validation failed and the
           attempt budget allows, invoke the LLM with a fix prompt.
        4. ``map_to_contracts`` (conditional gate) — map validated JSON to
           the contracts payload.
        5. ``normalize_countries`` (conditional gate) — normalise country
           names via the country normaliser.

        Args:
            page1_markdown: The first-page markdown text of the paper.
            paper_id:       Canonical paper identifier (for logging and
                            context).
            run_id:         Pipeline run identifier (for logging).
            attempt_count:  Number of *prior* failed extraction attempts for
                            this paper across pipeline runs.  This seeds the
                            fix gate's retry counter and prevents infinite
                            cross-run fix cycles.

        Returns:
            A ``(extracted_data, telemetry)`` pair:

            * ``extracted_data``: Mapped contract payload when validation
              passes, otherwise an empty dict.
            * ``telemetry``: Dict with ``validation_passed``, ``retry_count``,
              ``step_results``, ``validation_errors``, and LLM response
              metadata (``model``, ``prompt_tokens``, ``completion_tokens``,
              ``total_tokens``, ``latency_ms``, ``finish_reason``).
        """
        with scoped_log_context(
            stage="stage5_semantic_extraction",
            module_name="affiliation_extraction",
            paper_id=paper_id,
            model_name=self._model_name,
        ):
            logger.info(
                "Affiliation extraction started.",
                extra=build_event_extra(
                    event="stage5_affiliation_extraction_started",
                    status="started",
                    paper_id=paper_id,
                    model_name=self._model_name,
                ),
            )

            # -- Initialise context -------------------------------------------
            ctx = AffiliationOrchestrationContext(
                paper_id=paper_id,
                page1_markdown=page1_markdown,
                model_name=self._model_name,
                use_guided_decoding=self._use_guided_decoding,
                enable_thinking=self._enable_thinking,
                max_attempts=self._max_attempts,
                max_retries=self._max_retries,
                retry_count=attempt_count,
            )

            # -- Build and run orchestrator -----------------------------------
            orchestrator = build_affiliation_orchestrator(
                llm=self._llm,
                model_name=self._model_name,
                use_guided_decoding=self._use_guided_decoding,
                enable_thinking=self._enable_thinking,
                max_retries=self._max_retries,
                prompts=self._prompts,
                validator=self._validator,
                schema=self._schema,
                paper_id=paper_id,
                run_id=run_id,
            )
            orchestrator.run(ctx)

            # -- Extract results ----------------------------------------------
            validation_passed = ctx.parsed_json is not None and not ctx.validation_errors
            extracted_data = ctx.extracted_data if validation_passed else {}

            # -- Build telemetry ----------------------------------------------
            telemetry: dict[str, Any] = {
                "validation_passed": validation_passed,
                "validation_errors": [
                    e.model_dump(mode="json") for e in ctx.validation_errors
                ],
                "retry_count": ctx.retry_count,
                "step_results": {
                    name: {
                        "status": sr.status,
                        "duration_ms": sr.duration_ms,
                        "error_class": sr.error_class,
                    }
                    for name, sr in ctx.step_results.items()
                },
            }

            if ctx.llm_response is not None:
                telemetry["model"] = ctx.llm_response.model
                telemetry["prompt_tokens"] = ctx.llm_response.usage.prompt_tokens
                telemetry["completion_tokens"] = ctx.llm_response.usage.completion_tokens
                telemetry["total_tokens"] = ctx.llm_response.usage.total_tokens
                telemetry["latency_ms"] = ctx.llm_response.latency_ms
                telemetry["finish_reason"] = ctx.llm_response.finish_reason
            else:
                telemetry["model"] = None

            # -- Lifecycle logging --------------------------------------------
            if validation_passed:
                logger.info(
                    "Affiliation extraction completed.",
                    extra=build_event_extra(
                        event="stage5_affiliation_extraction_completed",
                        status="completed",
                        paper_id=paper_id,
                        retry_count=ctx.retry_count,
                        validation_passed=True,
                    ),
                )
            else:
                logger.error(
                    "Affiliation extraction failed.",
                    extra=build_event_extra(
                        event="stage5_affiliation_extraction_failed",
                        status="failed",
                        paper_id=paper_id,
                        error_class="ExtractionError",
                        error_message="Extraction did not produce valid output.",
                        retry_count=ctx.retry_count,
                        validation_error_count=len(ctx.validation_errors),
                    ),
                )

            return extracted_data, telemetry
