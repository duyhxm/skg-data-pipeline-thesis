"""Abstract base class for pipeline workflow modules."""

from abc import ABC, abstractmethod


class BaseWorkflow(ABC):
    """Abstract base class for pipeline workflows.

    Each workflow module (OPENREVIEW_COLLECTION, ARXIV_ENRICHMENT, etc.) must
    implement this interface to be executable by the script orchestrator.
    """

    @abstractmethod
    def execute(self, job_id: str | None, run_id: str, config: dict) -> dict:
        """Execute a workflow module.

        Args:
            job_id: Job identifier for tracking and audit trail. May be None for
                modules that support global processing without job scoping.
            run_id: Unique run identifier for this execution instance
            config: Module-specific configuration dict passed by the orchestrator.
                In engine flow this is
                ``collectors_config.get(module.value, {})`` from job configuration.

        Returns:
            dict: Execution results (schema module-dependent).
                All implementations should include:
                - "processed_count": int (successful records)
                - "failed_count": int (failed records, e.g., sent to DLQ)
                - "message": str (human-readable summary)
        """
        ...
