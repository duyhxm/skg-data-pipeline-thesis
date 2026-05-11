"""Task-specific experiment wiring."""

from skg_pipeline.research.experiments.tasks.affiliation_extraction import (
    AffiliationEvaluator,
    AffiliationExperimentTaskConfig,
)
from skg_pipeline.research.experiments.tasks.citation_extraction import (
    CitationEvaluator,
    CitationExperimentTaskConfig,
)
from skg_pipeline.research.experiments.tasks.ontology_extraction import (
    OntologyEvaluator,
    OntologyExperimentTaskConfig,
)
from skg_pipeline.research.experiments.tasks.registry import resolve_task_config, task_registry

__all__ = [
    "AffiliationEvaluator",
    "AffiliationExperimentTaskConfig",
    "CitationEvaluator",
    "CitationExperimentTaskConfig",
    "OntologyEvaluator",
    "OntologyExperimentTaskConfig",
    "resolve_task_config",
    "task_registry",
]
