"""TaskSpec registry composition root for stage 5 experiments."""

from __future__ import annotations

from collections.abc import Mapping

from skg_pipeline.research.experiments.tasks.affiliation_extraction import (
    AffiliationExperimentTaskConfig,
)
from skg_pipeline.research.experiments.tasks.citation_extraction import (
    CitationExperimentTaskConfig,
)
from skg_pipeline.research.experiments.tasks.ontology_extraction import (
    OntologyExperimentTaskConfig,
)

TaskConfig = (
    AffiliationExperimentTaskConfig
    | CitationExperimentTaskConfig
    | OntologyExperimentTaskConfig
)

_TASK_CONFIG_REGISTRY: dict[str, type[TaskConfig]] = {
    "affiliation-extraction": AffiliationExperimentTaskConfig,
    "citation-extraction": CitationExperimentTaskConfig,
    "ontology-extraction": OntologyExperimentTaskConfig,
}


def task_registry() -> Mapping[str, type[TaskConfig]]:
    """Return registered task config factories for composition-root wiring."""

    return _TASK_CONFIG_REGISTRY


def resolve_task_config(task_name: str) -> TaskConfig:
    """Resolve task config from registry or fail fast with actionable error."""

    config_cls = _TASK_CONFIG_REGISTRY.get(task_name)
    if config_cls is None:
        supported = ", ".join(sorted(_TASK_CONFIG_REGISTRY))
        raise ValueError(f"Unsupported task '{task_name}'. Supported tasks: {supported}.")
    return config_cls()
