"""Predicate constraints for ontology extraction.

Defines the authoritative allow-list of relationship predicates with
domain (subject entity type) and range (object entity type) constraints.

Each entry maps a predicate name to a tuple of
(valid_domain_types: set[str], valid_range_types: set[str]).

Used by ``StructureValidator`` layers L7 (predicate allow-list) and
L10 (domain/range type match).

Source of truth: design spec §9.5.
"""

from __future__ import annotations

PREDICATE_CONSTRAINTS: dict[str, tuple[set[str], set[str]]] = {
    "solves": ({"Model"}, {"Task"}),
    "addresses": (
        {"LearningParadigm", "ModelDesignAndTrainingMethod"},
        {"Task"},
    ),
    "designedFor": (
        {"Architecture", "LearningParadigm", "ModelDesignAndTrainingMethod"},
        {"Task"},
    ),
    "isTrainedOn": ({"Model"}, {"Dataset"}),
    "isEvaluatedOn": ({"Model"}, {"Dataset"}),
    "supports": ({"Dataset"}, {"Task"}),
    "isInstanceOf": ({"Model"}, {"Architecture"}),
    "applies": (
        {"Model"},
        {"ModelDesignAndTrainingMethod", "DataProcessingMethod"},
    ),
    "incorporates": ({"Architecture"}, {"ModelDesignAndTrainingMethod"}),
    "isEvaluatedBy": ({"Model"}, {"EvaluationMethod"}),
    "modelVariantOf": ({"Model"}, {"Model"}),
    "methodVariantOf": (
        {"ModelDesignAndTrainingMethod"},
        {"ModelDesignAndTrainingMethod"},
    ),
    "architectureVariantOf": ({"Architecture"}, {"Architecture"}),
}
