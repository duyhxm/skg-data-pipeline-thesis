"""Frozen predicate domain/range map for SKG ontology v6.

Provides the ``PREDICATE_DOMAIN_RANGE_MAP`` dict (16 entries) and the
``validate_triple()`` validator used by the semantics mapper.
"""

from __future__ import annotations

# ── Entity type sets ──────────────────────────────────────────────────────────

# ML entity union — the set of entity types that can participate in
# semantic relationships
ML_ENTITY_UNION: frozenset[str] = frozenset({
    "Model",
    "Architecture",
    "Task",
    "Dataset",
})

# Method subtypes — concrete subclasses of skg:Method, NOT the abstract class
METHOD_SUBTYPES: frozenset[str] = frozenset({
    "ModelDesignAndTrainingMethod",
    "DataProcessingMethod",
    "EvaluationMethod",
})

# Entity types that carry skos:Concept
SKOS_ENTITY_TYPES: frozenset[str] = frozenset({
    "Task",
    "Dataset",
    "Architecture",
    "Model",
    "ModelDesignAndTrainingMethod",
    "DataProcessingMethod",
    "EvaluationMethod",
    "LearningParadigm",
})

# Entity types that should also emit skos:prefLabel (in addition to rdfs:label)
# All SKOS entity types get prefLabel
SKOS_PREF_LABEL_TYPES: frozenset[str] = SKOS_ENTITY_TYPES


# ── Predicate domain/range map ────────────────────────────────────────────────

PREDICATE_DOMAIN_RANGE_MAP: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "skg:solves": (frozenset({"Model"}), frozenset({"Task"})),
    "skg:isTrainedOn": (frozenset({"Model"}), frozenset({"Dataset"})),
    "skg:isEvaluatedOn": (frozenset({"Model"}), frozenset({"Dataset"})),
    "skg:isInstanceOf": (frozenset({"Model"}), frozenset({"Architecture"})),
    "skg:applies": (frozenset({"Model"}), frozenset({"ModelDesignAndTrainingMethod"})),
    "skg:incorporates": (frozenset({"Architecture"}), frozenset({"ModelDesignAndTrainingMethod"})),
    "skg:supports": (frozenset({"Dataset"}), frozenset({"Task"})),
    "skg:modelVariantOf": (frozenset({"Model"}), frozenset({"Model"})),
    "skg:methodVariantOf": (METHOD_SUBTYPES, METHOD_SUBTYPES),
    "skg:architectureVariantOf": (frozenset({"Architecture"}), frozenset({"Architecture"})),
    "skg:proposes": (frozenset({"ScholarlyWork"}), ML_ENTITY_UNION | METHOD_SUBTYPES),
    "skg:uses": (frozenset({"ScholarlyWork"}), (ML_ENTITY_UNION - {"Task"}) | METHOD_SUBTYPES),
    "skg:addresses": (frozenset({"ScholarlyWork"}), frozenset({"Task"})),
    "skg:mentions": (
        frozenset({"ScholarlyWork"}),
        ML_ENTITY_UNION | METHOD_SUBTYPES | frozenset({"LearningParadigm"}),
    ),
    "skg:designedFor": (
        frozenset({"Architecture", "LearningParadigm"}) | METHOD_SUBTYPES,
        frozenset({"Task"}),
    ),
    "skg:isEvaluatedBy": (frozenset({"Model"}), frozenset({"EvaluationMethod"})),
}


# ── Keyword-to-predicate maps ─────────────────────────────────────────────────

# Predicate IRI resolution: map keyword/path to the skg: predicate
# Used by semantics_mapper to convert internal relationship keywords
PREDICATE_KEYWORD_MAP: dict[str, str] = {
    "solves": "skg:solves",
    "is_trained_on": "skg:isTrainedOn",
    "is_evaluated_on": "skg:isEvaluatedOn",
    "is_instance_of": "skg:isInstanceOf",
    "applies": "skg:applies",
    "incorporates": "skg:incorporates",
    "supports": "skg:supports",
    "model_variant_of": "skg:modelVariantOf",
    "method_variant_of": "skg:methodVariantOf",
    "architecture_variant_of": "skg:architectureVariantOf",
    "designed_for": "skg:designedFor",
    "is_evaluated_by": "skg:isEvaluatedBy",
}

# Paper-level relation to skg: predicate mapping
PAPER_RELATION_PREDICATE_MAP: dict[str, str] = {
    "proposes": "skg:proposes",
    "uses": "skg:uses",
    "addresses": "skg:addresses",
    "mentions": "skg:mentions",
}


# ── Entity type to RDF class IRI map ──────────────────────────────────────────

# Class IRI resolution — maps EntityType values to their RDF class IRIs
ENTITY_TYPE_CLASS_MAP: dict[str, list[str]] = {
    "Task": ["skg:Task", "skos:Concept"],
    "Dataset": ["skg:Dataset", "skos:Concept", "fabio:Dataset"],
    "Architecture": ["skg:Architecture", "skos:Concept"],
    "Model": ["skg:Model", "skos:Concept"],
    "ModelDesignAndTrainingMethod": [
        "skg:ModelDesignAndTrainingMethod",
        "skos:Concept",
    ],
    "DataProcessingMethod": ["skg:DataProcessingMethod", "skos:Concept"],
    "EvaluationMethod": ["skg:EvaluationMethod", "skos:Concept"],
    "LearningParadigm": ["skg:LearningParadigm", "skos:Concept"],
}


# ── Public helpers ────────────────────────────────────────────────────────────

def validate_triple(
    predicate: str,
    subject_class: str,
    object_class: str,
) -> bool:
    """Validate that (subject_class, predicate, object_class) is valid per the
    domain/range map.

    Args:
        predicate: The predicate CURIE (e.g. ``"skg:solves"``).
        subject_class: The subject's entity type (e.g. ``"Model"``).
        object_class: The object's entity type (e.g. ``"Task"``).

    Returns:
        ``True`` if the predicate exists in the map and both *subject_class*
        and *object_class* are within the allowed domain/range sets.
        ``False`` if the predicate is unknown or there is a domain/range
        mismatch.

    Note:
        ``"ScholarlyWork"`` is a special subject class representing the
        paper itself (not an entity from ``entities[]``). It is valid only
        for paper-level relations (``skg:proposes``, ``skg:uses``,
        ``skg:addresses``, ``skg:mentions``).
    """
    entry = PREDICATE_DOMAIN_RANGE_MAP.get(predicate)
    if entry is None:
        return False

    domain, range_ = entry
    if subject_class not in domain:
        return False
    if object_class not in range_:
        return False
    return True
