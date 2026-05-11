"""Lightweight single-pass structure validator for corrected_kg output.

Applies 10 check layers (L1-L10) to validate entities and relationships
extracted by the ontology extraction LLM. L1-L2 are hard stops; L3-L10 are
fail-soft warnings that skip individual invalid items rather than failing
the entire paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from skg_pipeline.contracts.models.enums import EntityType, PaperRelation

from .domain_range_rules import PREDICATE_CONSTRAINTS


@dataclass
class ValidationResult:
    """Result of running all 10 validation check layers.

    Attributes:
        errors: List of error/warning dicts, each with keys
            ``layer``, ``entity_id``, ``message``, ``severity``.
        valid_entity_count: Number of entities that passed all checks.
        valid_relationship_count: Number of relationships that passed all checks.
    """

    errors: list[dict[str, Any]] = field(default_factory=list)
    valid_entity_count: int = 0
    valid_relationship_count: int = 0


class StructureValidator:
    """Validates entity and relationship structure from LLM corrected_kg output.

    Runs 10 check layers in sequence:
        L1-L2: Hard stops (return immediately on failure).
        L3-L10: Fail-soft warnings (skip individual items, continue).
    """

    # Build lookup sets once at class level to avoid per-call overhead.
    _VALID_ENTITY_TYPES: set[str] = {e.value for e in EntityType}
    _VALID_PAPER_RELATIONS: set[str] = {e.value for e in PaperRelation}
    _REQUIRED_ENTITY_FIELDS: list[str] = [
        "local_id",
        "type",
        "normalized_name",
        "paper_relation",
        "raw_text_evidence",
    ]

    def parse_and_check(
        self,
        *,
        entities_raw: list[dict[str, Any]],
        relationships_raw: list[dict[str, Any]],
    ) -> ValidationResult:
        """Run all 10 check layers on the extracted entities and relationships.

        Args:
            entities_raw: List of entity dicts from the LLM.
            relationships_raw: List of relationship dicts from the LLM.

        Returns:
            ValidationResult populated with errors (if any) and valid counts.

        Note:
            L5 coercion modifies ``paper_relation`` in the input dicts in-place.
            If the input dicts are reused after this call, the ``paper_relation``
            values for coerced entities will have been overwritten to ``"null"``.
        """
        result = ValidationResult()

        # ── L1: Validate entities_raw is a valid list of dicts ──────────
        if not self._check_valid_list_of_dicts(entities_raw):
            result.errors.append(
                {
                    "layer": "L1",
                    "entity_id": "?",
                    "message": "entities_raw is not a valid list of dicts",
                    "severity": "error",
                }
            )
            return result

        # ── L2: Validate relationships_raw is a list ────────────────────
        if not isinstance(relationships_raw, list):
            result.errors.append(
                {
                    "layer": "L2",
                    "entity_id": "?",
                    "message": "relationships_raw is not a list",
                    "severity": "error",
                }
            )
            return result

        # Build a set of valid entity local_ids (passed entities).
        entity_ids: set[str] = set()

        # ── L3-L6: Entity-level checks ──────────────────────────────────
        for entity in entities_raw:
            entity_id = entity.get("local_id", "?")
            skip_entity = False

            # L3: Required fields present
            missing = [
                f
                for f in self._REQUIRED_ENTITY_FIELDS
                if f not in entity or entity.get(f) is None
            ]
            if missing:
                result.errors.append(
                    {
                        "layer": "L3",
                        "entity_id": entity_id,
                        "message": f"Missing required fields: {missing}",
                        "severity": "warning",
                    }
                )
                skip_entity = True

            # L4: Entity type is a known EntityType enum value
            entity_type = entity.get("type")
            if not skip_entity and (
                not entity_type or entity_type not in self._VALID_ENTITY_TYPES
            ):
                result.errors.append(
                    {
                        "layer": "L4",
                        "entity_id": entity_id,
                        "message": f"Invalid entity type: {entity_type}",
                        "severity": "warning",
                    }
                )
                skip_entity = True

            # L5: paper_relation must be a valid PaperRelation value
            #     (always check; coerce to "null" rather than skip).
            paper_rel = entity.get("paper_relation")
            if paper_rel is not None and paper_rel not in self._VALID_PAPER_RELATIONS:
                result.errors.append(
                    {
                        "layer": "L5",
                        "entity_id": entity_id,
                        "message": (
                            f"Invalid paper_relation: {paper_rel}, "
                            f"coercing to 'null'"
                        ),
                        "severity": "warning",
                    }
                )
                entity["paper_relation"] = "null"

            # L6: method_subtype required when type == ModelDesignAndTrainingMethod
            #     (warn-only — entity still counts as valid).
            if (
                entity_type
                and entity_type == "ModelDesignAndTrainingMethod"
                and "method_subtype" not in entity
            ):
                result.errors.append(
                    {
                        "layer": "L6",
                        "entity_id": entity_id,
                        "message": (
                            "method_subtype is required for "
                            "ModelDesignAndTrainingMethod entities"
                        ),
                        "severity": "warning",
                    }
                )

            if not skip_entity:
                result.valid_entity_count += 1
                if entity.get("local_id"):
                    entity_ids.add(entity["local_id"])

        # ── L7-L10: Relationship-level checks ───────────────────────────
        for rel in relationships_raw:
            subject_id = rel.get("subject_id", "?")
            object_id = rel.get("object_id", "?")
            predicate = rel.get("predicate")
            skip_rel = False

            # L7: Predicate must be in PREDICATE_CONSTRAINTS
            if predicate not in PREDICATE_CONSTRAINTS:
                result.errors.append(
                    {
                        "layer": "L7",
                        "entity_id": f"{subject_id}->{object_id}",
                        "message": f"Invalid predicate: {predicate}",
                        "severity": "warning",
                    }
                )
                skip_rel = True

            # L8: subject_id / object_id must exist in validated entity set
            if not skip_rel and (
                subject_id not in entity_ids or object_id not in entity_ids
            ):
                result.errors.append(
                    {
                        "layer": "L8",
                        "entity_id": f"{subject_id}->{object_id}",
                        "message": (
                            f"subject_id ({subject_id}) or "
                            f"object_id ({object_id}) not in "
                            f"entity local_id set"
                        ),
                        "severity": "warning",
                    }
                )
                skip_rel = True

            # L9: No self-loops
            if not skip_rel and subject_id == object_id:
                result.errors.append(
                    {
                        "layer": "L9",
                        "entity_id": f"{subject_id}->{object_id}",
                        "message": (
                            f"Self-loop detected: "
                            f"{subject_id} == {object_id}"
                        ),
                        "severity": "warning",
                    }
                )
                skip_rel = True

            # L10: Domain/range type match per PREDICATE_CONSTRAINTS
            if not skip_rel and predicate in PREDICATE_CONSTRAINTS:
                domain_types, range_types = PREDICATE_CONSTRAINTS[predicate]

                subject_entity = next(
                    (
                        e
                        for e in entities_raw
                        if e.get("local_id") == subject_id
                    ),
                    None,
                )
                object_entity = next(
                    (
                        e
                        for e in entities_raw
                        if e.get("local_id") == object_id
                    ),
                    None,
                )

                subj_type = subject_entity.get("type") if subject_entity else None
                obj_type = object_entity.get("type") if object_entity else None

                if subj_type not in domain_types or obj_type not in range_types:
                    result.errors.append(
                        {
                            "layer": "L10",
                            "entity_id": f"{subject_id}->{object_id}",
                            "message": (
                                f"Domain/range mismatch: "
                                f"{subj_type} --[{predicate}]--> {obj_type}, "
                                f"expected domain={domain_types}, "
                                f"range={range_types}"
                            ),
                            "severity": "warning",
                        }
                    )
                    skip_rel = True

            if not skip_rel:
                result.valid_relationship_count += 1

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_valid_list_of_dicts(value: object) -> bool:
        """Return True if *value* is a list containing only dict items."""
        if not isinstance(value, list):
            return False
        return all(isinstance(item, dict) for item in value)
