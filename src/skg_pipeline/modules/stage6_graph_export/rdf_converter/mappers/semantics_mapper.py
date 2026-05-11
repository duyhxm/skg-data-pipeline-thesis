"""Semantics mapper: CSO topics, ML entities, paper relations, pairwise relationships."""

from __future__ import annotations

from pyoxigraph import Literal, Store

from skg_pipeline.modules.stage6_graph_export.rdf_converter.mappers.base import (
    MapperContext,
    MapperResult,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.store_builder import (
    add_triple,
    add_annotations,
)
from skg_pipeline.modules.stage6_graph_export.rdf_converter.predicate_contracts import (
    PREDICATE_KEYWORD_MAP,
    PAPER_RELATION_PREDICATE_MAP,
    ENTITY_TYPE_CLASS_MAP,
    validate_triple,
    SKOS_PREF_LABEL_TYPES,
)


class SemanticsMapper:
    """Emit CSO topics, ML entities with v6 multi-inheritance, paper relations,
    and validated pairwise relationships.
    """

    name = "semantics"

    def map(
        self,
        paper_proj: dict,
        store: Store,
        context: MapperContext,
    ) -> MapperResult:
        """Convert semantics block data to RDF triples.

        Processes CSO topics, ML entities (with v6 multi-inheritance),
        paper-level relations, and pairwise entity relationships.

        Args:
            paper_proj: Paper projection dict (must have ``paper_id``
                and optionally ``semantics``).
            store: Shared pyoxigraph Store.
            context: Immutable mapper context.

        Returns:
            MapperResult with counters for emitted triples.
        """
        result = MapperResult()
        iri = context.iri_factory
        logger = context.logger
        ns = context.namespaces

        paper_id = paper_proj.get("paper_id", "")
        if not paper_id:
            return result

        paper_iri = iri.paper(paper_id)
        if paper_iri is None:
            return result

        semantics = paper_proj.get("semantics", {}) or {}
        if not semantics:
            return result

        mapper_config = context.config.get("mappers", {}) or {}
        sem_config = mapper_config.get("semantics", {}) or {}
        emit_warnings = sem_config.get("emit_predicate_invalid_warnings", True)

        # ── CSO Topics ────────────────────────────────────────────────────────
        cso_topics = semantics.get("cso_topics") or []
        for topic in cso_topics:
            if not isinstance(topic, dict):
                continue
            topic_label = topic.get("topic") or topic.get("label") or topic.get("name")
            if not topic_label:
                continue

            topic_iri = iri.source_topic(scheme="cso", code=str(topic_label))
            if topic_iri is None:
                continue

            # Topic label
            add_triple(
                store,
                topic_iri,
                ns.curie("rdfs", "label"),
                Literal(str(topic_label), language="en"),
            )
            result.quads_added += 1

            # hasSourceTopic edge
            add_triple(
                store,
                paper_iri,
                ns.curie("skg", "hasSourceTopic"),
                topic_iri,
            )
            result.quads_added += 1

            # Annotation (RDF 1.2 reifier)
            confidence = topic.get("confidence_score") or topic.get("score") or "0.5"
            annotations = [
                (
                    ns.curie("skg", "sourceSystem"),
                    Literal("cso_enrichment"),
                ),
                (
                    ns.curie("skg", "confidenceScore"),
                    Literal(
                        str(confidence),
                        datatype=ns.curie("xsd", "decimal"),
                    ),
                ),
            ]
            add_annotations(
                store,
                paper_iri,
                ns.curie("skg", "hasSourceTopic"),
                topic_iri,
                annotations,
            )
            result.quoted_triples_added += len(annotations)

        # ── ML Entities ───────────────────────────────────────────────────────
        entities = semantics.get("entities") or []
        # Build entity_id -> entity dict for pairwise resolution
        entity_map: dict[str, dict] = {}
        for entity in entities:
            if not isinstance(entity, dict):
                continue
            eid = entity.get("entity_id") or entity.get("id")
            if eid:
                entity_map[eid] = entity

        for entity in entities:
            if not isinstance(entity, dict):
                continue

            entity_type = entity.get("entity_type") or entity.get("type")
            normalized_name = (
                entity.get("normalized_name")
                or entity.get("name")
                or entity.get("label")
            )
            if not entity_type or not normalized_name:
                continue

            entity_iri = iri.ml_entity(
                entity_type=str(entity_type),
                normalized_name=str(normalized_name),
            )
            if entity_iri is None:
                continue

            # RDF class assertions from ENTITY_TYPE_CLASS_MAP
            class_iris = ENTITY_TYPE_CLASS_MAP.get(str(entity_type))
            if class_iris:
                for class_curie in class_iris:
                    class_node = ns.curie(*class_curie.split(":", 1))
                    if class_node:
                        add_triple(
                            store,
                            entity_iri,
                            ns.curie("rdf", "type"),
                            class_node,
                        )
                        result.quads_added += 1

            # rdfs:label
            add_triple(
                store,
                entity_iri,
                ns.curie("rdfs", "label"),
                Literal(str(normalized_name), language="en"),
            )
            result.quads_added += 1

            # skos:prefLabel for SKOS entity types
            if str(entity_type) in SKOS_PREF_LABEL_TYPES:
                add_triple(
                    store,
                    entity_iri,
                    ns.curie("skos", "prefLabel"),
                    Literal(str(normalized_name), language="en"),
                )
                result.quads_added += 1

            # methodSubtype for ModelDesignAndTrainingMethod
            if str(entity_type) == "ModelDesignAndTrainingMethod":
                subtype = entity.get("method_subtype") or entity.get("subtype")
                if subtype:
                    add_triple(
                        store,
                        entity_iri,
                        ns.curie("skg", "methodSubtype"),
                        Literal(str(subtype)),
                    )
                    result.quads_added += 1

        # ── Paper-level relations ─────────────────────────────────────────────
        paper_relation = semantics.get("paper_relation")
        if paper_relation and str(paper_relation) != "null":
            predicate_curie = PAPER_RELATION_PREDICATE_MAP.get(
                str(paper_relation)
            )
            if predicate_curie:
                relation_entities = semantics.get("relation_entities") or entities
                for entity in relation_entities:
                    if not isinstance(entity, dict):
                        continue
                    entity_type = (
                        entity.get("entity_type") or entity.get("type")
                    )
                    normalized_name = (
                        entity.get("normalized_name")
                        or entity.get("name")
                        or entity.get("label")
                    )
                    if not entity_type or not normalized_name:
                        continue

                    entity_iri = iri.ml_entity(
                        entity_type=str(entity_type),
                        normalized_name=str(normalized_name),
                    )
                    if entity_iri is None:
                        continue

                    # Validate: ScholarlyWork as domain
                    if not validate_triple(
                        predicate_curie, "ScholarlyWork", str(entity_type)
                    ):
                        if emit_warnings:
                            logger.warning(
                                "Domain/range mismatch for paper-level "
                                "relation: %s (ScholarlyWork, %s)",
                                predicate_curie,
                                entity_type,
                            )
                        result.predicate_invalid_count += 1
                        continue

                    add_triple(
                        store,
                        paper_iri,
                        ns.curie(*predicate_curie.split(":", 1)),
                        entity_iri,
                    )
                    result.quads_added += 1

        # ── Pairwise relationships ────────────────────────────────────────────
        relationships = semantics.get("relationships") or []
        for rel in relationships:
            if not isinstance(rel, dict):
                continue

            predicate_keyword = (
                rel.get("predicate") or rel.get("relation")
            )
            subject_id = (
                rel.get("subject_id")
                or rel.get("subjectId")
                or rel.get("subject")
            )
            object_id = (
                rel.get("object_id")
                or rel.get("objectId")
                or rel.get("object")
            )

            if not predicate_keyword or not subject_id or not object_id:
                continue

            # Resolve predicate
            predicate_curie = PREDICATE_KEYWORD_MAP.get(
                str(predicate_keyword)
            )
            if predicate_curie is None:
                if emit_warnings:
                    logger.warning(
                        "Unknown predicate keyword: %s", predicate_keyword
                    )
                continue

            # Resolve subject entity
            subj_entity = entity_map.get(str(subject_id))
            obj_entity = entity_map.get(str(object_id))
            if not subj_entity or not obj_entity:
                continue

            subj_type = subj_entity.get("entity_type") or subj_entity.get(
                "type"
            )
            obj_type = obj_entity.get("entity_type") or obj_entity.get(
                "type"
            )
            subj_name = (
                subj_entity.get("normalized_name")
                or subj_entity.get("name")
                or ""
            )
            obj_name = (
                obj_entity.get("normalized_name")
                or obj_entity.get("name")
                or ""
            )

            if not subj_type or not obj_type or not subj_name or not obj_name:
                continue

            # Validate domain/range
            if not validate_triple(
                predicate_curie, str(subj_type), str(obj_type)
            ):
                if emit_warnings:
                    logger.warning(
                        "Domain/range mismatch: %s (%s, %s)",
                        predicate_curie,
                        subj_type,
                        obj_type,
                    )
                result.predicate_invalid_count += 1
                continue

            # Mint IRIs
            subj_iri = iri.ml_entity(
                entity_type=str(subj_type),
                normalized_name=str(subj_name),
            )
            obj_iri = iri.ml_entity(
                entity_type=str(obj_type),
                normalized_name=str(obj_name),
            )
            if subj_iri is None or obj_iri is None:
                continue

            # Emit triple
            add_triple(
                store,
                subj_iri,
                ns.curie(*predicate_curie.split(":", 1)),
                obj_iri,
            )
            result.quads_added += 1

        return result
