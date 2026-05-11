# Ontology Semantic Contract

## 1. Purpose

This document is the normative semantic contract for ontology v6 in this folder.
It defines class boundaries, property semantics, and RDF-star annotation rules that must stay consistent with canonical TTL assets.

If any legacy note conflicts with this document, follow canonical ontology files:

- `skg-core.ttl`
- `skg-neurips-extension.ttl`
- `skg-neurips-seed.ttl`

## 2. Canonical Namespaces (v6)

### 2.1 Ontology namespaces (TBox)

- `skg:` `https://duyhxm.github.io/skg-ontology/core#`
- `skg-neurips:` `https://duyhxm.github.io/skg-ontology/neurips#`

### 2.2 Resource namespaces (ABox)

- `skgr:` `https://duyhxm.github.io/skg-ontology/resource/core/`
- `skgr-neurips:` `https://duyhxm.github.io/skg-ontology/resource/neurips/`

Legacy `w3id.org/scholkg/...` namespaces are not canonical in v6.

## 3. Core Modeling Constraints

1. Keep `skg-core.ttl` source-agnostic and venue-neutral.
2. Put venue-specific terms in extension ontologies (for example, `skg-neurips`).
3. Keep seed individuals in ABox files only.
4. Reuse standard vocabularies first (Dublin Core, Schema.org, FOAF, SKOS, FaBiO, PROV, CiTO).
5. Keep RDF-star innovation properties for edge-level provenance and confidence.

## 4. Class Semantics Aligned to v6

### 4.1 Multi-inheritance profile

v6 intentionally uses multiple inheritance to align SKG classes with external standards:

- `skg:ScholarlyWork` is also `fabio:ScholarlyWork` and `schema:CreativeWork`.
- `skg:Conference` is also `fabio:Conference`.
- `skg:Agent` is also `foaf:Agent` and `prov:Agent`.
- `skg:Person` is also `foaf:Person` and `schema:Person`.
- `skg:Organization` is also `foaf:Organization` and `schema:Organization`.
- `skg:Task`, `skg:Dataset`, `skg:Method`, `skg:Architecture`, `skg:Model`, and `skg:LearningParadigm` align with `skos:Concept`.
- `skg:Dataset` is also `fabio:Dataset`.
- `skg:TopicSource` aligns with `skos:ConceptScheme`; `skg:SourceTopic` aligns with `skos:Concept`.

### 4.2 Disjointness profile

v6 keeps explicit disjointness to prevent type collisions:

- `ScholarlyWork` is disjoint with `Person`, `Organization`, and `Conference`.
- `Person`, `Organization`, and `Conference` are pairwise disjoint.
- `Task`, `Dataset`, `Model`, `Architecture`, `Method`, `LearningParadigm` are mutually disjoint as declared in `skg-core.ttl`.
- `SourceTopic` is disjoint with `TopicSource`.

## 5. Property Semantics

### 5.1 Core scholarly relations

- `skg:hasAuthor`: `ScholarlyWork -> Agent` (subproperty of `schema:author`).
- `skg:affiliatedWith`: affiliation relation to `Organization`, used in publication-context RDF-star annotation on quoted `hasAuthor` edges.
- `skg:publishedIn`: `ScholarlyWork -> PublicationVenue`.
- `skg:cites`: `ScholarlyWork -> ScholarlyWork` (subproperty of `cito:cites`).

### 5.2 Identifier relations

- `skg:hasIdentifier`: `ScholarlyWork -> IdentifierScheme`.
- `skg:hasCanonicalIdentifier`: preferred scheme among existing `hasIdentifier` links.
- Identifier literal values are not direct node attributes; they are carried by RDF-star `skg:hasIdentifierValue`.

### 5.3 ML relations

- `skg:solves`: `Model -> Task`.
- `skg:isTrainedOn`: `Model -> Dataset`.
- `skg:isEvaluatedOn`: `Model -> Dataset`.
- `skg:isInstanceOf`: `Model -> Architecture`.
- `skg:applies`: `Model -> ModelDesignAndTrainingMethod`.
- `skg:incorporates`: `Architecture -> ModelDesignAndTrainingMethod`.
- `skg:supports`: `Dataset -> Task`.
- `skg:modelVariantOf`, `skg:methodVariantOf`, `skg:architectureVariantOf`: typed same-family variant links.
- `skg:designedFor`: `(Architecture | LearningParadigm | Method) -> Task`.
- `skg:isEvaluatedBy`: `Model -> EvaluationMethod`.

### 5.4 Contribution and topic relations

- `skg:proposes`: `ScholarlyWork` to union of `Model | Architecture | Method | Task | Dataset`.
- `skg:uses`: `ScholarlyWork` to union of `Model | Architecture | Method | Dataset`.
- `skg:addresses`: `ScholarlyWork -> Task`.
- `skg:hasSourceTopic`: `ScholarlyWork -> SourceTopic` (RDF-star annotation recommended with source and confidence).
- `skg:mentions`: `ScholarlyWork -> ScholarlyEntity` (subproperty of `schema:mentions`).
  - Use `mentions` for weak textual mention only.
  - Do not use `mentions` when the statement is stronger and should be `proposes`, `uses`, `addresses`, or another typed semantic relation.

### 5.5 NeurIPS extension relations

- `skg-neurips:hasNeuripsTrack`: `ScholarlyWork -> skg-neurips:NeuripsTrack`.
- `skg-neurips:hasNeuripsPresentationType`: `ScholarlyWork -> skg-neurips:NeuripsPresentationType`.

## 6. Standard Predicate Mapping (v6)

Core v6 removes custom literal predicates where a standard predicate exists. Use the following canonical mapping:

- title: `dcterms:title` (`xsd:string`, enforced by SHACL)
- abstract: `dcterms:abstract` (`xsd:string`, enforced by SHACL)
- publication year: `dcterms:issued` (`xsd:gYear`, enforced by SHACL)
- agent display name: `schema:name` (`xsd:string`, enforced by SHACL)
- landing page URL: `schema:url` (`xsd:anyURI`, enforced by SHACL)
- full-text or artifact URL: `schema:contentUrl` (`xsd:anyURI`, enforced by SHACL)
- organization country: `schema:addressCountry` (`xsd:string`, enforced by SHACL)

`foaf:name` may still be present for compatibility, but `schema:name` is the primary v6 mapping for agent name in this contract.

## 7. RDF-star Innovation Contract

RDF-star innovation properties retained in v6:

- `skg:hasIdentifierValue`
- `skg:confidenceScore`
- `skg:sourceSystem`

### 7.1 Identifier annotation pattern

```turtle
@prefix skg: <https://duyhxm.github.io/skg-ontology/core#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix skgr: <https://duyhxm.github.io/skg-ontology/resource/core/> .

:paper skg:hasIdentifier skgr:doiScheme ;
    skg:hasCanonicalIdentifier skgr:doiScheme .

<< :paper skg:hasIdentifier skgr:doiScheme >>
    skg:hasIdentifierValue "10.1000/xyz" .
```

Rules:

1. Do not attach identifier literals directly to `ScholarlyWork` or `IdentifierScheme`.
2. One quoted `hasIdentifier` edge should carry one normalized identifier value.
3. At most one `hasCanonicalIdentifier` is allowed per `ScholarlyWork`.
4. `hasCanonicalIdentifier` must point to one existing `hasIdentifier` target for the same `ScholarlyWork`.

### 7.2 Topic annotation pattern

```turtle
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

<< :paper skg:hasSourceTopic :cs_lg >>
    skg:sourceSystem "arxiv_api" ;
    skg:confidenceScore "0.93"^^xsd:decimal .
```

Rules:

1. `skg:confidenceScore` should be normalized to `[0.0, 1.0]`.
2. `skg:sourceSystem` must record upstream provenance.

### 7.3 Author-affiliation annotation pattern

```turtle
<< :paper skg:hasAuthor :author >>
    skg:affiliatedWith :organization .
```

Rules:

1. For publication-context affiliation, annotate the quoted `hasAuthor` edge.
2. Do not emit direct `:agent skg:affiliatedWith :organization` as canonical affiliation data.
3. Do not place publication-specific affiliation directly on `ScholarlyWork`.
4. Operational enforcement in this repository:
   - SHACL declares the canonical quoted-edge shape (`AuthorAffiliationAnnotationShape`).
   - Runtime compatibility fallback is enforced by SPARQL-star policy checks in `tests/unit/infrastructure/ontology/test_shacl_validation.py`.

## 8. Disambiguation Rules

1. `skg:proposes` vs `skg:uses`: use `proposes` only for newly introduced entities; use `uses` for adopted entities.
2. `skg:applies` vs `skg:incorporates`: `applies` at model/training process level; `incorporates` at architecture design level.
3. `skg:addresses` vs `skg:solves`: `addresses` for work-level scope; `solves` for model-task operational relation.
4. `skg:mentions` vs typed relations: choose `mentions` only when evidence does not justify stronger semantics.
5. Variant relations must not cross entity families.

## 9. Minimal Valid Examples (v6)

### 9.1 Scholarly work metadata

```turtle
@prefix skg: <https://duyhxm.github.io/skg-ontology/core#> .
@prefix dcterms: <http://purl.org/dc/terms/> .
@prefix schema: <https://schema.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

:paper123 a skg:ScholarlyWork ;
    dcterms:title "Vision-Language Model X"^^xsd:string ;
    dcterms:abstract "We propose..."^^xsd:string ;
    dcterms:issued "2025"^^xsd:gYear ;
    schema:url <https://openreview.net/forum?id=abc123> ;
    schema:contentUrl <https://arxiv.org/abs/2501.00001> .
```

### 9.2 Contribution and mention separation

```turtle
:paper123 skg:proposes :vlm_x ;
    skg:uses :imagenet ;
    skg:addresses :visual_question_answering ;
    skg:mentions :clip_model .
```

## 10. Maintenance Rules

When ontology semantics change:

1. Update affected TTL comments and declarations.
2. Update this semantic contract in the same change set.
3. Keep examples consistent with current domain/range and namespace definitions.

## 11. OWL vs SHACL Boundary (v6 + SHACL rollout)

1. OWL/TBox files (`skg-core.ttl`, extensions) model semantics and hierarchy only.
2. Validation-only constraints (required fields, cardinality, strict datatype checks, warning policy) belong in SHACL files:
   - `skg-core.shacl.ttl`
   - `skg-neurips-extension.shacl.ttl`
3. OWL is not the validation source for standard predicates (`dcterms:*`, `schema:*`, `foaf:name`) in operational quality gates.
4. Avoid adding global validation-only domain/range declarations on standard predicates in OWL for operational data-quality enforcement.
5. Producer modules (especially Stage 6 `rdf_converter`) MUST treat SHACL + RDF-star fallback policy checks as the validation source of truth before promotion.
6. Canonical validation pointers:
   - Core SHACL: `src/skg_pipeline/infrastructure/ontology/skg-core.shacl.ttl`
   - Extension SHACL: `src/skg_pipeline/infrastructure/ontology/skg-neurips-extension.shacl.ttl`
   - Fallback policy checks: `tests/unit/infrastructure/ontology/test_shacl_validation.py`
7. Severity policy:
   - `sh:Violation` blocks promotion.
   - `sh:Warning` is allowed only with explicit operational policy and warning metrics.

## 12. RDF-star Validation Note

Current SHACL tooling support for RDF-star quoted triples is not uniform across validators.

Operational policy for this repository:

1. Keep RDF-star constraints declared in SHACL artifacts for canonical contract documentation.
2. Use SPARQL-star policy checks in tests/harness as compatibility fallback for quoted-triple constraints (identifier annotation cardinality, source-system presence, confidence range).
   - Current fallback scope explicitly covers:
     - missing `skg:hasIdentifierValue` on quoted `<<work skg:hasIdentifier scheme>>`,
     - confidence datatype/range policy,
     - canonical identifier cardinality (`<=1`) and set-membership consistency against `hasIdentifier`,
     - `skg:hasAuthor` object typing policy (`skg:Agent` or explicit profile subclasses),
     - author-affiliation quoted-edge target/predicate consistency (`<<ScholarlyWork skg:hasAuthor Agent>>`),
     - author-affiliation object typing (`skg:affiliatedWith -> skg:Organization`).
3. Treat fallback checks as temporary implementation evidence until full SHACL RDF-star validator support is stable in the runtime stack.