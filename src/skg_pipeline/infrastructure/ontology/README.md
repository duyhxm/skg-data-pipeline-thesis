# Ontology Folder Guide

## 1. Folder Mission

This folder stores ontology assets used by the SKG RDF export layer.
Canonical location: `src/skg_pipeline/infrastructure/ontology/`.
It keeps a clear split between:

- reusable core schema
- venue-specific schema extensions
- seed instances
- ontology design specification
- SHACL validation baselines for ontology constraints

Workstream status note:
- Ontology redesign v6 spec is finalized, but rollout execution is tracked in `docs/tasks/platform/ontology-redesign-v6-tasks.md` (ONT-01..ONT-03).
- SHACL baseline rollout is tracked separately in `docs/tasks/platform/ontology-constraints-and-shacl-tasks.md` (SHACL-01..05, completed).

## 2. Current File Layout

- skg-core.ttl
- skg-neurips-extension.ttl
- skg-neurips-seed.ttl
- skg-example-papers.ttl
- skg-core.shacl.ttl
- skg-neurips-extension.shacl.ttl
- ontology-semantic-contract.md

## 3. File Roles

### skg-core.ttl

- Canonical core TBox for source-agnostic scholarly modeling.
- Defines shared classes and properties (work, author, organization, venue, topics, identifiers).
- Defines core ML research semantics shared across sources (task, dataset, method hierarchy, architecture, model, and their relations).
- Must remain reusable across data sources.

### skg-neurips-extension.ttl

- NeurIPS-specific TBox extension.
- Adds NeurIPS domain terms that should not live in core.
- Imports skg-core.ttl.

### skg-neurips-seed.ttl

- NeurIPS ABox seed instances.
- Contains starter individuals for extension terms.
- Includes reusable identifier scheme seed nodes used by NeurIPS runtime data.
- Imports skg-neurips-extension.ttl.

### ontology-semantic-contract.md

- Normative semantic guide for entities and properties in current ontology assets.
- Consolidates phase-2 conceptual definitions and binds them to canonical TTL usage.
- Defines disambiguation rules, RDF-star annotation patterns, and modeling constraints.

### old-skg.ttl

- Frozen legacy stage-1 ontology.
- Kept for backward reference and migration context in archive path:
    `old-data-pipeline-phase-1/rdf_converter/ontology/old-skg.ttl`.
- Not the active schema for new graph output.

### old-skg-bridge.ttl

- Mapping bridge from legacy old-skg terms to active SKG terms.
- Stored in archive path:
    `old-data-pipeline-phase-1/rdf_converter/ontology/old-skg-bridge.ttl`.
- Used for compatibility and migration workflows.
- Optional for runtime loading, depending on migration needs.

## 4. Structural Rules

### TBox vs ABox Separation

- TBox (schema) stays in core and extension files.
- ABox (instances) stays in seed files.
- Do not mix large seed data into TBox files.

### Graph-Facing Scope

- Keep graph-facing ontology clean and thesis-focused.
- Operational filtering metadata can stay in pipeline storage layers.
- Current NeurIPS extension intentionally excludes decision/reject modeling terms.

### Legacy Isolation

- Legacy ontology remains isolated under:
    `old-data-pipeline-phase-1/rdf_converter/ontology/`.
- New modeling should not be added to legacy files.

## 5. Namespace Conventions

- skg: https://duyhxm.github.io/skg-ontology/core#
- skg-neurips: https://duyhxm.github.io/skg-ontology/neurips#
- skgr: https://duyhxm.github.io/skg-ontology/resource/core/
- skgr-neurips: https://duyhxm.github.io/skg-ontology/resource/neurips/
- nkgo: http://neurips-kg.org/ontology# (legacy only)

Guideline:

- ontology/* namespace for schema terms
- resource/* namespace for seed instances

## 6. Canonical Phase-2 Load Strategy

The canonical phase-2 ontology loading order (per governance decision 2026-04-12):

**Active Model (Primary):**

1. skg-core.ttl
2. skg-neurips-extension.ttl
3. skg-neurips-seed.ttl

**Legacy Compatibility (Optional):**

4. old-data-pipeline-phase-1/rdf_converter/ontology/old-skg.ttl
5. old-data-pipeline-phase-1/rdf_converter/ontology/old-skg-bridge.ttl

**Import Dependencies:**

- skg-neurips-extension.ttl imports skg-core.ttl
- skg-neurips-seed.ttl imports skg-neurips-extension.ttl
- old-skg-bridge.ttl does not replace active schema; it provides term mappings for legacy compatibility only

## 7. Naming and Placement Rules

- Keep all ontology artifacts in this folder.
- Do not encode version numbers in file names.
- Put version in ontology header fields (owl:versionInfo and owl:versionIRI).

Recommended patterns:

- Core schema: skg-core.ttl
- Source or venue extension: skg-<source>-extension.ttl
- Source or venue seed: skg-<source>-seed.ttl
- Semantic contract: ontology-semantic-contract.md
- Legacy frozen artifacts: old-*.ttl (archive only)
- Legacy mapping bridge: old-*-bridge.ttl (archive only)

## 8. Update Checklist

When editing ontology files:

1. Preserve TBox/ABox boundaries.
2. Keep namespace usage consistent.
3. Keep imports valid after changes.
4. Update issued date and version metadata when required.
5. Update `ontology-semantic-contract.md` if semantics changed.
6. Re-parse all TTL files.

Validation command example:

uv run python - <<'PY'
from pathlib import Path
import rdflib

base = Path('src/skg_pipeline/infrastructure/ontology')
for p in sorted(base.glob('*.ttl')):
    g = rdflib.Graph()
    g.parse(p, format='turtle')
    print(f'OK {p} triples={len(g)}')
PY
