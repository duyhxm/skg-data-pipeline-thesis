# Venue Configuration (v2 Path-List + Deterministic Resolver)

This directory defines source- and venue-specific extraction config for the OpenReview field mapper.

## Structure

```text
config/venues/
  neurips/
    venue_profile.yaml
```

### Current Status (2026-04-16)

- **`venue_profile.yaml`**: ✅ ACTIVE — defines venue identity, API versions, and venue IDs by year
- **`field_mappings.yaml` (v2)**: ❌ REMOVED — was a design artifact; v1.0 simple field_mappings from `config/field_mappings/*.yaml` are the current active implementation

## Design Principles

1. Mapping keys follow output contract keys (profile schema), not ontology keys.
2. Each field uses ordered `paths`; extractor picks the first non-empty value.
3. One config file handles multiple years by listing all candidate paths.
4. OpenReview API version and venue IDs resolve from `venue_profile.yaml` only.
5. Runtime must not probe OpenReview APIs (no v1/v2 trial-and-error switching).

## venue_profile.yaml Contract (v2)

Purpose:

1. Declare venue identity and supported years.
2. Define deterministic `api_by_year` mapping.
3. Define deterministic `venue_ids_by_year_track` mapping.
4. Define default context values.

Required deterministic keys:

1. `supported_years`
2. `api_by_year`
3. `venue_ids_by_year_track`

Example:

```yaml
version: "2.0"
source: "openreview"
venue: "neurips"
venue_label: "NeurIPS"

supported_years:
  - 2021
  - 2022
  - 2023
  - 2024

api_by_year:
  "2024": "v2"

venue_ids_by_year_track:
  "2024":
    conference:
      - "NeurIPS.cc/2024/Conference"
    datasets_and_benchmarks:
      - "NeurIPS.cc/2024/Datasets_and_Benchmarks_Track"

defaults:
  venue_type: "conference"
  source_name: "openreview"
```

## OpenReview Runtime Resolution Policy

1. Source-request assembly resolves `fetch_config.api_version` by `venue_name + year`.
2. If `venue_id` or `venue_ids` is not explicitly provided, resolver fills deterministic IDs by `venue_name + year + track`.
3. `api_version_overrides` is legacy fallback only; no API probing is allowed.
4. Missing year or track mapping fails fast with a clear configuration error.

## Field Extraction (v1.0 Active Implementation)

Active field extraction rules are in `config/field_mappings/*.yaml` (simple path-based format).

### Design Artifact: field_mappings.yaml (v2)

The v2 complex field_mappings.yaml with extractors, post-process directives (`build_venue`, `build_links`, `derive_submission_status`), and normalization rules was designed but **never wired into the mapper**. See ADR and status-board for context:

- **Design Spec**: `docs/designs/pipelines/ingest/field-mapper-venue-aware-redesign.md`
- **Status**: Task T-045 (MAINTAIN) + T-043 (BUILD) delivered the design and config, but implementation wiring for v2 mapper was deferred to future refactor (tracked separately)
- **Current State**: v1.0 simple path extraction is the active implementation

**Migration Path**: When mapper is refactored to v2:
1. Extract v2 logic from archived status-board entry
2. Implement extractor registry (first_non_empty, list, paired_list, regex_capture, constant)
3. Wire post-process directives into mapper output
4. Update schema sync to include venue object building

## Path Prefixes

1. Raw payload path, for example `content.title`
2. Context path, prefix `$context.`
3. Constant path, prefix `$const.`

## Contract Safety Rules

1. Every field key in `fields` must exist in target profile contract, or be consumed by a documented post-process target.
2. Missing required field is a record-level extraction error.
3. Final output must validate against profile schema.

## Why No Year Overrides in v1

1. Path list already captures year drift in one place.
2. Less config branching is easier to maintain and test.
3. Add v2 extension only when evidence shows path-list alone is insufficient.
