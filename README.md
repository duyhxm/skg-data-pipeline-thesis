# SKG Data Pipeline — Scientific Knowledge Graph Construction

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](#)
[![lint: ruff](https://img.shields.io/badge/lint-ruff-red)](#)
[![type: mypy](https://img.shields.io/badge/type-mypy-yellow)](#)
[![test: pytest](https://img.shields.io/badge/test-pytest-green)](#)

A **modular, production-grade data pipeline** that builds a **Scientific Knowledge Graph (SKG)** from NeurIPS conference papers. The pipeline ingests metadata from OpenReview, enriches it with ArXiv and CSO topic data, validates and deduplicates records, downloads and parses PDFs, extracts semantic entities using LLMs, and exports the final knowledge graph to RDF format and GraphDB.

> **Thesis project** — Ho Chi Minh City Open University (OU).  
> Developed entirely from scratch (Phase 2 greenfield) using **Hexagonal Architecture**, **Data Projection**, and **contract-first design** with Pydantic v2.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Pipeline Stages](#pipeline-stages)
- [Module Inventory](#module-inventory)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Pipeline](#running-the-pipeline)
  - [Run mode](#run-mode)
  - [Continue mode](#continue-mode)
  - [Reprocess mode](#reprocess-mode)
  - [Example: Running stages incrementally](#example-running-stages-incrementally)
- [Human-in-the-Loop (HITL) Tool](#human-in-the-loop-hitl-tool)
- [Testing](#testing)
- [Quality Checks](#quality-checks)
- [Deployment](#deployment)
  - [LLM Server (vLLM + LiteLLM)](#llm-server-vllm--litellm)
  - [Kaggle GPU PDF Parser](#kaggle-gpu-pdf-parser)
- [Project Structure](#project-structure)

---

## Architecture Overview

The pipeline follows a **6-stage sequential architecture** with **Data Projection** — each module only reads the exact fields it needs from a MongoDB `PaperDocument` and writes back its specific output blocks. No module ever receives or holds a full document in memory.

```
  OpenReview API
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 1 — Primary Collection  (OpenReview metadata)      │
│ Stage 2 — Secondary Collection (ArXiv + CSO topics)      │
│ Stage 3 — Quality Gate          (Validation, dedup, HITL)│
│ Stage 4 — Artifact Processing   (PDF download & parse)   │
│ Stage 5 — Semantic Extraction   (LLM entity extraction)  │
│ Stage 6 — Graph Export          (RDF + GraphDB load)     │
└──────────────────────────────────────────────────────────┘
       │
       ▼
  Knowledge Graph (GraphDB) + Turtle-Star RDF files
```

### Key Design Principles

| Principle | Description |
|-----------|-------------|
| **Hexagonal Architecture** | External dependencies (MongoDB, OpenReview, LLM APIs) are behind port interfaces. Domain logic is isolated from infrastructure. |
| **Data Projection** | Modules communicate via explicit, minimal input/output projections. No shared ORM state. |
| **Contract-First** | All data boundaries are defined as Pydantic v2 `BaseModel` schemas. The schema is the single source of truth. |
| **Deterministic** | Same input + same config = same output. No hidden randomness. |
| **Three Execution Modes** | `run` (forward), `continue` (resume), `reprocess` (rollback + re-execute) with formal invariants. |
| **Graceful Shutdown** | Cooperative cancellation at module boundaries via SIGINT/SIGTERM. |

---

## Pipeline Stages

| Stage | Name | What it does | Output Blocks |
|-------|------|-------------|---------------|
| 1 | **Primary Collection** | Fetches paper metadata from the OpenReview API (titles, authors, abstracts, venue). | `core`, `source.openreview`, `audit` |
| 2 | **Secondary Collection** | Matches papers to ArXiv entries for full metadata; classifies papers with CSO (Computer Science Ontology) topics. | `source.arxiv`, `semantics.cso_topics` |
| 3 | **Quality Gate** | Validates records, detects duplicates, runs text normalization, resolves identity conflicts, and routes failed papers to human review (HITL). | `governance.qc_issues`, `dedup_key` |
| 4 | **Artifact Processing** | Downloads PDFs (OpenReview SDK + HTTP fallback), parses them to clean Markdown via Docling. | `artifacts.pdf`, `artifacts.markdown` |
| 5 | **Semantic Extraction** | Uses an LLM (Qwen 3.6-27B) to extract affiliations, bibliography entries, citation links, and ontology entities (Task, Method, Dataset, Model, Architecture). | `affiliations.*`, `citations.*`, `semantics.entities/relationships` |
| 6 | **Graph Export** | Converts MongoDB documents to RDF 1.2 Turtle-Star (`.ttls`) format using pyoxigraph; loads into GraphDB repository. | RDF files (filesystem), GraphDB named graphs |

---

## Module Inventory

The pipeline consists of **13 modules** organised by stage:

| Stage | Module Name | ModuleEnum constant | Description |
|-------|------------|---------------------|-------------|
| 1 | OpenReview Collection | `OPENREVIEW_COLLECTION` | Fetch paper metadata from OpenReview API |
| 2 | ArXiv Enrichment | `ARXIV_ENRICHMENT` | Match papers to ArXiv entries for enriched metadata |
| 2 | CSO Enrichment | `CSO_ENRICHMENT` | Classify papers with CSO ontology topics |
| 3 | Quality Gate | `QUALITY_GATE` | Validate, deduplicate, run text normalization |
| 4 | PDF Download | `PDF_DOWNLOAD` | Download PDFs from OpenReview/ArXiv |
| 4 | PDF Parsing | `PDF_PARSING` | Parse PDFs to Markdown via Docling |
| 5 | Affiliation Extraction | `AFFILIATION_EXTRACTION` | LLM-based extraction of author affiliations |
| 5 | Affiliation Matching | `AFFILIATION_MATCHING` | Link extracted affiliations to known institutions |
| 5 | Citation Extraction | `CITATION_EXTRACTION` | LLM-based extraction of bibliography entries |
| 5 | Citation Matching | `CITATION_MATCHING` | Resolve citations against known papers |
| 5 | Ontology Extraction | `ONTOLOGY_EXTRACTION` | LLM-based extraction of tasks, methods, datasets, models |
| 6 | RDF Converter | `RDF_CONVERTER` | Convert PaperDocument to Turtle-Star RDF |
| 6 | GraphDB Loader | `GRAPHDB_LOADER` | Load RDF files into a GraphDB repository |

Every module implements three execution modes (`run`, `continue`, `reprocess`) with per-paper error tracking, TRANSIENT/TERMINAL error classification, and structured logging.

---

## Prerequisites

- **Python 3.12** (managed with [uv](https://docs.astral.sh/uv/))
- **MongoDB** 6.0+ — primary persistence backend
- **uv** package manager (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- ~2 GB RAM minimum (CPU-only); 32+ GB RAM recommended if running LLM inference locally

### Optional

- **GraphDB** (free edition) — for Stage 6 GraphDB loading
- **NVIDIA GPU** with ROCm/CUDA — for Stage 5 LLM inference and Stage 4 Docling PDF parsing
- **OpenReview API credentials** — for Stage 1 (if accessing the OpenReview API directly)

---

## Installation

```bash
# Clone the repository
git clone <repo-url> skg-data-pipeline
cd skg-data-pipeline

# Install dependencies (deterministic via uv.lock)
uv sync

# Activate the virtual environment
source .venv/bin/activate   # Linux/macOS
```

### Verify installation

```bash
uv run python -c "from skg_pipeline.contracts.models.enums import ModuleEnum; print(list(ModuleEnum))"
```

Expected output — all 13 modules registered:
```
[<ModuleEnum.OPENREVIEW_COLLECTION: 'openreview_collection'>,
 <ModuleEnum.ARXIV_ENRICHMENT: 'arxiv_enrichment'>,
 <ModuleEnum.CSO_ENRICHMENT: 'cso_enrichment'>,
 <ModuleEnum.QUALITY_GATE: 'quality_gate'>,
 <ModuleEnum.PDF_DOWNLOAD: 'pdf_download'>,
 <ModuleEnum.PDF_PARSING: 'pdf_parsing'>,
 <ModuleEnum.AFFILIATION_EXTRACTION: 'affiliation_extraction'>,
 <ModuleEnum.AFFILIATION_MATCHING: 'affiliation_matching'>,
 <ModuleEnum.CITATION_EXTRACTION: 'citation_extraction'>,
 <ModuleEnum.CITATION_MATCHING: 'citation_matching'>,
 <ModuleEnum.ONTOLOGY_EXTRACTION: 'ontology_extraction'>,
 <ModuleEnum.RDF_CONVERTER: 'rdf_converter'>,
 <ModuleEnum.GRAPHDB_LOADER: 'graphdb_loader'>]
```

---

## Configuration

### Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `SKG_MONGODB_URI` | **Yes** | MongoDB connection string (e.g. `mongodb://localhost:27017`) |
| `SKG_OPENREVIEW_API_KEY` | Stage 1 | OpenReview API key |
| `SKG_OPENREVIEW_API_SECRET` | Stage 1 | OpenReview API secret |
| `SKG_GDRIVE_OAUTH_CLIENT_SECRET_PATH` | If using GDrive | Path to GDrive OAuth client secret JSON |
| `SKG_GDRIVE_FOLDER_ID` | If using GDrive | GDrive folder ID for artifact storage |

Create a `.env` file at the project root:

```bash
SKG_MONGODB_URI=mongodb://localhost:27017
SKG_OPENREVIEW_API_KEY=your_key_here
SKG_OPENREVIEW_API_SECRET=your_secret_here
```

### Runtime configuration

The `config/runtime/` directory contains all pipeline YAML settings:

```text
config/runtime/
├── settings.yaml        # Global settings (environment, logging level)
├── mongodb.yaml         # MongoDB connection (database name, collections)
├── storage.yaml         # Object storage backend (local filesystem or GDrive)
├── llm.yaml             # LLM adapter configuration
├── hitl.yaml            # HITL profile definitions
├── stages/              # Per-module default configuration
│   ├── collect.yaml     # Stage 1: OpenReview collection
│   ├── enrich.yaml      # Stage 2: ArXiv + CSO enrichment
│   ├── quality.yaml     # Stage 3: Quality gate
│   ├── artifact.yaml    # Stage 4: PDF download + parse
│   ├── semantic.yaml    # Stage 5: LLM extraction
│   └── export.yaml      # Stage 6: RDF export + GraphDB
└── apis/                # External API endpoint configs
```

---

## Running the Pipeline

The pipeline is invoked via a single CLI entry point:

```bash
uv run python scripts/ops/run_pipeline.py <command> [options]
```

### Run mode

Execute one or more modules for a job (identified by venue/year):

```bash
uv run python scripts/ops/run_pipeline.py run \
    --job-id neurips_2024 \
    --modules OPENREVIEW_COLLECTION ARXIV_ENRICHMENT CSO_ENRICHMENT QUALITY_GATE \
    --collectors-config '{"openreview_collection": {"venue": "NeurIPS 2024"}}'
```

**Important**: Modules execute in **DAG topological order** — upstream dependencies run first. The engine automatically determines the correct execution sequence and warns about missing upstream modules.

Run for **all known job IDs**:

```bash
uv run python scripts/ops/run_pipeline.py run \
    --all-jobs \
    --modules OPENREVIEW_COLLECTION ARXIV_ENRICHMENT \
    --collectors-config '{}'
```

### Continue mode

Resume an interrupted or partially completed job:

```bash
uv run python scripts/ops/run_pipeline.py continue \
    --job-id neurips_2024
```

The engine detects which modules completed in the previous run and resumes from the first incomplete module. This is safe to call repeatedly — already-completed modules are skipped.

### Reprocess mode

Re-execute from a specific module, automatically rolling back all downstream work:

```bash
uv run python scripts/ops/run_pipeline.py reprocess \
    --job-id neurips_2024 \
    --from-module PDF_PARSING
```

**What reprocess does:**
1. Validates the I7 invariant — the re-entry query must not depend on fields being rolled back
2. Rolls back MongoDB blocks owned by `from_module` and all downstream modules
3. Resets control-plane state (`module_completion` = false, clears `module_failures`)
4. Downgrades `governance.state` to the appropriate pre-stage boundary
5. Re-executes the affected modules in DAG order

### Example: Running stages incrementally

Typical workflow for a new venue year:

```bash
# Step 1: Collect primary metadata
uv run python scripts/ops/run_pipeline.py run \
    --job-id neurips_2022 \
    --modules OPENREVIEW_COLLECTION \
    --collectors-config '{"openreview_collection": {"venue": "NeurIPS 2022"}}'

# Step 2: Enrich metadata
uv run python scripts/ops/run_pipeline.py run \
    --job-id neurips_2022 \
    --modules ARXIV_ENRICHMENT CSO_ENRICHMENT \
    --collectors-config '{}'

# Step 3-6: Continue with quality gate, artifacts, extraction, export
uv run python scripts/ops/run_pipeline.py continue \
    --job-id neurips_2022
```

---

## Human-in-the-Loop (HITL) Tool

The pipeline includes a dedicated tool for reviewing quality-gate failures. It exports failed papers to CSV for human annotation and imports the reviewed decisions back.

```bash
# Export quarantined papers for human review
uv run python -m skg_pipeline.tools.hitl.cli export \
    --profile dev \
    --job-id neurips_2024 \
    --out /tmp/hitl_export.csv

# Import human decisions
uv run python -m skg_pipeline.tools.hitl.cli import \
    --profile dev \
    --format csv \
    --in /tmp/hitl_export_reviewed.csv \
    --reviewer "Dr. Smith"
```

HITL profiles are defined in `config/runtime/hitl.yaml` (dev, staging, prod).

---

## Testing

The project uses **pytest** with a three-tier test pyramid (~1600+ unit tests):

```bash
# Run the full unit test suite
uv run --with pytest pytest tests/unit/

# Run with coverage
uv run --with pytest pytest tests/unit/ --cov=src/skg_pipeline

# Run integration tests (require MongoDB)
uv run --with pytest pytest tests/integration/

# Run tests for a specific module
uv run --with pytest pytest tests/unit/modules/stage5_semantic_extraction/ontology_extraction/

# Run slow tests (marked with @pytest.mark.slow)
uv run --with pytest pytest -m slow tests/
```

**Test organization:**

```text
tests/
├── unit/                    # Fast, isolated tests with mocked dependencies
│   ├── app/                 # Orchestrator and workflow tests
│   │   ├── orchestrators/   # PipelineEngine, bootstrapper, module_registry
│   │   └── workflows/       # Per-module flow tests (by stage)
│   ├── modules/             # Per-module worker/worker tests
│   ├── infrastructure/      # Adapter and port tests
│   ├── contracts/           # Schema validation tests
│   └── tools/               # HITL tool tests
├── integration/             # Cross-module boundaries with real adapters
├── fixtures/                # Shared test data (JSON, JSONL, TTL samples)
└── artifacts/               # Generated test outputs (gitignored)
```

---

## Quality Checks

```bash
# Lint with ruff
uv run --with ruff ruff check src/

# Type check with mypy
uv run --with mypy mypy src/

# Full quality gate
uv run --with pytest pytest tests/unit/ && \
uv run --with ruff ruff check src/ && \
uv run --with mypy mypy src/
```

Configuration files:
- `ruff.toml` — lint rules (line length 100, import sorting, bug detection)
- `pytest.ini` — test configuration and ignored legacy tests
- `.python-version` — Python 3.12

---

## Deployment

### LLM Server (vLLM + LiteLLM)

Stage 5 semantic extraction requires an LLM endpoint. The project includes a deployment kit for **Qwen 3.6-27B** on **AMD ROCm**:

```bash
cd deploy/llm-server/

# Copy and edit environment
cp .env.example .env
# Set HF_TOKEN and LITELLM_MASTER_KEY

# Deploy (Docker Compose)
bash deploy.sh

# Verify health
bash healthcheck.sh
```

The stack uses:
- **vLLM** with ROCm backend for model inference (`vllm/vllm-openai-rocm:latest`)
- **LiteLLM** as a proxy layer for API key management and routing
- Auto-configured: `max_num_seqs=48`, `max_num_batched_tokens=24576`

See [`deploy/llm-server/README.md`](deploy/llm-server/README.md) for full instructions.

### Kaggle GPU PDF Parser

The PDF parsing module (Stage 4) uses [Docling](https://github.com/DS4SD/docling) and benefits from GPU acceleration. A Kaggle deployment script is included:

```bash
# Install the kaggle-parser extra dependencies
uv sync --extra kaggle-parser

# See the Kaggle notebook runner
deploy/kaggle/run_on_kaggle.py
```

See [`deploy/kaggle/README.md`](deploy/kaggle/README.md) for setup instructions.

---

## Project Structure

```text
src/skg_pipeline/              # Production source code
├── app/
│   ├── orchestrators/         # PipelineEngine, bootstrapper, module registry
│   └── workflows/             # Stage-specific flow runners (one per module)
│       ├── stage1_primary/    # openreview_flow.py
│       ├── stage2_secondary/  # arxiv_flow.py, cso_flow.py
│       ├── stage3_quality_gate/ # quality_flow.py
│       ├── stage4_artifact_processing/ # pdf_flow.py, pdf_parsing_flow.py
│       ├── stage5_semantic_extraction/ # affiliation_flow.py, citation_flow.py, ...
│       └── stage6_graph_export/ # rdf_converter_flow.py, graphdb_loader_flow.py
├── config/                    # Configuration loading + Pydantic validation
│   ├── loader.py
│   ├── models.py
│   ├── settings.py
│   └── secrets_resolver.py
├── contracts/                 # Data contracts (Pydantic v2 models)
│   └── models/
│       ├── paper_doc.py       # PaperDocument — the central document model
│       ├── pipeline_doc.py    # PipelineJobDocument, PipelineRunRecord
│       ├── enums.py           # ModuleEnum, PaperStateEnum, RunStatusEnum
│       └── paper_blocks/      # 8 semantic blocks (core, source, semantics, ...)
├── infrastructure/            # External system adapters (Hexagonal ports)
│   ├── persistence/           # MongoDB repositories (PaperRepository, etc.)
│   ├── storage/               # ObjectStoragePort + GDrive/Local adapters
│   ├── base_clients/          # HTTP client, LLM port (LlmPort + LiteLlmAdapter)
│   ├── logging/               # Structured logging helpers (get_logger, build_event_extra)
│   ├── graphdb/               # GraphDB client (GraphDbPort + GraphDbClient via httpx)
│   └── ontology/              # RDF ontology definitions (SKG core SHACL shapes)
├── modules/                   # Business logic — one package per module
│   ├── stage1_primary/openreview_collection/
│   ├── stage2_secondary/arxiv_enrichment/
│   ├── stage2_secondary/cso_enrichment/
│   ├── stage3_quality_gate/quality_assurance/
│   ├── stage4_artifact_processing/pdf_download/
│   ├── stage4_artifact_processing/pdf_parsing/
│   ├── stage5_semantic_extraction/affiliation_extraction/
│   ├── stage5_semantic_extraction/affiliation_matching/
│   ├── stage5_semantic_extraction/citation_extraction/
│   ├── stage5_semantic_extraction/citation_matching/
│   ├── stage5_semantic_extraction/ontology_extraction/
│   ├── stage6_graph_export/rdf_converter/
│   └── stage6_graph_export/graphdb_loader/
├── tools/
│   └── hitl/                  # HITL export/import CLI
└── quality/                   # Quality metrics and validation gates

tests/                         # 1600+ unit tests + integration tests
config/                        # YAML runtime configuration
scripts/                       # Operational scripts
├── ops/                       # run_pipeline.py, export-thesis-repo.sh
├── data/                      # Data preparation and migration scripts
├── quality/                   # Quality analysis scripts
└── reports/                   # Report generation scripts

deploy/                        # Deployment kits
├── llm-server/                # vLLM + LiteLLM Docker Compose stack
└── kaggle/                    # Kaggle GPU PDF parser runner
```

---

## License

MIT License.

---

## Authors

- **Duy Huynh** — [2251012049duy@ou.edu.vn](mailto:2251012049duy@ou.edu.vn)  
  Ho Chi Minh City Open University, Faculty of Information Technology

---

*Built with Python 3.12, Pydantic v2, MongoDB, and ❤️.*
