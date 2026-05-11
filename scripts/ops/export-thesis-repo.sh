#!/usr/bin/env bash
# ============================================================================
# export-thesis-repo.sh
# ============================================================================
# Export a clean thesis-ready source tree from the skg-data-pipeline repo.
#
# Usage:
#   ./scripts/ops/export-thesis-repo.sh [target_dir]
#
#   target_dir — where to export (default: ~/skg-data-pipeline-thesis)
#
# What it does:
#   1. Creates target_dir (overwrites if exists + confirmed)
#   2. Copies ONLY thesis-relevant files (source, tests, docs, config, etc.)
#   3. Creates a fresh .gitignore
#   4. Optionally git init + initial commit
#   5. Prints summary of what was copied
#
# Idempotent: safe to re-run anytime after code changes.
# The target_dir is a STANDALONE folder — no symlinks back to source.
# ============================================================================

set -euo pipefail

# ─── Config ─────────────────────────────────────────────────────────────────

SOURCE_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
TARGET_DIR="${1:-$HOME/skg-data-pipeline-thesis}"
GIT_INIT="${GIT_INIT:-true}"         # Set to "false" to skip git init

# ─── File lists ─────────────────────────────────────────────────────────────
# Files/directories to copy from SOURCE_DIR → TARGET_DIR
# These are the cleaned thesis deliverables.

SOURCE_TREES=(
    # Production source — the core pipeline
    "src/skg_pipeline"

    # Tests — quality evidence
    "tests"

    # Runtime configuration
    "config"

    # Operational & migration scripts
    "scripts"

    # Deployment configs (Kaggle GPU, LLM server)
    "deploy"
)

SOURCE_FILES=(
    # Project metadata
    "pyproject.toml"
    "uv.lock"
    "README.md"

    # Linting / formatting / quality
    "ruff.toml"
    "pytest.ini"
    ".python-version"
    ".editorconfig"
    ".markdownlint.json"
    ".prettierrc"

    # Git
    ".gitignore"
)

# Files/directories to EXCLUDE from SOURCE_TREES (gitignore-style patterns)
# These are development artefacts not needed for the thesis.
EXCLUDE_PATTERNS=(
    # Bytecode & caches
    "__pycache__"
    "*.pyc"
    ".pytest_cache"
    ".coverage"
    ".mypy_cache"
    ".ruff_cache"
    ".gitnexus"
    "node_modules"

    # Generated test data
    "tests/artifacts"

    # IDE / agent config directories
    ".opencode"
    ".cursor"
    ".agents"
    ".github"
    ".claude"
    ".vscode"
    ".idea"
    ".scratch"
    "AGENTS.md"
    "CLAUDE.md"
    "opencode.json"
    "opencode-schema.json"
    "model-schema.json"
    "tui.json"

    # Build artefacts
    "*.egg-info"
    "dist"
    "build"

    # Large generated binary files in root
    "pytest"
    "uuid"
    "session-thiet-ke-lai-luong-van-hanh.md"

    # DVC internals
    ".dvc"

    # Research (Phase 1 remnant, not the new pipeline)
    "src/research"

)

# ─── Fresh .gitignore for thesis repo ───────────────────────────────────────

read -r -d '' THESIS_GITIGNORE << 'GITIGNORE' || true
# Virtual Environments
.venv/
venv/
env/

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
*.egg-info/
*.egg
dist/
build/

# Testing
.pytest_cache/
.coverage
.coverage.*
htmlcov/

# Environment & Secrets
.env
.env.local
.env.*.local

# IDE
.vscode/
.idea/
*.swp
*.swo

# Project Data (Generated — not tracked)
/data/
/output/
/logs/

# OS
.DS_Store

# Large generated files
/tests/artifacts/

# Caches
.mypy_cache/
.ruff_cache/
.gitnexus/
node_modules/
GITIGNORE

# ─── Colours ────────────────────────────────────────────────────────────────

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Colour

# ─── Helpers ────────────────────────────────────────────────────────────────

info()  { echo -e "${CYAN}[INFO]${NC}  $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
err()   { echo -e "${RED}[ERR]${NC}   $*" >&2; }

# ─── Pre-flight checks ──────────────────────────────────────────────────────

if [ ! -d "$SOURCE_DIR/.git" ]; then
    err "This script must be run from within the skg-data-pipeline repository."
    err "SOURCE_DIR=$SOURCE_DIR"
    exit 1
fi

if ! command -v rsync &>/dev/null; then
    err "'rsync' is required but not installed. Install it first."
    err "  Ubuntu/Debian: sudo apt install rsync"
    err "  macOS:         already installed"
    exit 1
fi

# ─── Handle existing target ─────────────────────────────────────────────────

if [ -d "$TARGET_DIR" ]; then
    warn "Target directory already exists: $TARGET_DIR"
    echo -n "Overwrite it? All contents will be DELETED. [y/N] "
    read -r CONFIRM
    if [ "$CONFIRM" != "y" ] && [ "$CONFIRM" != "Y" ]; then
        info "Aborted by user."
        exit 0
    fi
    rm -rf "$TARGET_DIR"
    ok "Removed existing directory."
fi

# ─── Create target ──────────────────────────────────────────────────────────

mkdir -p "$TARGET_DIR"
info "Exporting thesis repository to: $TARGET_DIR"

# ─── Build rsync exclude rules ──────────────────────────────────────────────

RSYNC_EXCLUDES=()
for pattern in "${EXCLUDE_PATTERNS[@]}"; do
    RSYNC_EXCLUDES+=(--exclude="$pattern")
done

# ─── Copy directory trees ───────────────────────────────────────────────────

TREE_COUNT=0
for tree in "${SOURCE_TREES[@]}"; do
    SRC="$SOURCE_DIR/$tree"
    DST="$TARGET_DIR/$(dirname "$tree")"
    if [ ! -e "$SRC" ]; then
        warn "Source tree not found, skipping: $SRC"
        continue
    fi
    mkdir -p "$DST"
    # shellcheck disable=SC2086
    rsync -a --delete "${RSYNC_EXCLUDES[@]}" "$SRC" "$DST/"
    TREE_COUNT=$((TREE_COUNT + 1))
done

# ─── Copy individual files ──────────────────────────────────────────────────

FILE_COUNT=0
for file in "${SOURCE_FILES[@]}"; do
    SRC="$SOURCE_DIR/$file"
    DST="$TARGET_DIR/$file"
    if [ ! -f "$SRC" ]; then
        warn "Source file not found, skipping: $SRC"
        continue
    fi
    mkdir -p "$(dirname "$DST")"
    cp "$SRC" "$DST"
    FILE_COUNT=$((FILE_COUNT + 1))
done

# ─── Write fresh .gitignore ─────────────────────────────────────────────────

echo "$THESIS_GITIGNORE" > "$TARGET_DIR/.gitignore"
ok "Written fresh .gitignore for thesis repo."

# ─── Summary ────────────────────────────────────────────────────────────────

echo ""
echo -e "${GREEN}═══════════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}  Export complete!${NC}"
echo -e "${GREEN}═══════════════════════════════════════════════════════════════${NC}"
echo ""
echo "  Source: $SOURCE_DIR"
echo "  Target: $TARGET_DIR"
echo ""
echo "  Directory trees copied: $TREE_COUNT"
echo "  Individual files copied: $FILE_COUNT"
echo ""
echo -e "${CYAN}  Contents:${NC}"
echo "    src/skg_pipeline/     — Pipeline source code"
echo "    tests/                — Unit & integration tests"
echo "    config/               — Runtime configuration"
echo "    scripts/              — Dev/ops scripts"
echo "    deploy/               — Kaggle & LLM server deploy config"
echo "    pyproject.toml        — Project metadata & dependencies"
echo "    uv.lock               — Lock file"
echo "    README.md             — Project README"
echo "    + linter config files (.editorconfig, .gitignore, ...)"
echo ""

# ─── Git init (optional) ────────────────────────────────────────────────────

if [ "$GIT_INIT" = "true" ]; then
    info "Initialising git repository..."
    cd "$TARGET_DIR"
    git init -q
    git checkout -q -b main
    git add .
    git commit -q -m "feat: init thesis source code — SKG Data Pipeline

Clean repository containing the Phase 2 modular pipeline implementation
for Scientific Knowledge Graph construction from NeurIPS papers.

Pipeline stages:
  1. Primary Collection (OpenReview)
  2. Secondary Collection (ArXiv, CSO)
  3. Quality Gate (validation, dedup, HITL)
  4. Artifact Processing (PDF download & parsing)
  5. Semantic Extraction (LLM-based entity extraction)
  6. Graph Export (RDF conversion & GraphDB loading)
"
    COMMIT_HASH="$(git rev-parse --short HEAD)"
    ok "Git repository initialised (commit $COMMIT_HASH)"
    echo ""
    echo -e "${CYAN}  To push to GitHub:${NC}"
    echo "    cd $TARGET_DIR"
    echo "    git remote add origin git@github.com:<your-username>/skg-data-pipeline.git"
    echo "    git push -u origin main"
    echo ""
else
    info "Skipping git init (GIT_INIT=false)."
    echo -e "${CYAN}  To add git manually:${NC}"
    echo "    cd $TARGET_DIR"
    echo "    git init && git add . && git commit -m 'feat: init thesis repo'"
    echo "    git remote add origin ..."
    echo "    git push -u origin main"
    echo ""
fi

# ─── Stats ───────────────────────────────────────────────────────────────────

echo -e "${CYAN}  Size & file count:${NC}"
cd "$TARGET_DIR"
FILES=$(find . -type f -not -path './.git/*' | wc -l)
SIZE=$(du -sh . | cut -f1)
echo "    $FILES files, $SIZE total"
echo ""
echo -e "${GREEN}═══════════════════════════════════════════════════════════════${NC}"
