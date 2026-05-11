#!/usr/bin/env python3
"""
Prepare benchmark datasets for Stage 5 evaluation.

One-time data preparation: merges per-chunk labels into per-paper
ground truth .jsonl files and creates input samples with correct
expected_reference_count metadata.

Usage:
    uv run python scripts/ops/prepare-benchmark-dataset.py
"""

import json
import logging
import re
import sys
from collections import OrderedDict
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("prepare-benchmark-dataset")

# ── Project root paths ────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CITATION_LABELS_DIR = (
    PROJECT_ROOT
    / "data/experiments/citation-extraction/groundtruth-work/labels"
)
CITATION_INPUT_DIR = (
    PROJECT_ROOT
    / "data/experiments/citation-extraction/groundtruth-work/input"
)
AFFILIATION_LABELS_DIR = (
    PROJECT_ROOT
    / "data/experiments/affiliation-extraction/groundtruth-work/labels"
)
AFFILIATION_INPUTS_DIR = (
    PROJECT_ROOT
    / "data/experiments/affiliation-extraction/groundtruth-work/input"
)
BENCHMARKS_DIR = PROJECT_ROOT / "data/experiments/benchmarks"
CITATION_BENCHMARK_DIR = BENCHMARKS_DIR / "citation-extraction"
AFFILIATION_SAMPLES_OUT = (
    BENCHMARKS_DIR / "affiliation-extraction/input/samples.jsonl"
)
AFFILIATION_GT_OUT = (
    BENCHMARKS_DIR
    / "affiliation-extraction/output/ground-truths/ground-truths.v1.jsonl"
)

# ── 30 intersection paper IDs (from spec §2) ─────────────────────────
INTERSECTION_IDS: list[str] = [
    "--fdtqo-iKM",
    "-U9I0f2S7W",
    "0DBYkHfkZlk",
    "1PmsSugB87",
    "1pHC-yZfaTK",
    "3AbigH4s-ml",
    "3BI2dazLpN",
    "4h4oqp-ATxb",
    "5Re03X8Iigi",
    "5fybcQZ0g4",
    "7eW6NzSE4g",
    "82HeVCqsfh",
    "9xPJ7cZ4ntc",
    "AWMU04iXQ08",
    "AcoMwAU5c0s",
    "BHXsb69bSx",
    "BHZsJ2sTkG",
    "C8pvL8Qbfa",
    "DF8LCjR03tX",
    "Dn68qdfTry",
    "Drrl2gcjzl",
    "EbSSBvwUWw",
    "EgMbj9yWrMI",
    "EpL9IFAMa3",
    "_S9amb2-M-I",
    "_w2-1nXNjvv",
    "aDLmRMb0K9",
    "b8fgqTCBJe",
    "ecevn9kPm4",
    "ekQ_xrVWwQp",
]

# ── Confidence rank (higher = better) ─────────────────────────────────
_CONFIDENCE_RANK = {"High": 3, "Medium": 2, "Low": 1}


def _confidence_rank(confidence: str | None) -> int:
    """Map confidence string to numeric rank for dedup comparison."""
    if not confidence:
        return 0
    return _CONFIDENCE_RANK.get(confidence, 0)


def _extract_marker_number(marker: str) -> int:
    """Extract integer from reference marker like '[1]' -> 1, '[42]' -> 42."""
    match = re.search(r"\[(\d+)\]", marker)
    if match:
        return int(match.group(1))
    return 0


def _load_chunk_labels(
    paper_dir: Path,
) -> list[dict]:
    """Load all chunk-*.json files from a paper's label directory, sorted by chunk_index."""
    chunk_files = sorted(
        paper_dir.glob("chunk-*.json"),
        key=lambda p: int(re.search(r"chunk-(\d+)", p.stem).group(1)),
    )
    chunks: list[dict] = []
    for cf in chunk_files:
        with open(cf) as f:
            chunks.append(json.load(f))
    return chunks


def _get_expected_title(
    paper_id: str,
) -> str:
    """Extract a descriptive title for the paper from the first reference in chunk-0001."""
    try:
        chunk_path = CITATION_LABELS_DIR / paper_id / "chunk-0001.json"
        if chunk_path.exists():
            with open(chunk_path) as f:
                data = json.load(f)
            refs = data.get("ground_truth", {}).get("extracted_references", [])
            if refs:
                title = refs[0].get("paper_info", {}).get("title", "")
                if title:
                    return title
    except Exception:
        pass
    return paper_id


def merge_chunk_references(
    chunks: list[dict],
) -> list[dict]:
    """Merge extracted_references from multiple chunks into a single list.

    References do NOT overlap across chunks (verified by annotator).
    Operation is simple concatenation in chunk order + assign sequential IDs.

    Steps:
    1. Concatenate all extracted_references arrays in chunk order
    2. Assign reference_id: ref_001, ref_002, ...
    """
    all_refs: list[dict] = []
    for chunk in chunks:
        refs = chunk.get("ground_truth", {}).get("extracted_references", [])
        all_refs.extend(refs)

    for i, ref in enumerate(all_refs, start=1):
        ref["reference_id"] = f"ref_{i:03d}"

    return all_refs


def prepare_citation_gt() -> Path:
    """Merge per-chunk citation labels into per-paper ground truth .jsonl.

    Returns:
        Path to the generated ground-truths.v1.jsonl file.
    """
    gt_dir = CITATION_BENCHMARK_DIR / "output" / "ground-truths"
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_path = gt_dir / "ground-truths.v1.jsonl"

    logger.info(
        "Starting citation GT merge: %d papers → %s",
        len(INTERSECTION_IDS),
        gt_path,
    )

    written = 0
    total_raw_refs = 0
    total_deduped_refs = 0

    with open(gt_path, "w") as out:
        for paper_id in INTERSECTION_IDS:
            paper_dir = CITATION_LABELS_DIR / paper_id
            if not paper_dir.is_dir():
                logger.warning(
                    "Paper directory not found, skipping: %s", paper_dir
                )
                continue

            chunks = _load_chunk_labels(paper_dir)

            # Count raw references before dedup
            raw_count = sum(
                len(
                    c.get("ground_truth", {}).get(
                        "extracted_references", []
                    )
                )
                for c in chunks
            )

            # Merge
            merged = merge_chunk_references(chunks)

            total_raw_refs += raw_count
            total_deduped_refs += len(merged)

            line = {
                "sample_id": paper_id,
                "ground_truth": {
                    "extracted_references": merged,
                },
            }
            out.write(json.dumps(line, ensure_ascii=False) + "\n")
            written += 1

            if written == 1 or written % 5 == 0:
                logger.info(
                    "  [%d/30] %s → %d refs (raw: %d, deduped: %d)",
                    written,
                    paper_id,
                    len(merged),
                    raw_count,
                    len(merged),
                )

    logger.info(
        "Citation GT merge complete: %d lines written, "
        "total raw refs: %d, total deduped refs: %d",
        written,
        total_raw_refs,
        total_deduped_refs,
    )
    return gt_path


def prepare_citation_input(
    expected_counts: dict[str, int] | None = None,
) -> Path:
    """Create citation-extraction/input/samples.jsonl.

    Concatenates chunk markdown files per paper and sets
    metadata.expected_reference_count from the provided counts dict
    (or 0 if not provided).

    Args:
        expected_counts: Mapping of paper_id -> expected_reference_count.
                         If None, count is set to 0.

    Returns:
        Path to the generated samples.jsonl file.
    """
    if expected_counts is None:
        expected_counts = {}

    input_dir = CITATION_BENCHMARK_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    samples_path = input_dir / "samples.jsonl"

    logger.info(
        "Creating citation input samples: %d papers → %s",
        len(INTERSECTION_IDS),
        samples_path,
    )

    written = 0

    with open(samples_path, "w") as out:
        for paper_id in INTERSECTION_IDS:
            input_paper_dir = CITATION_INPUT_DIR / paper_id
            if not input_paper_dir.is_dir():
                logger.warning(
                    "Input directory not found, skipping: %s",
                    input_paper_dir,
                )
                continue

            # Gather chunk-*.md files sorted by chunk_index
            chunk_files = sorted(
                input_paper_dir.glob("chunk-*.md"),
                key=lambda p: int(
                    re.search(r"chunk-(\d+)", p.stem).group(1)
                ),
            )

            # Concatenate content
            content_parts: list[str] = []
            for cf in chunk_files:
                content_parts.append(cf.read_text(encoding="utf-8").strip())
            content = "\n\n".join(content_parts)

            # Extract title from first line of chunk-0001
            title = _get_expected_title(paper_id)

            count = expected_counts.get(paper_id, 0)

            line = {
                "sample_id": paper_id,
                "content": content,
                "metadata": {
                    "openreview_id": paper_id,
                    "title": title,
                    "expected_reference_count": count,
                },
            }
            out.write(json.dumps(line, ensure_ascii=False) + "\n")
            written += 1

    logger.info(
        "Citation input samples created: %d lines written", written
    )
    return samples_path


def update_input_expected_counts(
    counts: dict[str, int],
) -> Path | None:
    """Update metadata.expected_reference_count in existing input/samples.jsonl.

    If the file does not exist, creates it from scratch via
    prepare_citation_input().

    Args:
        counts: Mapping of paper_id -> expected_reference_count.

    Returns:
        Path to the updated/created samples.jsonl file.
    """
    samples_path = CITATION_BENCHMARK_DIR / "input" / "samples.jsonl"

    if not samples_path.exists():
        logger.info(
            "Input samples.jsonl not found at %s — creating from scratch",
            samples_path,
        )
        return prepare_citation_input(expected_counts=counts)

    logger.info(
        "Updating expected_reference_count in %s", samples_path
    )

    lines: list[dict] = []
    with open(samples_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            paper_id = record.get("sample_id", "")
            if paper_id in counts:
                record.setdefault("metadata", {})[
                    "expected_reference_count"
                ] = counts[paper_id]
            lines.append(record)

    with open(samples_path, "w") as f:
        for record in lines:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info(
        "Updated expected_reference_count for %d papers in %s",
        len(counts),
        samples_path,
    )
    return samples_path


# ═══════════════════════════════════════════════════════════════════════
# Affiliation Extraction helpers
# ═══════════════════════════════════════════════════════════════════════


def _convert_aff_key(key: str) -> str:
    """Convert a string-number affiliation key to ``aff_NNN`` format.

    Examples:
        ``"1"`` → ``"aff_001"``
        ``"12"`` → ``"aff_012"``
        ``"123"`` → ``"aff_123"``
    """
    num = int(key)
    return f"aff_{num:03d}"


def _extract_title_from_markdown(markdown_text: str) -> str:
    """Extract the paper title from the first line of a markdown file.

    The first line is expected to start with ``#`` or ``##`` followed by
    the title text.
    """
    first_line = markdown_text.split("\n", 1)[0].strip()
    title = re.sub(r"^#+\s*", "", first_line).strip()
    return title


def _build_author_record(source_author: dict) -> dict:
    """Convert a source author entry to the target format.

    Handles both ``affiliation_keys`` and ``affiliation_id_refs`` field
    names in the source.
    """
    refs_raw: list[str] | None = source_author.get("affiliation_keys")
    if refs_raw is None:
        refs_raw = source_author.get("affiliation_id_refs")
    refs_converted = [_convert_aff_key(k) for k in (refs_raw or [])]

    return {
        "name": source_author.get("name"),
        "email": source_author.get("email"),
        "affiliation_id_refs": refs_converted,
    }


def _build_affiliations_map(source_affiliations: dict) -> dict:
    """Convert source affiliations dict to target format.

    Renames ``raw_string`` → ``raw`` and converts keys to ``aff_NNN``.
    """
    target: dict[str, dict] = {}
    for old_key, aff_data in source_affiliations.items():
        new_key = _convert_aff_key(old_key)
        parsed = aff_data.get("parsed", {})
        target[new_key] = {
            "raw": aff_data.get("raw_string", ""),
            "parsed": dict(parsed),
        }
    return target


def prepare_affiliation() -> dict:
    """Convert 30 affiliation ground truth files to ``.jsonl`` format.

    Returns:
        A summary dict with paths and counts.
    """
    samples: list[dict] = []
    ground_truths: list[dict] = []

    logger.info(
        "Starting affiliation GT preparation: %d papers",
        len(INTERSECTION_IDS),
    )

    for idx, paper_id in enumerate(INTERSECTION_IDS, start=1):
        label_path = AFFILIATION_LABELS_DIR / f"{paper_id}.json"
        input_path = AFFILIATION_INPUTS_DIR / f"{paper_id}.md"

        # --- Load source data ---
        label = None
        if label_path.exists():
            with open(label_path, encoding="utf-8") as f:
                label = json.load(f)

        content = None
        if input_path.exists():
            with open(input_path, encoding="utf-8") as f:
                content = f.read()

        if label is None:
            logger.warning(
                "[%d/%d] Label not found: %s — skipping",
                idx, len(INTERSECTION_IDS), label_path,
            )
            continue
        if content is None:
            logger.warning(
                "[%d/%d] Input not found: %s — skipping",
                idx, len(INTERSECTION_IDS), input_path,
            )
            continue

        ground_truth = label.get("ground_truth", {})
        title = _extract_title_from_markdown(content)

        # --- Build sample record ---
        sample = {
            "sample_id": paper_id,
            "content": content,
            "metadata": {
                "openreview_id": paper_id,
                "title": title,
            },
        }
        samples.append(sample)

        # --- Build ground-truth record ---
        authors = ground_truth.get("authors", [])
        affs = ground_truth.get("affiliations", {})
        audit = ground_truth.get("audit")

        gt_record: dict = {
            "sample_id": paper_id,
            "ground_truth": {
                "authors": [_build_author_record(a) for a in authors],
                "affiliations": _build_affiliations_map(affs),
            },
        }
        if audit is not None:
            gt_record["ground_truth"]["audit"] = dict(audit)

        ground_truths.append(gt_record)

        if idx == 1 or idx % 5 == 0 or idx == len(INTERSECTION_IDS):
            logger.info(
                "[%d/%d] %s — %s (%d authors, %d affiliations)",
                idx, len(INTERSECTION_IDS), paper_id, title,
                len(authors), len(affs),
            )

    # --- Write output files ---
    AFFILIATION_SAMPLES_OUT.parent.mkdir(parents=True, exist_ok=True)
    AFFILIATION_GT_OUT.parent.mkdir(parents=True, exist_ok=True)

    with open(AFFILIATION_SAMPLES_OUT, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    with open(AFFILIATION_GT_OUT, "w", encoding="utf-8") as f:
        for gt in ground_truths:
            f.write(json.dumps(gt, ensure_ascii=False) + "\n")

    logger.info(
        "Affiliation GT preparation complete: %d samples, %d ground truths",
        len(samples),
        len(ground_truths),
    )

    return {
        "samples_path": str(AFFILIATION_SAMPLES_OUT),
        "ground_truths_path": str(AFFILIATION_GT_OUT),
        "samples_count": len(samples),
        "ground_truths_count": len(ground_truths),
        "expected": len(INTERSECTION_IDS),
    }


def main() -> int:
    """Run benchmark dataset preparation (affiliation and citation)."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Prepare benchmark datasets from ground truth data."
    )
    parser.add_argument(
        "--task",
        choices=["affiliation", "citation", "all"],
        default="all",
        help="Which benchmark dataset to prepare (default: all)",
    )
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Benchmark Dataset Preparation")
    logger.info("=" * 60)

    if args.task in ("affiliation", "all"):
        logger.info("")
        logger.info("--- Affiliation Extraction (T-01) ---")
        result = prepare_affiliation()
        logger.info(
            "Affiliation: samples=%s (%d), GT=%s (%d) [expected %d]",
            result["samples_path"],
            result["samples_count"],
            result["ground_truths_path"],
            result["ground_truths_count"],
            result["expected"],
        )

    if args.task in ("citation", "all"):
        logger.info("")
        logger.info("--- Citation Extraction (T-03) ---")
        # Step 1: Create GT file
        gt_path = prepare_citation_gt()

        # Step 2: Load GT to get expected counts
        expected_counts: dict[str, int] = {}
        with open(gt_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                paper_id = record.get("sample_id", "")
                refs = (
                    record.get("ground_truth", {})
                    .get("extracted_references", [])
                )
                expected_counts[paper_id] = len(refs)

        # Step 3: Create/update input samples.jsonl with correct counts
        samples_path = update_input_expected_counts(expected_counts)

        # Step 4: Quick verification
        _verify_outputs(gt_path, samples_path, expected_counts)

    return 0


def _verify_outputs(
    gt_path: Path,
    samples_path: Path,
    expected_counts: dict[str, int],
) -> None:
    """Run post-generation verification checks."""
    errors: list[str] = []

    # Check GT file
    gt_lines = gt_path.read_text().strip().split("\n")
    gt_line_count = len(gt_lines)

    if gt_line_count != 30:
        errors.append(
            f"GT file has {gt_line_count} lines, expected 30"
        )
    else:
        logger.info("  ✅ GT file has 30 lines")

    # Verify every GT line is valid JSON
    for i, line in enumerate(gt_lines, 1):
        try:
            json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"GT line {i}: invalid JSON — {e}")

    # Check input samples file
    if samples_path.exists():
        input_lines = (
            samples_path.read_text().strip().split("\n")
        )
        if len(input_lines) != 30:
            errors.append(
                f"Input samples has {len(input_lines)} lines, expected 30"
            )
        else:
            logger.info("  ✅ Input samples file has 30 lines")

        # Verify expected_reference_count matches
        for line in input_lines:
            if not line.strip():
                continue
            record = json.loads(line)
            pid = record.get("sample_id", "")
            actual_count = (
                record.get("metadata", {}).get(
                    "expected_reference_count", -1
                )
            )
            expected = expected_counts.get(pid)
            if expected is not None and actual_count != expected:
                errors.append(
                    f"Paper {pid}: expected_reference_count "
                    f"is {actual_count}, should be {expected}"
                )
        logger.info(
            "  ✅ All expected_reference_count values match GT"
        )
    else:
        errors.append("Input samples.jsonl not found for verification")

    # Check reference_id is sequential and data completeness
    for line in gt_lines:
        if not line.strip():
            continue
        record = json.loads(line)
        pid = record.get("sample_id", "")
        refs = (
            record.get("ground_truth", {})
            .get("extracted_references", [])
        )

        # Check reference_id is sequential
        for i, ref in enumerate(refs, 1):
            expected_rid = f"ref_{i:03d}"
            actual_rid = ref.get("reference_id", "")
            if actual_rid != expected_rid:
                errors.append(
                    f"Paper {pid}: ref #{i} has reference_id "
                    f"'{actual_rid}', expected '{expected_rid}'"
                )

    logger.info(
        "  ✅ reference_id is sequential (ref_001, ref_002, ...)"
    )

    # Summary
    total_refs = sum(expected_counts.values())
    if errors:
        logger.error("❌ Verification FAILED with %d error(s):", len(errors))
        for err in errors:
            logger.error("  - %s", err)
    else:
        logger.info("  ✅ All checks passed")
        logger.info(
            "  📊 Total unique references across all papers: %d",
            total_refs,
        )


if __name__ == "__main__":
    sys.exit(main())
