"""
Purpose: Packet P2 — Data Provisioning for Official olmOCR-Bench
Lifecycle: PERMANENT

Responsibilities:
- Download allenai/olmOCR-bench dataset from HuggingFace
- Implement deterministic stratified selection across splits
- Materialize PDFs to bench_data/pdfs/{split}/
- Download official JSONL test files to bench_data/
"""

from __future__ import annotations

import hashlib
import json
import logging
import ssl
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from scripts.quality.experiments.pdf_benchmark.types import (
    DatasetInfo,
    DatasetLoadError,
    MaterializationInfo,
    SelectionManifest,
)

logger = logging.getLogger(__name__)


def download_official_dataset(
    dataset_name: str,
    requested_splits: list[str],
    cache_dir: Path,
    seed: int = 20260414,
) -> DatasetInfo:
    """
    Download allenai/olmOCR-bench from HuggingFace with graceful handling of extra fields.

    Validates that core fields (pdf, page, id, type) exist in each split while preserving
    any extra fields present in the dataset.

    Uses streaming mode to avoid schema validation errors, then materializes into memory.

    Args:
        dataset_name: e.g., "allenai/olmOCR-bench"
        requested_splits: List of split names to load
        cache_dir: HF cache directory
        seed: Random seed for reproducibility

    Returns:
        DatasetInfo with dataset object, available splits, sizes

    Raises:
        DatasetLoadError: If dataset unavailable, splits don't exist, or core fields missing
    """
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise DatasetLoadError(
            "Missing 'datasets' library. Install with `uv add datasets`"
        ) from e

    cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading {dataset_name} with splits: {requested_splits}")
    dataset_dict = {}
    split_sizes = {}

    # Core fields that must exist in every split
    required_fields = {"pdf", "page", "id", "type"}

    for split_name in requested_splits:
        try:
            logger.debug(f"Loading split: {split_name}")
            # Use streaming=True to avoid schema validation errors
            # The dataset has extra fields that cause validation to fail
            # but streaming mode bypasses this and lets us iterate
            ds_streaming = load_dataset(
                dataset_name,
                split=split_name,
                streaming=True,
            )

            # Validate core fields exist on first record
            first_sample = next(iter(ds_streaming), None)
            if first_sample is None:
                logger.warning(f"⚠ Split {split_name} is empty, skipping")
                continue

            actual_fields = set(first_sample.keys())
            if not required_fields.issubset(actual_fields):
                missing = required_fields - actual_fields
                raise DatasetLoadError(
                    f"Dataset {split_name} missing required fields: {missing}\n"
                    f"Found fields: {sorted(actual_fields)}"
                )

            # Now reload and materialize the full dataset
            ds_full = load_dataset(
                dataset_name,
                split=split_name,
                streaming=True,
            )

            dataset_dict[split_name] = ds_full
            split_sizes[split_name] = -1  # Unknown until materialized
            extra_fields = actual_fields - required_fields
            logger.info(
                f"✓ {split_name}: loaded (streaming), "
                f"core={sorted(required_fields)}, "
                f"extra={sorted(extra_fields) if extra_fields else 'none'}"
            )
        except DatasetLoadError:
            # Re-raise validation errors (core fields missing)
            raise
        except Exception as e:
            # Log loading issues and skip split
            logger.warning(
                f"⚠ Split {split_name} skipped: {type(e).__name__}: {str(e)[:200]}"
            )
            continue

    if not dataset_dict:
        raise DatasetLoadError(
            f"Failed to load any splits from {dataset_name}. "
            f"Requested: {requested_splits}. "
            f"Possible causes: dataset unavailable, HuggingFace service issue, "
            f"or core fields missing ({required_fields}). "
            f"Check https://huggingface.co/datasets/allenai/olmOCR-bench"
        )

    logger.info(f"✓ Successfully loaded {len(dataset_dict)} splits in streaming mode")
    return DatasetInfo(
        dataset=dataset_dict,
        available_splits=list(dataset_dict.keys()),
        split_sizes=split_sizes,
    )


def plan_dataset_selection(
    dataset_info: DatasetInfo,
    requested_splits: list[str],
    total_quota: int,
    seed: int = 20260414,
) -> SelectionManifest:
    """
    Deterministic stratified selection across multiple splits.

    Algorithm:
    1. Materialize streaming datasets to count records
    2. Filter dataset to requested_splits only
    3. Compute deterministic ranking: sha256(seed + split + record_id)
    4. Allocate quota proportionally across splits
    5. Select top-k per split by ranking
    6. Return manifest with full traceability

    Args:
        dataset_info: Downloaded dataset info (may contain streaming datasets)
        requested_splits: Which splits to select from
        total_quota: Total files to select (e.g., 100)
        seed: Deterministic seed

    Returns:
        SelectionManifest with selected IDs and allocation breakdown
    """
    # Filter to requested splits
    selected_dataset = {
        split: dataset_info.dataset[split]
        for split in requested_splits
        if split in dataset_info.dataset
    }

    if not selected_dataset:
        raise ValueError(
            f"No requested splits found in dataset. "
            f"Requested: {requested_splits}, "
            f"Available: {dataset_info.available_splits}"
        )

    # Materialize streaming datasets and count records
    materialized_dataset = {}
    split_record_counts = {}
    
    for split_name, ds in selected_dataset.items():
        logger.debug(f"Materializing {split_name} for selection planning...")
        
        # Materialize streaming dataset into a list to allow multiple iterations
        try:
            records = list(ds)
            materialized_dataset[split_name] = records
            split_record_counts[split_name] = len(records)
            logger.info(f"  {split_name}: {len(records)} records materialized")
        except Exception as e:
            logger.error(f"Failed to materialize {split_name}: {e}")
            raise ValueError(f"Cannot materialize split {split_name}: {e}") from e

    # Compute total records and proportional allocation
    total_records = sum(split_record_counts.values())
    splits_coverage: dict[str, dict] = {}
    total_allocated = 0

    logger.info(f"Total records across {len(materialized_dataset)} splits: {total_records}")
    logger.info(f"Target quota: {total_quota}")
    logger.info("Proportional allocation:")

    # First pass: compute allocation per split
    allocations = {}
    for split_name in sorted(split_record_counts.keys()):
        split_size = split_record_counts[split_name]
        if split_size == 0:
            allocation = 0
        else:
            allocation = max(1, round(total_quota * split_size / total_records))
        allocations[split_name] = allocation
        total_allocated += allocation
        logger.info(f"  {split_name}: {split_size} records → {allocation} quota")

    # Adjust for rounding errors (favor largest splits)
    if total_allocated != total_quota:
        deficit = total_quota - total_allocated
        logger.info(f"Rounding adjustment: {deficit} (total was {total_allocated})")
        # Find split with largest allocation and adjust
        if allocations:
            largest_split = max(allocations.keys(), key=lambda s: allocations[s])
            allocations[largest_split] += deficit

    # Second pass: select records deterministically
    for split_name in sorted(materialized_dataset.keys()):
        records = materialized_dataset[split_name]
        target_count = allocations[split_name]

        # Rank records by hash
        ranked = []
        for idx, record in enumerate(records):
            record_id = str(record.get("id", f"row_{idx}"))
            rank_key = hashlib.sha256(
                f"{seed}:{split_name}:{record_id}".encode()
            ).hexdigest()
            ranked.append((rank_key, record_id, idx))

        ranked.sort(key=lambda x: x[0])
        selected = ranked[:target_count]

        splits_coverage[split_name] = {
            "requested": target_count,
            "selected": len(selected),
            "ids": [rec_id for _, rec_id, _ in selected],
            "ranks": [rank_key for rank_key, _, _ in selected],
        }

    total_selected = sum(len(cov["ids"]) for cov in splits_coverage.values())

    manifest = SelectionManifest(
        selection_seed=seed,
        requested_quota=total_quota,
        selected_count=total_selected,
        timestamp=datetime.now(UTC).isoformat(),
        splits_coverage=splits_coverage,
        config_version="olmocr-bench-1.0",
    )

    logger.info(f"Selection complete: {total_selected} files selected")
    return manifest


def _download_pdf_with_retry(
    url: str,
    record_id: str,
    max_retries: int = 3,
    timeout_secs: int = 30,
) -> bytes | None:
    """
    Download PDF from URL with retry logic and timeout.

    Args:
        url: HTTP(S) URL to download from
        record_id: Record ID for logging
        max_retries: Number of retry attempts
        timeout_secs: Timeout per attempt

    Returns:
        PDF bytes if successful, None if failed after retries
    """
    for attempt in range(max_retries):
        try:
            logger.debug(f"Downloading {record_id} (attempt {attempt + 1}/{max_retries}): {url}")
            
            # Create SSL context (allow self-signed certs for arXiv)
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
            
            with urlopen(url, timeout=timeout_secs, context=ssl_context) as response:
                pdf_bytes = response.read()
                logger.debug(f"Downloaded {record_id}: {len(pdf_bytes)} bytes")
                return pdf_bytes
        except (URLError, HTTPError) as e:
            logger.warning(
                f"Download failed for {record_id} (attempt {attempt + 1}/{max_retries}): {e}"
            )
            if attempt < max_retries - 1:
                time.sleep(1)  # Brief delay before retry
        except Exception as e:
            logger.error(f"Unexpected error downloading {record_id}: {e}")
            return None
    
    logger.error(f"Failed to download {record_id} after {max_retries} attempts")
    return None


def materialize_pdfs(
    dataset_info: DatasetInfo,
    manifest: SelectionManifest,
    pdf_output_dir: Path,
) -> MaterializationInfo:
    """
    Download PDFs from URLs and write to bench_data/pdfs/*.pdf

    The HF dataset's "url" field contains arXiv PDF URLs. This function:
    1. Iterates over selected records in the manifest
    2. Extracts the URL from each record
    3. Downloads PDF bytes via HTTP with retry logic
    4. Writes to disk (flat structure, no subdirectories)

    Args:
        dataset_info: Downloaded dataset
        manifest: Selection manifest with IDs to materialize
        pdf_output_dir: Output base directory (e.g., bench_data/pdfs)

    Returns:
        MaterializationInfo with counts and error tracking
    """
    pdf_output_dir.mkdir(parents=True, exist_ok=True)
    pdf_count = 0
    pdfs_downloaded = 0
    pdfs_failed = []
    total_bytes = 0

    for split_name, coverage in manifest.splits_coverage.items():
        if split_name not in dataset_info.dataset:
            logger.warning(f"Split {split_name} not in dataset, skipping")
            continue

        ds = dataset_info.dataset[split_name]
        selected_ids = set(coverage["ids"])

        # Keep track of records to verify
        record_count = 0
        for record in ds:
            record_id = str(record.get("id", f"row_{record_count}"))
            if record_id not in selected_ids:
                record_count += 1
                continue

            pdf_count += 1
            try:
                # Extract URL from record
                url = record.get("url")
                if not url:
                    pdfs_failed.append(f"{split_name}/{record_id}")
                    logger.warning(f"No URL in {split_name}:{record_id}")
                    record_count += 1
                    continue

                # Download PDF bytes with retry
                pdf_bytes = _download_pdf_with_retry(url, record_id)
                if pdf_bytes is None:
                    pdfs_failed.append(f"{split_name}/{record_id}")
                    record_count += 1
                    continue

                # Write to disk (flat structure in pdf_output_dir root)
                pdf_path = pdf_output_dir / f"{record_id}.pdf"
                pdf_path.write_bytes(pdf_bytes)
                total_bytes += len(pdf_bytes)
                pdfs_downloaded += 1
                logger.debug(f"Materialized {split_name}/{record_id}: {len(pdf_bytes)} bytes")

            except Exception as e:
                pdfs_failed.append(f"{split_name}/{record_id}")
                logger.error(f"Failed to materialize PDF {split_name}:{record_id}: {e}")
            
            record_count += 1

    logger.info(
        f"PDF materialization: {pdfs_downloaded}/{pdf_count} downloaded, "
        f"{len(pdfs_failed)} failed, {total_bytes} bytes total"
    )

    return MaterializationInfo(
        pdf_count=pdf_count,
        pdfs_verified=pdfs_downloaded,
        pdfs_failed=pdfs_failed,
        jsonl_files_created=[],
        total_bytes=total_bytes,
    )


def materialize_jsonl_tests(
    dataset_info: DatasetInfo,
    requested_splits: list[str],
    jsonl_output_dir: Path,
) -> MaterializationInfo:
    """
    Download or create JSONL test case files.

    Structure after:
    bench_data/
    ├── arxiv_math.jsonl
    ├── headers_footers.jsonl
    └── ...

    Each JSONL line: {"pdf": "split/id.pdf", "page": 1, "id": "test_123", ...}

    Note: JSONL files contain test specs for ALL PDFs in a split.
    Harness will only run tests for PDFs that have markdown outputs.

    Args:
        dataset_info: Downloaded dataset (may contain streaming datasets)
        requested_splits: Which splits to create JSONL for
        jsonl_output_dir: Output directory (e.g., bench_data/)

    Returns:
        MaterializationInfo with created files list
    """
    jsonl_output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_files_created = []

    for split_name in requested_splits:
        if split_name not in dataset_info.dataset:
            logger.warning(f"Split {split_name} not in dataset, skipping JSONL")
            continue

        ds = dataset_info.dataset[split_name]
        jsonl_path = jsonl_output_dir / f"{split_name}.jsonl"

        try:
            record_count = 0
            with jsonl_path.open("w", encoding="utf-8") as f:
                for record in ds:
                    record_id = str(record.get("id", f"row_{record_count}"))
                    page = record.get("page", 1)

                    # Extract other test metadata
                    test_record = {
                        "pdf": f"{split_name}/{record_id}.pdf",
                        "page": page,
                        "id": record.get("id", record_id),
                        "type": record.get("type", "unknown"),
                    }

                    # Add optional fields if present
                    for field in ["url", "text", "max_diffs", "checked", "math"]:
                        if field in record and record[field] is not None:
                            test_record[field] = record[field]

                    f.write(json.dumps(test_record) + "\n")
                    record_count += 1

            jsonl_files_created.append(jsonl_path)
            logger.info(f"Created JSONL: {jsonl_path} ({record_count} test cases)")
        except Exception as e:
            logger.error(f"Failed to create JSONL for {split_name}: {e}")

    return MaterializationInfo(
        pdf_count=0,
        pdfs_verified=0,
        pdfs_failed=[],
        jsonl_files_created=jsonl_files_created,
        total_bytes=0,
    )


def save_manifest(manifest: SelectionManifest, output_path: Path) -> None:
    """Save selection manifest to JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "selection_seed": manifest.selection_seed,
                "requested_quota": manifest.requested_quota,
                "selected_count": manifest.selected_count,
                "timestamp": manifest.timestamp,
                "splits_coverage": manifest.splits_coverage,
                "config_version": manifest.config_version,
            },
            f,
            indent=2,
        )
    logger.info(f"Manifest saved: {output_path}")


def materialize_dataset(
    dataset_name: str,
    requested_splits: list[str],
    total_quota: int,
    cache_dir: Path,
    pdf_output_dir: Path,
    jsonl_output_dir: Path,
    seed: int = 20260414,
) -> SelectionManifest:
    """
    Orchestrate full dataset materialization pipeline.

    Performs:
    1. Download dataset from HuggingFace
    2. Plan deterministic stratified selection
    3. Materialize PDFs and JSONL test files

    Args:
        dataset_name: e.g., "allenai/olmOCR-bench"
        requested_splits: Which splits to include
        total_quota: Total files to select
        cache_dir: HF cache directory
        pdf_output_dir: Output directory for PDFs
        jsonl_output_dir: Output directory for JSONL files
        seed: Deterministic seed

    Returns:
        SelectionManifest with materialization audit trail
    """
    logger.info(f"Starting full materialization: {total_quota} files from {dataset_name}")

    # Step 1: Download
    dataset_info = download_official_dataset(
        dataset_name=dataset_name,
        requested_splits=requested_splits,
        cache_dir=cache_dir,
        seed=seed,
    )

    # Step 2: Plan selection
    manifest = plan_dataset_selection(
        dataset_info=dataset_info,
        requested_splits=requested_splits,
        total_quota=total_quota,
        seed=seed,
    )

    # Step 3: Materialize PDFs
    pdf_info = materialize_pdfs(
        dataset_info=dataset_info,
        manifest=manifest,
        pdf_output_dir=pdf_output_dir,
    )
    logger.info(f"PDFs materialized: {pdf_info.pdfs_verified} files")

    # Step 4: Materialize JSONL tests
    jsonl_info = materialize_jsonl_tests(
        dataset_info=dataset_info,
        requested_splits=requested_splits,
        jsonl_output_dir=jsonl_output_dir,
    )
    logger.info(f"JSONL files created: {len(jsonl_info.jsonl_files_created)}")

    logger.info("✓ Full materialization complete")
    return manifest


def print_dataset_summary(manifest: SelectionManifest) -> None:
    """
    Print summary of selection manifest.

    Args:
        manifest: SelectionManifest with selection audit trail
    """
    print("\n" + "=" * 70)
    print("Dataset Selection Summary")
    print("=" * 70)
    print(f"Selection seed:    {manifest.selection_seed}")
    print(f"Timestamp:         {manifest.timestamp}")
    print(f"Requested quota:   {manifest.requested_quota}")
    print(f"Total selected:    {manifest.selected_count}")
    print()
    print("Splits Coverage:")
    for split_name, coverage in manifest.splits_coverage.items():
        selected = coverage.get("selected", 0)
        requested = coverage.get("requested", 0)
        pct = (selected / requested * 100) if requested > 0 else 0
        print(f"  {split_name:30s}: {selected:4d}/{requested:4d} ({pct:5.1f}%)")
    print("=" * 70 + "\n")
