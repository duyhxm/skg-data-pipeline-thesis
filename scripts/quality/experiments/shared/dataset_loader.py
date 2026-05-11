"""
Purpose: Shared dataset loading helpers for quality experiment runners.
Lifecycle: PERMANENT
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    """Load deterministic JSONL records for experiment datasets."""

    dataset_path = Path(path)
    records: list[dict[str, Any]] = []

    for raw_line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(
                f"Expected JSON object lines in dataset, found {type(payload)!r}."
            )
        records.append(payload)

    return records
