#!/usr/bin/env python3
"""Ad-hoc integrity validation for ARXIV_CATEGORY_MAP."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_arxiv_category_map() -> object:
    repo_root = Path(__file__).resolve().parents[2]
    constants_path = (
        repo_root
        / "src"
        / "skg_pipeline"
        / "modules"
        / "stage2_secondary"
        / "arxiv_enrichment"
        / "constants.py"
    )
    spec = importlib.util.spec_from_file_location("arxiv_enrichment_constants", constants_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load constants module from: {constants_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, "ARXIV_CATEGORY_MAP", None)


def main() -> int:
    failures: list[str] = []
    category_map = _load_arxiv_category_map()

    if not isinstance(category_map, dict):
        failures.append("ARXIV_CATEGORY_MAP must be a dict.")
    else:
        if len(category_map) < 155:
            failures.append(f"Map size too small: {len(category_map)} < 155.")

        keys = list(category_map.keys())
        values = list(category_map.values())

        if len(set(keys)) != len(keys):
            failures.append("Duplicate keys detected.")

        empty_keys = [k for k in keys if not isinstance(k, str) or not k.strip()]
        if empty_keys:
            failures.append(f"Found empty/invalid keys: {len(empty_keys)}.")

        empty_values = [v for v in values if not isinstance(v, str) or not v.strip()]
        if empty_values:
            failures.append(f"Found empty/invalid values: {len(empty_values)}.")

        expected_samples = {
            "cs.AI": "Artificial Intelligence",
            "math.AG": "Algebraic Geometry",
            "stat.ML": "Machine Learning",
            "physics.optics": "Optics",
            "q-fin.CP": "Computational Finance",
            "hep-th": "High Energy Physics - Theory",
            "astro-ph.CO": "Cosmology and Nongalactic Astrophysics",
        }
        for key, expected_value in expected_samples.items():
            actual_value = category_map.get(key)
            if actual_value != expected_value:
                failures.append(
                    f"Sample mismatch for {key}: expected '{expected_value}', got '{actual_value}'."
                )

    if failures:
        print("FAIL: ARXIV_CATEGORY_MAP integrity validation failed.")
        for item in failures:
            print(f"- {item}")
        return 1

    print("PASS: ARXIV_CATEGORY_MAP integrity validation passed.")
    print(f"- Total categories: {len(category_map)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
