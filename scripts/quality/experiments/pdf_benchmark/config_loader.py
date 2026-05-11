"""
Purpose: Load and validate runtime benchmark configuration.
Lifecycle: PERMANENT
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import yaml

from .types import BenchmarkProfile, RuntimeConfig

logger = logging.getLogger(__name__)

REQUIRED_TOP_LEVEL_KEYS = ("execution", "dataset", "profiles")
REQUIRED_PROFILE_NAMES = ("local_debug", "vps_full")
REQUIRED_EXECUTION_STRATEGY = "sequential"


class ConfigValidationError(ValueError):
    """Raised when benchmark configuration violates contract constraints."""


def _ensure_mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ConfigValidationError(f"Expected mapping for '{field_name}'.")
    return value


def _validate_top_level_keys(raw_config: Mapping[str, object]) -> None:
    missing = [key for key in REQUIRED_TOP_LEVEL_KEYS if key not in raw_config]
    if missing:
        raise ConfigValidationError(
            f"Missing required top-level config keys: {', '.join(missing)}"
        )


def _validate_profiles(profiles: Mapping[str, object]) -> None:
    missing = [name for name in REQUIRED_PROFILE_NAMES if name not in profiles]
    if missing:
        raise ConfigValidationError(
            f"Missing required benchmark profiles: {', '.join(missing)}"
        )


def load_raw_config(config_path: Path) -> Mapping[str, object]:
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if loaded is None:
        raise ConfigValidationError("Configuration file is empty.")
    if not isinstance(loaded, dict):
        raise ConfigValidationError("Configuration root must be a mapping.")

    _validate_top_level_keys(loaded)
    profiles = _ensure_mapping(loaded["profiles"], "profiles")
    _validate_profiles(profiles)

    execution = _ensure_mapping(loaded["execution"], "execution")
    strategy = execution.get("strategy")
    if strategy != REQUIRED_EXECUTION_STRATEGY:
        raise ConfigValidationError(
            "execution.strategy must be 'sequential' for scaffold packet A."
        )

    return loaded


def _build_profiles(raw_profiles: Mapping[str, object]) -> dict[str, BenchmarkProfile]:
    profiles: dict[str, BenchmarkProfile] = {}
    for profile_name, profile_value in raw_profiles.items():
        profile_map = _ensure_mapping(profile_value, f"profiles.{profile_name}")
        device = profile_map.get("device")
        max_files = profile_map.get("max_files")

        if not isinstance(device, str) or not device:
            raise ConfigValidationError(
                f"profiles.{profile_name}.device must be a string."
            )
        if not isinstance(max_files, int) or max_files <= 0:
            raise ConfigValidationError(
                f"profiles.{profile_name}.max_files must be a positive integer."
            )

        profiles[profile_name] = BenchmarkProfile(
            name=profile_name,
            device=device,
            max_files=max_files,
        )

    return profiles


def load_runtime_config(config_path: Path, profile_name: str) -> RuntimeConfig:
    """
    Load runtime configuration from YAML.
    
    Validates:
    - All required directories exist in config
    - selection_mode is one of: digital_born_only, official_full
    - dataset_name follows format: org/name (e.g., allenai/olmOCR-bench)
    
    Args:
        config_path: Path to benchmark_config.yaml
        profile_name: Profile name (e.g., local_debug, vps_full)
    
    Returns:
        RuntimeConfig with all fields including bench_data_dir + selection_mode
    
    Raises:
        ConfigValidationError: If validation fails
    """
    raw_config = load_raw_config(config_path)
    profiles = _build_profiles(_ensure_mapping(raw_config["profiles"], "profiles"))

    if profile_name not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise ConfigValidationError(
            f"Unknown profile '{profile_name}'. Available profiles: {available}"
        )

    dataset = _ensure_mapping(raw_config["dataset"], "dataset")
    dataset_name = dataset.get("name")
    if not isinstance(dataset_name, str) or not dataset_name:
        raise ConfigValidationError("dataset.name must be a non-empty string.")
    
    # Validate dataset_name format (must be org/name)
    if "/" not in dataset_name:
        raise ConfigValidationError(
            f"Invalid dataset.name format: {dataset_name}. "
            f"Expected format: org/name (e.g., allenai/olmOCR-bench)"
        )
    
    # Extract and validate selection_mode
    selection_mode = dataset.get("selection_mode", "official_full")
    if not isinstance(selection_mode, str):
        raise ConfigValidationError(
            f"dataset.selection_mode must be a string, got {type(selection_mode).__name__}"
        )
    if selection_mode not in ["digital_born_only", "official_full"]:
        raise ConfigValidationError(
            f"Invalid dataset.selection_mode: {selection_mode}. "
            f"Must be one of: digital_born_only, official_full"
        )

    tiers = _ensure_mapping(dataset.get("tiers"), "dataset.tiers")
    tier = _ensure_mapping(tiers.get(profile_name), f"dataset.tiers.{profile_name}")

    # Extract splits list from tier
    splits_value = tier.get("splits")
    if not isinstance(splits_value, list) or not splits_value:
        raise ConfigValidationError(
            f"dataset.tiers.{profile_name}.splits must be a non-empty list of split names."
        )
    dataset_splits = [str(s) for s in splits_value]

    cache_dir = tier.get("cache_dir")
    pdf_dir = tier.get("pdf_dir")
    markdown_dir = tier.get("markdown_dir")

    for value, key in (
        (cache_dir, "cache_dir"),
        (pdf_dir, "pdf_dir"),
        (markdown_dir, "markdown_dir"),
    ):
        if not isinstance(value, str) or not value:
            raise ConfigValidationError(
                f"dataset.tiers.{profile_name}.{key} must be a non-empty string."
            )
    
    # Compute bench_data_dir (explicit field or fallback to pdf_dir parent)
    bench_data_dir_value = tier.get("bench_data_dir")
    is_explicit_bench_dir = (
        bench_data_dir_value
        and isinstance(bench_data_dir_value, str)
        and bench_data_dir_value != "."
    )
    if is_explicit_bench_dir:
        bench_data_dir = Path(bench_data_dir_value)
    else:
        # Fallback: use parent of pdf_dir
        bench_data_dir = Path(pdf_dir).parent

    logger.info(
        f"Config loaded: dataset={dataset_name}, profile={profile_name}, "
        f"selection_mode={selection_mode}, bench_data_dir={bench_data_dir}"
    )

    return RuntimeConfig(
        config_path=config_path,
        execution_strategy=REQUIRED_EXECUTION_STRATEGY,
        dataset_name=dataset_name,
        dataset_splits=dataset_splits,
        dataset_cache_dir=Path(cache_dir),
        dataset_pdf_dir=Path(pdf_dir),
        dataset_markdown_dir=Path(markdown_dir),
        dataset_bench_data_dir=bench_data_dir,
        dataset_selection_mode=selection_mode,
        profiles=profiles,
        selected_profile=profiles[profile_name],
    )
