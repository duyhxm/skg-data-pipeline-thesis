from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from skg_pipeline.modules.stage1_primary.openreview_collection.config_manager import (
    ConfigurationError,
    OpenReviewConfigManager,
)

PROJECT_ROOT = Path(__file__).resolve().parents[6]
VENUE_PROFILE_PATH = (
    PROJECT_ROOT / "config" / "venues" / "neurips" / "venue_profile.yaml"
)
FIELD_MAPPINGS_DIR = PROJECT_ROOT / "config" / "field_mappings"


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML object payload at {path}")
    return payload


@pytest.fixture
def dummy_runtime_config() -> Any:
    """Build a lightweight runtime-config stub from real YAML config files."""
    venue_profile_payload = _load_yaml(VENUE_PROFILE_PATH)

    field_mappings: dict[str, dict[str, Any]] = {}
    for mapping_file in sorted(FIELD_MAPPINGS_DIR.glob("neurips_*.yaml")):
        field_mappings[mapping_file.stem] = _load_yaml(mapping_file)

    venue_profile = SimpleNamespace(
        api_by_year=venue_profile_payload["api_by_year"],
        venue_ids_by_year_track=venue_profile_payload["venue_ids_by_year_track"],
        defaults=venue_profile_payload.get("defaults", {}),
    )

    return SimpleNamespace(
        venues={"neurips": venue_profile},
        field_mappings=field_mappings,
    )


class TestOpenReviewConfigManager:
    def test_resolve_config_target_track(self, dummy_runtime_config: Any) -> None:
        manager = OpenReviewConfigManager(dummy_runtime_config)
        source_request = {"venue": "neurips", "year": 2022, "track": "conference"}

        resolved = manager.resolve_config(source_request)

        assert resolved.api_version == "v1"
        assert resolved.mapping_profile == "neurips_2022"
        assert "title" in resolved.mapping_rules
        assert resolved.target_venue_ids == ["NeurIPS.cc/2022/Conference"]

    def test_resolve_config_target_track_list(self, dummy_runtime_config: Any) -> None:
        manager = OpenReviewConfigManager(dummy_runtime_config)
        source_request = {
            "venue": "neurips",
            "year": 2021,
            "track": "datasets_and_benchmarks",
        }

        resolved = manager.resolve_config(source_request)

        assert resolved.target_venue_ids == [
            "NeurIPS.cc/2021/Track/Datasets_and_Benchmarks/Round1",
            "NeurIPS.cc/2021/Track/Datasets_and_Benchmarks/Round2",
        ]

    def test_resolve_config_default_all_tracks(self, dummy_runtime_config: Any) -> None:
        manager = OpenReviewConfigManager(dummy_runtime_config)
        # track omitted
        source_request = {"venue": "neurips", "year": 2022}

        resolved = manager.resolve_config(source_request)

        assert resolved.target_venue_ids == [
            "NeurIPS.cc/2022/Conference",
            "NeurIPS.cc/2022/Track/Datasets_and_Benchmarks",
        ]

    def test_resolve_config_all_tracks_explicit(
        self, dummy_runtime_config: Any
    ) -> None:
        manager = OpenReviewConfigManager(dummy_runtime_config)
        source_request = {"venue": "neurips", "year": 2022, "track": "all"}

        resolved = manager.resolve_config(source_request)

        assert resolved.target_venue_ids == [
            "NeurIPS.cc/2022/Conference",
            "NeurIPS.cc/2022/Track/Datasets_and_Benchmarks",
        ]

    def test_resolve_config_missing_venue(self, dummy_runtime_config: Any) -> None:
        manager = OpenReviewConfigManager(dummy_runtime_config)
        source_request = {"year": 2022, "track": "conference"}

        with pytest.raises(ConfigurationError, match="Missing 'venue'"):
            manager.resolve_config(source_request)

    def test_resolve_config_unknown_venue(self, dummy_runtime_config: Any) -> None:
        manager = OpenReviewConfigManager(dummy_runtime_config)
        source_request = {
            "venue": "icml_fake",
            "year": 2022,
            "track": "conference",
        }

        with pytest.raises(ConfigurationError, match="not found in configuration"):
            manager.resolve_config(source_request)

    def test_resolve_config_missing_year(self, dummy_runtime_config: Any) -> None:
        manager = OpenReviewConfigManager(dummy_runtime_config)
        source_request = {"venue": "neurips", "track": "conference"}

        with pytest.raises(ConfigurationError, match="Missing 'year'"):
            manager.resolve_config(source_request)

    def test_resolve_config_unknown_year(self, dummy_runtime_config: Any) -> None:
        manager = OpenReviewConfigManager(dummy_runtime_config)
        source_request = {"venue": "neurips", "year": 2099, "track": "conference"}

        with pytest.raises(ConfigurationError, match="not configured for venue"):
            manager.resolve_config(source_request)

    def test_resolve_config_unknown_track(self, dummy_runtime_config: Any) -> None:
        manager = OpenReviewConfigManager(dummy_runtime_config)
        source_request = {"venue": "neurips", "year": 2022, "track": "unknown"}

        with pytest.raises(ConfigurationError, match="Track 'unknown' not found"):
            manager.resolve_config(source_request)

    def test_resolve_config_missing_mapping_rules(
        self, dummy_runtime_config: Any
    ) -> None:
        dummy_runtime_config.field_mappings.pop("neurips_2022", None)
        manager = OpenReviewConfigManager(dummy_runtime_config)
        source_request = {"venue": "neurips", "year": 2022}

        with pytest.raises(ConfigurationError, match="not found in field_mappings"):
            manager.resolve_config(source_request)

    def test_resolve_config_includes_venue_type(
        self, dummy_runtime_config: Any
    ) -> None:
        manager = OpenReviewConfigManager(dummy_runtime_config)
        source_request = {"venue": "neurips", "year": 2022, "track": "conference"}

        resolved = manager.resolve_config(source_request)

        assert resolved.venue_type == "conference"

    def test_resolve_config_venue_type_fallback_to_other(
        self, dummy_runtime_config: Any
    ) -> None:
        # Remove defaults to test fallback
        dummy_runtime_config.venues["neurips"].defaults = {}
        manager = OpenReviewConfigManager(dummy_runtime_config)
        source_request = {"venue": "neurips", "year": 2022, "track": "conference"}

        resolved = manager.resolve_config(source_request)

        assert resolved.venue_type == "other"
