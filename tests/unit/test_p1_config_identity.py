"""
Packet P1: Config Identity Updates — Unit Tests

Verifies:
- Config loads with official dataset name
- Splits and selection modes are correct
- No old_scans* splits in digital-born profile
"""

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def benchmark_config_path() -> Path:
    """Load the official benchmark config."""
    return Path(__file__).parent.parent.parent / "config/runtime/experiments/benchmark_config.yaml"


@pytest.fixture
def config_dict(benchmark_config_path: Path) -> dict:
    """Parse YAML config."""
    with open(benchmark_config_path) as f:
        return yaml.safe_load(f)


class TestP1ConfigIdentity:
    """Test P1: Config identity updates."""

    def test_official_dataset_name(self, config_dict: dict):
        """Verify dataset.name = 'allenai/olmOCR-bench'"""
        assert config_dict["dataset"]["name"] == "allenai/olmOCR-bench"

    def test_config_name_present(self, config_dict: dict):
        """Verify config_name field exists."""
        assert "config_name" in config_dict["dataset"]
        assert config_dict["dataset"]["config_name"] == "olmocr-bench"

    def test_id_field_is_pdf(self, config_dict: dict):
        """Verify id_field changed from 'id' to 'pdf'."""
        assert config_dict["dataset"]["id_field"] == "pdf"

    def test_local_debug_splits_official(self, config_dict: dict):
        """Verify local_debug uses 5 official digital-born splits."""
        local_debug_tier = config_dict["dataset"]["tiers"]["local_debug"]
        expected_splits = {
            "arxiv_math",
            "headers_footers",
            "long_tiny_text",
            "multi_column",
            "table_tests"
        }
        assert set(local_debug_tier["splits"]) == expected_splits
        assert local_debug_tier["max_files"] == 5

    def test_vps_full_splits_official(self, config_dict: dict):
        """Verify vps_full uses same 5 official digital-born splits."""
        vps_full_tier = config_dict["dataset"]["tiers"]["vps_full"]
        expected_splits = {
            "arxiv_math",
            "headers_footers",
            "long_tiny_text",
            "multi_column",
            "table_tests"
        }
        assert set(vps_full_tier["splits"]) == expected_splits
        assert vps_full_tier["max_files"] == 100

    def test_digital_born_excludes_old_scans(self, config_dict: dict):
        """Verify old_scans* splits are NOT in any tier."""
        for tier_name, tier_config in config_dict["dataset"]["tiers"].items():
            splits = tier_config.get("splits", [])
            assert "old_scans" not in splits, f"{tier_name} contains old_scans"
            assert "old_scans_math" not in splits, f"{tier_name} contains old_scans_math"

    def test_selection_mode_present(self, config_dict: dict):
        """Verify selection_mode field added to both tiers."""
        for tier_name in ["local_debug", "vps_full"]:
            tier_config = config_dict["dataset"]["tiers"][tier_name]
            assert "selection_mode" in tier_config
            assert tier_config["selection_mode"] == "digital_born_only"

    def test_bench_data_dir_present(self, config_dict: dict):
        """Verify bench_data_dir added (for harness input)."""
        for tier_name in ["local_debug", "vps_full"]:
            tier_config = config_dict["dataset"]["tiers"][tier_name]
            assert "bench_data_dir" in tier_config
            assert "bench_data" in tier_config["bench_data_dir"]

    def test_local_debug_profile_dry_run_true(self, config_dict: dict):
        """Verify local_debug profile has dry_run=true."""
        local_debug_profile = config_dict["profiles"]["local_debug"]
        assert "dry_run" in local_debug_profile
        assert local_debug_profile["dry_run"] is True
        assert local_debug_profile["max_files"] == 5

    def test_vps_full_profile_dry_run_false(self, config_dict: dict):
        """Verify vps_full profile has dry_run=false (official run)."""
        vps_full_profile = config_dict["profiles"]["vps_full"]
        assert "dry_run" in vps_full_profile
        assert vps_full_profile["dry_run"] is False
        assert vps_full_profile["max_files"] == 100

    def test_benchmark_section_present(self, config_dict: dict):
        """Verify new 'benchmark' section with harness config."""
        assert "benchmark" in config_dict
        benchmark_config = config_dict["benchmark"]
        
        assert "harness_mode" in benchmark_config
        assert benchmark_config["harness_mode"] == "strict"
        
        assert "output_format" in benchmark_config
        assert benchmark_config["output_format"] == "json"
        
        assert "confidence_level" in benchmark_config
        assert benchmark_config["confidence_level"] == 0.95

    def test_yaml_syntax_valid(self, benchmark_config_path: Path):
        """Verify YAML file is syntactically valid."""
        try:
            with open(benchmark_config_path) as f:
                yaml.safe_load(f)
        except yaml.YAMLError as e:
            pytest.fail(f"YAML syntax error: {e}")

    def test_all_tiers_have_required_fields(self, config_dict: dict):
        """Verify all tiers have required fields."""
        required_fields = {
            "splits", "max_files", "cache_dir", "pdf_dir",
            "bench_data_dir", "selection_mode"
        }
        
        for tier_name, tier_config in config_dict["dataset"]["tiers"].items():
            for field in required_fields:
                assert field in tier_config, f"Tier {tier_name} missing {field}"
                assert field in tier_config, f"Tier {tier_name} missing {field}"
                assert field in tier_config, f"Tier {tier_name} missing {field}"
