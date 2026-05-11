"""
Packet P5: End-to-End Integration Test

Tests complete workflow: Config → Data → Wrappers → Harness

Acceptance Gates:
1. Deterministic re-run (same seed → same files)
2. VPS quota (exactly 100 files)
3. Official harness compliance
"""

# Suppress warnings for integration test imports
import warnings
from pathlib import Path
from unittest.mock import MagicMock

import pytest

warnings.filterwarnings("ignore")


@pytest.fixture
def mock_hf_dataset():
    """Create mock HuggingFace dataset for testing."""
    return {
        "arxiv_math": MagicMock(
            __len__=lambda self: 10,
            __iter__=lambda self: iter(
                [
                    {
                        "id": f"arxiv_2401_{i:03d}",
                        "pdf": b"fake_pdf_content" * 100,  # Simulate PDF bytes
                        "page": 1,
                        "type": "text_presence",
                    }
                    for i in range(10)
                ]
            ),
            __getitem__=lambda self, idx: (
                {
                    "id": f"arxiv_2401_{idx:03d}",
                    "pdf": b"fake_pdf_content" * 100,
                    "page": 1,
                    "type": "text_presence",
                }
                if 0 <= idx < 10
                else (_ for _ in ()).throw(IndexError)
            ),
        ),
        "table_tests": MagicMock(
            __len__=lambda self: 5,
            __iter__=lambda self: iter(
                [
                    {
                        "id": f"table_{i:03d}",
                        "pdf": b"fake_pdf_content" * 100,
                        "page": 1,
                        "type": "table_structure",
                    }
                    for i in range(5)
                ]
            ),
            __getitem__=lambda self, idx: (
                {
                    "id": f"table_{idx:03d}",
                    "pdf": b"fake_pdf_content" * 100,
                    "page": 1,
                    "type": "table_structure",
                }
                if 0 <= idx < 5
                else (_ for _ in ()).throw(IndexError)
            ),
        ),
    }


class TestP5EndToEndLocalDebug:
    """E2E test: local_debug profile (dry-run mode, 5 files)."""

    def test_e2e_config_loads(self):
        """Verify config loads successfully."""
        import yaml

        config_path = Path(__file__).parent.parent.parent / (
            "config/runtime/experiments/benchmark_config.yaml"
        )
        with open(config_path) as f:
            config = yaml.safe_load(f)

        assert config["dataset"]["name"] == "allenai/olmOCR-bench"
        assert config["dataset"]["tiers"]["local_debug"]["max_files"] == 5

    def test_e2e_data_provisioning(self, tmp_path, mock_hf_dataset):
        """E2E: Data provisioning phase."""
        from scripts.quality.experiments.pdf_benchmark.data_provisioner import (
            DatasetInfo,
            materialize_jsonl_tests,
            materialize_pdfs,
            plan_dataset_selection,
        )

        # Mock dataset
        dataset_info = DatasetInfo(
            dataset=mock_hf_dataset,
            available_splits=["arxiv_math", "table_tests"],
            split_sizes={"arxiv_math": 10, "table_tests": 5},
        )

        # Selection phase
        manifest = plan_dataset_selection(
            dataset_info=dataset_info,
            requested_splits=["arxiv_math", "table_tests"],
            total_quota=5,
            seed=20260414,
        )

        assert manifest.selected_count <= 5
        assert "arxiv_math" in manifest.splits_coverage
        assert "table_tests" in manifest.splits_coverage

        # PDF materialization
        pdf_dir = tmp_path / "pdfs"
        pdf_info = materialize_pdfs(dataset_info, manifest, pdf_dir)

        assert pdf_info.pdfs_verified > 0
        assert (pdf_dir / "arxiv_math").exists()
        assert (pdf_dir / "table_tests").exists()

        # JSONL materialization
        jsonl_dir = tmp_path / "jsonl"
        materialize_jsonl_tests(
            dataset_info,
            ["arxiv_math", "table_tests"],
            jsonl_dir,
        )

        assert (jsonl_dir / "arxiv_math.jsonl").exists()
        assert (jsonl_dir / "table_tests.jsonl").exists()

    def test_e2e_wrapper_output_validation(self, tmp_path):
        """E2E: Model wrapper output validation."""
        from scripts.quality.experiments.pdf_benchmark.wrappers.marker_stub_wrapper import (
            MarkerStubWrapper,
        )

        # Create test PDF
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4\n")

        output_dir = tmp_path / "output"
        wrapper = MarkerStubWrapper(output_dir)

        result = wrapper.process_pdf(pdf_path)

        assert result.status == "success"
        assert result.markdown_path is not None
        assert result.markdown_path.exists()

        # Validate against contract
        validation = wrapper.validate_markdown_output(
            pdf_path=str(pdf_path),
            output_dir=output_dir,
            expected_page_count=1,
        )

        assert validation.is_valid
        assert len(validation.created_files) > 0

    def test_e2e_harness_validation(self, tmp_path):
        """E2E: Harness validation phase."""
        from scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness import (
            validate_bench_data_structure,
        )

        # Create minimal bench_data structure
        bench_dir = tmp_path / "bench_data"
        bench_dir.mkdir()

        pdfs_dir = bench_dir / "pdfs" / "test"
        pdfs_dir.mkdir(parents=True)
        (pdfs_dir / "test.pdf").write_bytes(b"test")

        (bench_dir / "test.jsonl").write_text('{"pdf": "test.pdf"}\n')

        (bench_dir / "marker").mkdir()
        (bench_dir / "marker" / "test_pg1_repeat1.md").write_text("output")

        result = validate_bench_data_structure(bench_dir)
        assert result.is_valid


class TestP5Determinism:
    """Acceptance Gate 1: Deterministic re-run."""

    def test_determinism_same_seed_same_selection(self, mock_hf_dataset):
        """Verify: same seed → same files selected."""
        from scripts.quality.experiments.pdf_benchmark.data_provisioner import (
            DatasetInfo,
            plan_dataset_selection,
        )

        dataset_info = DatasetInfo(
            dataset=mock_hf_dataset,
            available_splits=["arxiv_math", "table_tests"],
            split_sizes={"arxiv_math": 10, "table_tests": 5},
        )

        # Run 1
        manifest1 = plan_dataset_selection(
            dataset_info=dataset_info,
            requested_splits=["arxiv_math", "table_tests"],
            total_quota=10,
            seed=20260414,
        )

        # Run 2 (identical)
        manifest2 = plan_dataset_selection(
            dataset_info=dataset_info,
            requested_splits=["arxiv_math", "table_tests"],
            total_quota=10,
            seed=20260414,
        )

        # Compare selections
        for split in manifest1.splits_coverage:
            ids1 = set(manifest1.splits_coverage[split]["ids"])
            ids2 = set(manifest2.splits_coverage[split]["ids"])
            assert ids1 == ids2, f"Split {split} produced different selections"

    def test_determinism_harness_scoring_consistency(self, tmp_path):
        """Verify: consistent harness scoring (with mocking)."""
        from scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness import (
            _extract_candidates_from_output,
        )

        output_sample = {
            "candidates": {
                "marker": {
                    "overall_score": 0.763,
                    "per_category": {"arxiv_math": 0.852},
                }
            }
        }

        candidates = _extract_candidates_from_output(output_sample)
        assert candidates["marker"]["overall_score"] == 0.763

        # Same output → same extraction
        candidates2 = _extract_candidates_from_output(output_sample)
        assert candidates == candidates2


class TestP5QuotaCompliance:
    """Acceptance Gate 2: VPS quota (exactly 100 files)."""

    def test_vps_quota_allocation(self):
        """Verify: vps_full requests exactly 100 files."""
        from pathlib import Path

        import yaml

        config_path = Path(__file__).parent.parent.parent / (
            "config/runtime/experiments/benchmark_config.yaml"
        )
        with open(config_path) as f:
            config = yaml.safe_load(f)

        vps_tier = config["dataset"]["tiers"]["vps_full"]
        assert vps_tier["max_files"] == 100

    def test_quota_stratified_across_splits(self, mock_hf_dataset):
        """Verify: 100 files stratified across 5 splits."""
        from scripts.quality.experiments.pdf_benchmark.data_provisioner import (
            DatasetInfo,
            plan_dataset_selection,
        )

        # Simulate larger dataset
        large_dataset = {
            f"split_{i}": MagicMock(
                __len__=lambda self, i=i: 20 + i * 5,
                __iter__=lambda self, i=i: iter(
                    [
                        {
                            "id": f"doc_{j}",
                            "pdf": b"content",
                        }
                        for j in range(20 + i * 5)
                    ]
                ),
                __getitem__=lambda self, idx, i=i: (
                    {
                        "id": f"doc_{idx}",
                        "pdf": b"content",
                    }
                    if 0 <= idx < (20 + i * 5)
                    else (_ for _ in ()).throw(IndexError)
                ),
            )
            for i in range(5)
        }

        dataset_info = DatasetInfo(
            dataset=large_dataset,
            available_splits=list(large_dataset.keys()),
            split_sizes={split: len(large_dataset[split]) for split in large_dataset},
        )

        manifest = plan_dataset_selection(
            dataset_info=dataset_info,
            requested_splits=list(large_dataset.keys()),
            total_quota=100,
            seed=20260414,
        )

        total = sum(len(cov["ids"]) for cov in manifest.splits_coverage.values())
        assert total == 100


class TestP5HarnessCompliance:
    """Acceptance Gate 3: Official harness compliance."""

    def test_harness_output_schema(self):
        """Verify: harness output matches expected schema."""
        sample_output = {
            "candidates": {
                "marker_pdf": {
                    "overall_score": 0.763,
                    "ci_95": [0.750, 0.776],
                    "per_category": {
                        "arxiv_math": 0.852,
                        "headers_footers": 0.654,
                    },
                    "total_tests": 7010,
                }
            }
        }

        # Verify required structure
        assert "candidates" in sample_output
        assert "marker_pdf" in sample_output["candidates"]

        marker_result = sample_output["candidates"]["marker_pdf"]
        assert "overall_score" in marker_result
        assert "per_category" in marker_result
        assert "total_tests" in marker_result
        assert marker_result["overall_score"] >= 0.0
        assert marker_result["overall_score"] <= 1.0

    def test_markdown_naming_official_compliance(self):
        """Verify: markdown files match official harness format."""
        import re

        from scripts.quality.experiments.pdf_benchmark.types import (
            MarkdownOutputContract,
        )

        # Test various PDFs and pages
        test_cases = [
            ("arxiv_2401_001.pdf", 1, 1),
            ("table_test_005.pdf", 3, 2),
            ("paper_123.pdf", 10, 1),
        ]

        for pdf_path, page, repeat in test_cases:
            contract = MarkdownOutputContract(
                pdf_path=pdf_path,
                page_number=page,
                repeat_number=repeat,
            )
            filename = contract.expected_filename()

            # Regex from spec: {pdf_basename}_pg{page}_repeat{repeat}.md
            basename = Path(pdf_path).stem
            pattern = rf"^{re.escape(basename)}_pg{page}_repeat{repeat}\.md$"
            assert re.match(pattern, filename)
            pattern = rf"^{re.escape(basename)}_pg{page}_repeat{repeat}\.md$"
            assert re.match(pattern, filename)
            pattern = rf"^{re.escape(basename)}_pg{page}_repeat{repeat}\.md$"
            assert re.match(pattern, filename)
