from __future__ import annotations

import json

import pytest

from skg_pipeline.research.experiments.core.dataset import ExperimentDataset


def test_from_directory_loads_samples_jsonl(tmp_path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    samples_path = dataset_dir / "samples.jsonl"
    samples_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "sample_id": "paper-001",
                        "content": "# sample markdown",
                        "metadata": {"split": "dev"},
                    }
                ),
                json.dumps(
                    {
                        "sample_id": "paper-002",
                        "content": "content-2",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    dataset = ExperimentDataset.from_directory(dataset_dir, task_name="affiliation-extraction")

    assert dataset.task_name == "affiliation-extraction"
    assert len(dataset.samples) == 2
    assert dataset.samples[0].sample_id == "paper-001"
    assert dataset.samples[0].metadata == {"split": "dev"}
    assert dataset.samples[1].metadata == {}


def test_from_directory_rejects_duplicate_sample_id(tmp_path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    samples_path = dataset_dir / "samples.jsonl"
    samples_path.write_text(
        "\n".join(
            [
                json.dumps({"sample_id": "dup", "content": "a"}),
                json.dumps({"sample_id": "dup", "content": "b"}),
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate sample_id"):
        ExperimentDataset.from_directory(dataset_dir, task_name="task")


def test_from_directory_rejects_unexpected_keys(tmp_path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    samples_path = dataset_dir / "samples.jsonl"
    samples_path.write_text(
        json.dumps(
            {
                "sample_id": "paper-001",
                "content": "# sample markdown",
                "ground_truth": {"answer": "A"},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unexpected keys"):
        ExperimentDataset.from_directory(dataset_dir, task_name="task")
