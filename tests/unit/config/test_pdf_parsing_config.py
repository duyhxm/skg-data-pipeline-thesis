"""Validation tests for PdfParsingStageConfig accelerator fields."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from skg_pipeline.config.models import PdfParsingStageConfig


def test_default_accelerator_is_cpu_with_no_threads() -> None:
    config = PdfParsingStageConfig()

    assert config.accelerator_device == "cpu"
    assert config.accelerator_num_threads is None


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps", "auto"])
def test_accelerator_device_accepts_supported_values(device: str) -> None:
    config = PdfParsingStageConfig(accelerator_device=device)
    assert config.accelerator_device == device


def test_accelerator_device_rejects_unknown_value() -> None:
    with pytest.raises(ValidationError):
        PdfParsingStageConfig(accelerator_device="tpu")


def test_accelerator_device_rejects_uppercase_value() -> None:
    """Pydantic Literal is strict; YAML defaults must be lowercase."""
    with pytest.raises(ValidationError):
        PdfParsingStageConfig(accelerator_device="CUDA")


def test_accelerator_num_threads_rejects_zero_or_negative() -> None:
    with pytest.raises(ValidationError):
        PdfParsingStageConfig(accelerator_num_threads=0)
    with pytest.raises(ValidationError):
        PdfParsingStageConfig(accelerator_num_threads=-2)


def test_accelerator_num_threads_accepts_positive_int() -> None:
    config = PdfParsingStageConfig(accelerator_num_threads=4)
    assert config.accelerator_num_threads == 4


def test_process_cuda_device_ids_requires_process_pool_and_cuda() -> None:
    base = {
        "docling_concurrency_mode": "process_pool_safe",
        "accelerator_device": "cuda",
        "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
        "process_cuda_device_ids": [0, 1],
    }
    cfg = PdfParsingStageConfig.model_validate(base)
    assert cfg.process_cuda_device_ids == [0, 1]

    with pytest.raises(ValidationError, match="process_cuda_device_ids"):
        PdfParsingStageConfig.model_validate(
            {
                **base,
                "docling_concurrency_mode": "serial_safe",
            }
        )

    with pytest.raises(ValidationError, match="process_cuda_device_ids"):
        PdfParsingStageConfig.model_validate(
            {
                **base,
                "accelerator_device": "cpu",
            }
        )


def test_process_cuda_device_ids_rejects_negative_id() -> None:
    with pytest.raises(ValidationError):
        PdfParsingStageConfig.model_validate(
            {
                "docling_concurrency_mode": "process_pool_safe",
                "accelerator_device": "cuda",
                "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
                "process_cuda_device_ids": [0, -1],
            }
        )


def test_process_cuda_device_ids_empty_becomes_none() -> None:
    cfg = PdfParsingStageConfig.model_validate(
        {
            "docling_concurrency_mode": "process_pool_safe",
            "accelerator_device": "cuda",
            "storage_path_template": "{database_name}/{primary_source}/{paper_id}",
            "process_cuda_device_ids": [],
        }
    )
    assert cfg.process_cuda_device_ids is None
