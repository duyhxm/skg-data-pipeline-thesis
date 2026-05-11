"""Shared experiment dataset primitives."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ExperimentSample:
    """Single experiment sample loaded from jsonl."""

    sample_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExperimentDataset:
    """In-memory dataset container for experiment runs."""

    task_name: str
    source_path: Path
    samples: tuple[ExperimentSample, ...]

    @classmethod
    def from_directory(cls, directory: str | Path, *, task_name: str) -> "ExperimentDataset":
        """Load samples from `<directory>/samples.jsonl`."""
        base_dir = Path(directory)
        samples_file = base_dir / "samples.jsonl"
        if not samples_file.exists():
            raise FileNotFoundError(f"Missing dataset file: {samples_file}")

        samples: list[ExperimentSample] = []
        seen_ids: set[str] = set()

        with samples_file.open("r", encoding="utf-8") as handle:
            for index, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at line {index} in {samples_file}"
                    ) from exc

                sample_id = str(payload.get("sample_id", "")).strip()
                content = payload.get("content")
                if not sample_id:
                    raise ValueError(
                        f"Missing non-empty sample_id at line {index} in {samples_file}"
                    )
                if sample_id in seen_ids:
                    raise ValueError(f"Duplicate sample_id '{sample_id}' in {samples_file}")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(
                        f"Missing non-empty content at line {index} in {samples_file}"
                    )

                metadata = payload.get("metadata")
                if metadata is None:
                    metadata = {}
                if not isinstance(metadata, dict):
                    raise ValueError(f"metadata must be an object at line {index} in {samples_file}")

                allowed_keys = {"sample_id", "content", "metadata"}
                unexpected_keys = sorted(set(payload.keys()) - allowed_keys)
                if unexpected_keys:
                    raise ValueError(
                        f"Unexpected keys {unexpected_keys} at line {index} in {samples_file}"
                    )

                samples.append(
                    ExperimentSample(
                        sample_id=sample_id,
                        content=content,
                        metadata=dict(metadata),
                    )
                )
                seen_ids.add(sample_id)

        return cls(task_name=task_name, source_path=base_dir, samples=tuple(samples))
