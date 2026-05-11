"""Facade coordinating HITL export/import routines."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.tools.hitl.exporter import HITLExporter
from skg_pipeline.tools.hitl.importer import HITLImporter
from skg_pipeline.tools.hitl.workspace import (
    ensure_export_run_directory,
    ensure_import_run_directory,
    normalize_file_format,
    resolve_export_path,
    resolve_import_path,
    resolve_run_paths,
)


class HITLEngine:
    """Coordinate HITL exporter/importer calls."""

    def __init__(
        self,
        paper_repo: PaperRepository,
        *,
        runtime_config: RuntimeConfig,
    ) -> None:
        self.paper_repo = paper_repo
        self.runtime_config = runtime_config
        self._exporter = HITLExporter(paper_repo)
        self._importer = HITLImporter(paper_repo)

    def run_export(
        self,
        *,
        profile: str,
        run_id: str | None,
        out: str | Path | None,
        file_format: str,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """Run export flow and return export summary."""
        normalized_format = normalize_file_format(file_format)
        workspace_root, dataset_key = self._resolve_profile(profile)
        run_paths = resolve_run_paths(
            workspace_root=workspace_root,
            dataset_key=dataset_key,
            run_id=run_id,
        )
        ensure_export_run_directory(run_paths)
        ensure_import_run_directory(run_paths)
        canonical_export_path = run_paths.default_export_path(normalized_format)
        canonical_import_path = run_paths.default_import_path(normalized_format)
        exported_count = self._exporter.export_to_file(
            canonical_export_path,
            file_format=normalized_format,
            job_id=job_id,
            run_paths=run_paths,
        )
        total_count = self.paper_repo.count_documents({})
        shutil.copy2(canonical_export_path, canonical_import_path)
        if out is not None:
            override_output_path = resolve_export_path(
                run_paths,
                out_override=out,
                file_format=normalized_format,
            )
            override_output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(canonical_export_path, override_output_path)
        return {
            "exported_count": int(exported_count),
            "total_count": int(total_count),
            "file_format": normalized_format,
            "export_path": str(canonical_export_path),
            "review_path": str(canonical_import_path),
            "run_id": run_paths.run_id,
        }

    def run_import(
        self,
        *,
        profile: str,
        reviewer: str,
        run_id: str | None,
        input_path: str | Path | None,
        file_format: str,
    ) -> dict[str, Any]:
        """Run import flow and return summary counters."""
        normalized_format = normalize_file_format(file_format)
        workspace_root, dataset_key = self._resolve_profile(profile)
        run_paths = resolve_run_paths(
            workspace_root=workspace_root,
            dataset_key=dataset_key,
            run_id=run_id,
        )
        ensure_import_run_directory(run_paths)
        resolved_input_path = resolve_import_path(
            run_paths,
            in_override=input_path,
            file_format=normalized_format,
        )
        if input_path is not None and resolved_input_path.parent != run_paths.import_run_dir:
            logging.getLogger(__name__).warning(
                "HITL import input is outside canonical imports run folder: %s (expected parent: %s)",
                resolved_input_path,
                run_paths.import_run_dir,
            )
        return self._importer.import_from_file(
            resolved_input_path,
            reviewer=reviewer,
            file_format=normalized_format,
            run_paths=run_paths,
        )

    def _resolve_profile(self, profile: str) -> tuple[str, str]:
        profile_name = str(profile).strip().lower()
        if not profile_name:
            raise ValueError("HITL profile must be non-empty.")

        profile_config = self.runtime_config.hitl.profiles.get(profile_name)
        if profile_config is None:
            available = ", ".join(sorted(self.runtime_config.hitl.profiles))
            raise ValueError(
                f"Unknown HITL profile '{profile_name}'. Available profiles: {available or '<none>'}."
            )
        return profile_config.workspace_root, profile_config.dataset_key

