"""Unit tests for the rdf_converter module registry entries.

Verifies (per T-01 of the rdf_converter task list):
  1. ModuleEnum.RDF_CONVERTER has the correct value
  2. The factory returns an RdfConverterWorkflow instance with proper wiring
  3. MODULE_BLOCK_MAP entry is an empty list (filesystem artifact — no data-plane blocks)
"""

import pytest
from unittest.mock import MagicMock

from skg_pipeline.app.orchestrators.module_registry import (
    MODULE_BLOCK_MAP,
    MODULE_REGISTRY,
    _create_rdf_converter_workflow,
)
from skg_pipeline.contracts.models.enums import ModuleEnum


class TestRdfConverterRegistry:
    """Verify the rdf_converter module registry entry."""

    def test_enum_value(self) -> None:
        """ModuleEnum.RDF_CONVERTER must match the expected identifier."""
        assert ModuleEnum.RDF_CONVERTER.value == "rdf_converter"

    def test_module_is_registered(self) -> None:
        """RDF_CONVERTER must be present in MODULE_REGISTRY."""
        assert ModuleEnum.RDF_CONVERTER in MODULE_REGISTRY

    def test_factory_is_function(self) -> None:
        """The registry entry must be the lazy factory (not a lambda)."""
        assert (
            MODULE_REGISTRY[ModuleEnum.RDF_CONVERTER]
            is _create_rdf_converter_workflow
        )

    def test_factory_returns_workflow_instance(self) -> None:
        """Calling the factory must return an RdfConverterWorkflow instance."""
        ctx = MagicMock()
        ctx.runtime_config = MagicMock()
        ctx.paper_repo = MagicMock()

        from skg_pipeline.app.workflows.stage6_graph_export.rdf_converter_flow import (
            RdfConverterWorkflow,
        )

        workflow = _create_rdf_converter_workflow(ctx)
        assert isinstance(workflow, RdfConverterWorkflow)
        assert workflow.runtime_config is ctx.runtime_config
        assert workflow.paper_repo is ctx.paper_repo

    def test_module_block_map_contains_audit_fields(self) -> None:
        """rdf_converter writes audit timestamps alongside control-plane writes."""
        assert ModuleEnum.RDF_CONVERTER in MODULE_BLOCK_MAP
        assert "audit.last_updated_at" in MODULE_BLOCK_MAP[ModuleEnum.RDF_CONVERTER]
        assert "audit.last_updated_by_run_id" in MODULE_BLOCK_MAP[ModuleEnum.RDF_CONVERTER]

    def test_module_block_map_entry_is_list(self) -> None:
        """MODULE_BLOCK_MAP entry must be a list."""
        assert isinstance(MODULE_BLOCK_MAP[ModuleEnum.RDF_CONVERTER], list)
