"""Smoke tests for citation_extraction registry wiring."""
from unittest.mock import MagicMock

from skg_pipeline.app.orchestrators.module_dag import MODULE_STAGE_MAP
from skg_pipeline.app.orchestrators.module_registry import (
    MODULE_BLOCK_MAP,
    MODULE_REGISTRY,
    _create_citation_extraction_workflow,
)
from skg_pipeline.contracts.models.enums import ModuleEnum


def test_citation_extraction_in_module_registry():
    """Verify citation_extraction is registered in MODULE_REGISTRY."""
    assert ModuleEnum.CITATION_EXTRACTION in MODULE_REGISTRY
    assert callable(MODULE_REGISTRY[ModuleEnum.CITATION_EXTRACTION])


def test_citation_extraction_in_module_block_map():
    """Verify citation_extraction has correct block ownership."""
    blocks = MODULE_BLOCK_MAP[ModuleEnum.CITATION_EXTRACTION]
    assert "citations.bibliography" in blocks
    assert "citations.raw_references" in blocks
    assert "audit.last_updated_at" in blocks
    assert "audit.last_updated_by_run_id" in blocks


def test_citation_extraction_in_module_stage_map():
    """Verify citation_extraction maps to Stage5."""
    assert MODULE_STAGE_MAP[ModuleEnum.CITATION_EXTRACTION] == "Stage5"


def test_factory_raises_when_llm_missing():
    """Verify factory raises RuntimeError when LLM is None."""
    ctx = MagicMock()
    ctx.llm = None
    try:
        _create_citation_extraction_workflow(ctx)
        assert False, "Expected RuntimeError"
    except RuntimeError as exc:
        assert "LLM adapter" in str(exc)


def test_factory_creates_workflow_with_valid_ctx():
    """Verify factory instantiates workflow with valid context (incl. storage)."""
    ctx = MagicMock()
    ctx.llm = MagicMock()
    ctx.runtime_config = MagicMock()
    ctx.paper_repo = MagicMock()
    ctx.raw_repo = MagicMock()

    workflow = _create_citation_extraction_workflow(ctx)
    assert workflow is not None
    assert workflow.runtime_config is ctx.runtime_config
    assert workflow.paper_repo is ctx.paper_repo
    assert workflow.raw_repo is ctx.raw_repo
    assert workflow.llm is ctx.llm
    # Storage is resolved from runtime_config and injected
    assert workflow.storage is not None


def test_factory_resolves_storage_from_config():
    """Verify storage adapter is resolved from runtime_config and injected."""
    ctx = MagicMock()
    ctx.llm = MagicMock()
    ctx.runtime_config = MagicMock()
    ctx.runtime_config.storage.backend = "local"
    ctx.runtime_config.storage.local.root_dir = "/tmp/test_skg_storage"
    ctx.paper_repo = MagicMock()
    ctx.raw_repo = MagicMock()

    workflow = _create_citation_extraction_workflow(ctx)
    assert workflow.storage is not None
