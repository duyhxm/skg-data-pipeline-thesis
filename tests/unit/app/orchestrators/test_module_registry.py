import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.app.orchestrators.module_dag import MODULE_STAGE_MAP, STAGE_TARGET_STATE_MAP
from skg_pipeline.app.orchestrators.module_registry import (
    MODULE_BLOCK_MAP,
    MODULE_REGISTRY,
)
from skg_pipeline.contracts.models.enums import ModuleEnum, PaperStateEnum


def test_quality_gate_module_block_ownership() -> None:
    assert MODULE_BLOCK_MAP[ModuleEnum.QUALITY_GATE] == [
        "governance.qc_issues",
        "governance.qc_checked_at",
        "dedup_key",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ]


def test_affiliation_extraction_module_is_wired_to_stage5_and_target_state() -> None:
    assert ModuleEnum.AFFILIATION_EXTRACTION in MODULE_REGISTRY
    assert MODULE_STAGE_MAP[ModuleEnum.AFFILIATION_EXTRACTION] == "Stage5"
    assert STAGE_TARGET_STATE_MAP["Stage5"] == PaperStateEnum.SEMANTICS_EXTRACTED


def test_affiliation_matching_module_is_wired_to_stage5_and_target_state() -> None:
    assert ModuleEnum.AFFILIATION_MATCHING in MODULE_REGISTRY
    assert MODULE_STAGE_MAP[ModuleEnum.AFFILIATION_MATCHING] == "Stage5"
    assert STAGE_TARGET_STATE_MAP["Stage5"] == PaperStateEnum.SEMANTICS_EXTRACTED


def test_affiliation_extraction_module_block_ownership() -> None:
    assert MODULE_BLOCK_MAP[ModuleEnum.AFFILIATION_EXTRACTION] == [
        "affiliations.extraction_audit",
        "affiliations.extracted_affiliations",
        "affiliations.extracted_authors",
        "affiliations.extraction_completed_at",
        "affiliations.extraction_model",
        "affiliations.raw_references.affiliation_extraction",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ]


def test_affiliation_matching_module_block_ownership() -> None:
    assert MODULE_BLOCK_MAP[ModuleEnum.AFFILIATION_MATCHING] == [
        "affiliations.author_affiliation_links",
        "audit.last_updated_at",
        "audit.last_updated_by_run_id",
    ]


def test_affiliation_extraction_factory_builds_workflow_with_local_storage() -> None:
    mock_runtime_config = SimpleNamespace(
        storage=SimpleNamespace(
            backend="local",
            local=SimpleNamespace(root_dir="/tmp/skg-local-storage"),
        )
    )
    mock_ctx = SimpleNamespace(
        runtime_config=mock_runtime_config,
        paper_repo=MagicMock(),
        raw_repo=MagicMock(),
        llm=MagicMock(),
    )

    with patch(
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_flow.AffiliationExtractionWorkflow"
    ) as workflow_cls, patch(
        "skg_pipeline.app.orchestrators.module_registry.LocalObjectStorageAdapter"
    ) as local_storage_cls:
        local_storage = MagicMock()
        local_storage_cls.return_value = local_storage
        workflow_instance = MagicMock()
        workflow_cls.return_value = workflow_instance

        workflow = MODULE_REGISTRY[ModuleEnum.AFFILIATION_EXTRACTION](mock_ctx)

    local_storage_cls.assert_called_once_with(base_dir="/tmp/skg-local-storage")
    workflow_cls.assert_called_once_with(
        runtime_config=mock_ctx.runtime_config,
        paper_repo=mock_ctx.paper_repo,
        raw_repo=mock_ctx.raw_repo,
        llm=mock_ctx.llm,
        storage=local_storage,
    )
    assert workflow is workflow_instance


def test_affiliation_extraction_factory_requires_llm_adapter() -> None:
    mock_runtime_config = SimpleNamespace(
        storage=SimpleNamespace(
            backend="local",
            local=SimpleNamespace(root_dir="/tmp/skg-local-storage"),
        )
    )
    mock_ctx = SimpleNamespace(
        runtime_config=mock_runtime_config,
        paper_repo=MagicMock(),
        raw_repo=MagicMock(),
        llm=None,
    )

    with pytest.raises(RuntimeError, match="requires an initialized LLM adapter"):
        MODULE_REGISTRY[ModuleEnum.AFFILIATION_EXTRACTION](mock_ctx)


def test_affiliation_matching_factory_builds_workflow_with_runtime_config_and_paper_repo() -> None:
    mock_ctx = SimpleNamespace(
        runtime_config=MagicMock(),
        paper_repo=MagicMock(),
    )
    workflow_instance = MagicMock()

    module_name = (
        "skg_pipeline.app.workflows.stage5_semantic_extraction.affiliation_matching_flow"
    )
    workflow_module = ModuleType(module_name)
    workflow_cls = MagicMock(return_value=workflow_instance)
    workflow_module.AffiliationMatchingWorkflow = workflow_cls

    with patch.dict(sys.modules, {module_name: workflow_module}):
        workflow = MODULE_REGISTRY[ModuleEnum.AFFILIATION_MATCHING](mock_ctx)

    workflow_cls.assert_called_once_with(
        runtime_config=mock_ctx.runtime_config,
        paper_repo=mock_ctx.paper_repo,
    )
    assert workflow is workflow_instance


def test_affiliation_matching_factory_builds_real_workflow() -> None:
    mock_ctx = SimpleNamespace(
        runtime_config=MagicMock(),
        paper_repo=MagicMock(),
    )

    workflow = MODULE_REGISTRY[ModuleEnum.AFFILIATION_MATCHING](mock_ctx)

    assert workflow.__class__.__name__ == "AffiliationMatchingWorkflow"
    assert workflow.runtime_config is mock_ctx.runtime_config
    assert workflow.paper_repo is mock_ctx.paper_repo


# ── PESSM-00: Control/data plane separation ──────────────────────────────


def test_cso_enrichment_block_map_does_not_contain_governance_state() -> None:
    """CSO_ENRICHMENT is a data-plane module — must NOT own governance.state."""
    assert "governance.state" not in MODULE_BLOCK_MAP[ModuleEnum.CSO_ENRICHMENT]


def test_affiliation_matching_block_map_does_not_contain_governance_state() -> None:
    """AFFILIATION_MATCHING is a data-plane module — must NOT own governance.state."""
    assert "governance.state" not in MODULE_BLOCK_MAP[ModuleEnum.AFFILIATION_MATCHING]


def test_quality_gate_block_map_does_not_contain_governance_state() -> None:
    """QUALITY_GATE no longer owns governance.state — now orchestrator-owned per PESSM-00 §3.2."""
    assert "governance.state" not in MODULE_BLOCK_MAP[ModuleEnum.QUALITY_GATE]


def test_quality_gate_block_map_does_not_contain_is_valid() -> None:
    """QUALITY_GATE no longer owns governance.is_valid — removed from data model per PESSM."""
    assert "governance.is_valid" not in MODULE_BLOCK_MAP[ModuleEnum.QUALITY_GATE]


def test_quality_gate_stage_mapping() -> None:
    assert MODULE_STAGE_MAP[ModuleEnum.QUALITY_GATE] == "Stage3"


def test_ontology_extraction_stage_mapping() -> None:
    assert MODULE_STAGE_MAP[ModuleEnum.ONTOLOGY_EXTRACTION] == "Stage5"


def test_rdf_converter_stage_mapping() -> None:
    assert MODULE_STAGE_MAP[ModuleEnum.RDF_CONVERTER] == "Stage6"


def test_graphdb_loader_stage_mapping() -> None:
    assert MODULE_STAGE_MAP[ModuleEnum.GRAPHDB_LOADER] == "Stage6"


def test_stage_target_state_for_all_stages() -> None:
    assert STAGE_TARGET_STATE_MAP["Stage1"] == PaperStateEnum.METADATA_COLLECTED
    assert STAGE_TARGET_STATE_MAP["Stage2"] == PaperStateEnum.ENRICHED
    assert STAGE_TARGET_STATE_MAP["Stage3"] == PaperStateEnum.QUALITY_CHECKED
    assert STAGE_TARGET_STATE_MAP["Stage4"] == PaperStateEnum.ARTIFACTS_READY
    assert STAGE_TARGET_STATE_MAP["Stage5"] == PaperStateEnum.SEMANTICS_EXTRACTED
    assert STAGE_TARGET_STATE_MAP["Stage6"] == PaperStateEnum.GRAPH_LOADED
