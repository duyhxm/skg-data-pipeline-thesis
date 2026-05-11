"""Unit tests for PipelineEngine._inject_stage_promotion_targets (T-08).

The method no longer injects promote_state_to into config (T-08 migration).
Stage promotion is now handled by ``_promote_stages_after_run`` via bulk
update in Phase D. This test file verifies that the remaining logging-only
method runs without errors and does NOT mutate the config dict.

Tests cover:
  - Method runs gracefully with various module combinations
  - Config dict is NOT mutated (no promote_state_to injection)
  - Edge cases: empty modules, config preservation
"""

from skg_pipeline.app.orchestrators.pipeline_engine import PipelineEngine
from datetime import datetime, timezone

from skg_pipeline.contracts.models.enums import ModuleEnum, RunStatusEnum
from skg_pipeline.contracts.models.pipeline_doc import ModuleVersionRecord


def _make_record(module: ModuleEnum) -> ModuleVersionRecord:
    """Create a minimal ModuleVersionRecord for testing."""
    return ModuleVersionRecord(
        module_name=module,
        run_id="test-run",
        status=RunStatusEnum.COMPLETED,
        finished_at=datetime.now(timezone.utc),
        processed_count=10,
        failed_count=0,
    )


class TestStagePromotionLoggingOnly:
    """Tests verifying _inject_stage_promotion_targets does NOT mutate config.

    T-08 migrated stage promotion to _promote_stages_after_run (Phase D bulk
    update). The old _inject_stage_promotion_targets now only logs deferred
    promotions and MUST NOT mutate the collectors_config dict.
    """

    def test_config_not_mutated_for_single_module_stage(self):
        """Stage1: config must remain empty after call."""
        modules = [ModuleEnum.OPENREVIEW_COLLECTION]
        config: dict = {}
        PipelineEngine._inject_stage_promotion_targets(
            modules=modules,
            collectors_config=config,
            completed_modules={},
        )
        assert config == {}

    def test_config_not_mutated_for_multi_module_stage(self):
        """Stage6: config must remain empty for all modules."""
        modules = [ModuleEnum.RDF_CONVERTER, ModuleEnum.GRAPHDB_LOADER]
        config: dict = {}
        PipelineEngine._inject_stage_promotion_targets(
            modules=modules,
            collectors_config=config,
            completed_modules={},
        )
        assert config == {}

    def test_config_not_mutated_for_partial_stage(self):
        """Stage2 partial: config must remain empty."""
        modules = [ModuleEnum.ARXIV_ENRICHMENT]
        config: dict = {}
        PipelineEngine._inject_stage_promotion_targets(
            modules=modules,
            collectors_config=config,
            completed_modules={},
        )
        assert config == {}

    def test_config_not_mutated_with_prior_completions(self):
        """With prior completions, config must remain empty."""
        modules = [ModuleEnum.CSO_ENRICHMENT]
        config: dict = {}
        completed = {
            "arxiv_enrichment": _make_record(ModuleEnum.ARXIV_ENRICHMENT),
        }
        PipelineEngine._inject_stage_promotion_targets(
            modules=modules,
            collectors_config=config,
            completed_modules=completed,
        )
        assert config == {}

    def test_existing_config_preserved(self):
        """Existing config keys must be preserved (no promote_state_to added)."""
        modules = [ModuleEnum.QUALITY_GATE]
        config = {
            "quality_gate": {
                "threshold": 0.8,
                "already_set": "preserved",
            },
        }
        PipelineEngine._inject_stage_promotion_targets(
            modules=modules,
            collectors_config=config,
            completed_modules={},
        )
        qg_cfg = config.get("quality_gate", {})
        assert qg_cfg.get("threshold") == 0.8
        assert qg_cfg.get("already_set") == "preserved"
        # promote_state_to must NOT be injected
        assert "promote_state_to" not in qg_cfg

    def test_empty_modules_list(self):
        """Empty modules list → config remains empty."""
        modules: list[ModuleEnum] = []
        config: dict = {}
        PipelineEngine._inject_stage_promotion_targets(
            modules=modules,
            collectors_config=config,
            completed_modules={},
        )
        assert config == {}

    def test_stage_fully_completed_in_prior_run_does_not_mutate(self):
        """All stage modules done in prior run → config remains empty."""
        modules = [ModuleEnum.QUALITY_GATE]
        config: dict = {}
        completed = {
            "arxiv_enrichment": _make_record(ModuleEnum.ARXIV_ENRICHMENT),
            "cso_enrichment": _make_record(ModuleEnum.CSO_ENRICHMENT),
        }
        PipelineEngine._inject_stage_promotion_targets(
            modules=modules,
            collectors_config=config,
            completed_modules=completed,
        )
        assert config == {}

    def test_failed_module_does_not_prevent_graceful_handling(self):
        """FAILED module in completed_modules → method runs gracefully."""
        completed = {
            ModuleEnum.ARXIV_ENRICHMENT.value: ModuleVersionRecord(
                module_name=ModuleEnum.ARXIV_ENRICHMENT,
                run_id="prev_run",
                status=RunStatusEnum.FAILED,
                finished_at=datetime.now(timezone.utc),
            ),
        }
        modules = [ModuleEnum.CSO_ENRICHMENT]
        config: dict = {}
        PipelineEngine._inject_stage_promotion_targets(
            modules=modules,
            collectors_config=config,
            completed_modules=completed,
        )
        # Config must not be mutated
        assert config == {}

    def test_completed_modules_with_no_relevant_entries(self):
        """completed_modules has entries but none relevant → config remains empty."""
        modules = [ModuleEnum.ARXIV_ENRICHMENT]
        config: dict = {}
        completed = {
            "openreview_collection": _make_record(ModuleEnum.OPENREVIEW_COLLECTION),
        }
        PipelineEngine._inject_stage_promotion_targets(
            modules=modules,
            collectors_config=config,
            completed_modules=completed,
        )
        assert config == {}
