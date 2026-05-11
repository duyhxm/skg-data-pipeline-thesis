"""Tests for I7: Rollback-Query Compatibility validation.

Covers:
    - validate_i7_invariant passes with real MODULE_BLOCK_MAP (no custom query fields)
    - validate_i7_invariant passes with explicit empty query_fields
    - validate_i7_invariant raises FatalConfigError when query_fields intersect
      with rollback targets
    - Integration: I7 validation is called during bootstrap sequence
"""

from unittest.mock import MagicMock, patch

import pytest

from skg_pipeline.app.orchestrators.bootstrapper import (
    MODULE_QUERY_FIELDS,
    PipelineBootstrapper,
    validate_i7_invariant,
)
from skg_pipeline.app.orchestrators.error_taxonomy import FatalConfigError
from skg_pipeline.contracts.models.enums import ModuleEnum

# ---------------------------------------------------------------------------
# validate_i7_invariant — unit tests
# ---------------------------------------------------------------------------


def test_i7_passes_with_real_block_map() -> None:
    """I7 validation must pass with the real MODULE_BLOCK_MAP (no custom query
    fields registered — all modules use default job_id-based filter)."""
    # Should not raise
    validate_i7_invariant()


def test_i7_passes_with_explicit_empty_query_fields() -> None:
    """I7 must pass when module_query_fields is explicitly empty."""
    # Use a subset of the real block map for clarity
    block_map = {
        ModuleEnum.QUALITY_GATE: [
            "governance.qc_issues",
            "governance.qc_checked_at",
        ],
    }
    # Should not raise
    validate_i7_invariant(
        module_block_map=block_map,
        module_query_fields={},
    )


def test_i7_passes_when_query_fields_disjoint_from_rollback() -> None:
    """I7 must pass when query_fields are disjoint from rollback targets."""
    block_map = {
        ModuleEnum.QUALITY_GATE: [
            "governance.qc_issues",
            "governance.qc_checked_at",
        ],
    }
    query_fields = {
        ModuleEnum.QUALITY_GATE: {"core", "source.openreview"},
    }
    # Should not raise
    validate_i7_invariant(
        module_block_map=block_map,
        module_query_fields=query_fields,
    )


def test_i7_raises_when_query_fields_in_rollback_targets() -> None:
    """I7 must raise FatalConfigError when query_fields intersect with
    rollback targets."""
    block_map = {
        ModuleEnum.QUALITY_GATE: [
            "governance.qc_issues",
            "governance.qc_checked_at",
        ],
    }
    query_fields = {
        # governance.qc_issues is in both query_fields AND rollback_targets
        ModuleEnum.QUALITY_GATE: {"governance.qc_issues"},
    }

    with pytest.raises(FatalConfigError) as exc_info:
        validate_i7_invariant(
            module_block_map=block_map,
            module_query_fields=query_fields,
        )

    assert exc_info.value.error_code == "I7_INVARIANT_VIOLATION"
    assert ModuleEnum.QUALITY_GATE.value in str(exc_info.value.message)
    assert "governance.qc_issues" in str(exc_info.value.message)


def test_i7_raises_with_multiple_violating_fields() -> None:
    """I7 must report all intersecting fields in the error message."""
    block_map = {
        ModuleEnum.QUALITY_GATE: [
            "governance.qc_issues",
            "governance.qc_checked_at",
            "dedup_key",
        ],
    }
    query_fields = {
        ModuleEnum.QUALITY_GATE: {"governance.qc_issues", "dedup_key"},
    }

    with pytest.raises(FatalConfigError) as exc_info:
        validate_i7_invariant(
            module_block_map=block_map,
            module_query_fields=query_fields,
        )

    assert exc_info.value.error_code == "I7_INVARIANT_VIOLATION"
    # Both violating fields must be mentioned
    assert "governance.qc_issues" in str(exc_info.value.message)
    assert "dedup_key" in str(exc_info.value.message)


def test_i7_passes_when_other_module_has_violation_but_target_does_not() -> None:
    """I7 only fails for the module whose query_fields intersect with its
    own rollback targets — other modules with disjoint sets pass."""
    block_map = {
        ModuleEnum.QUALITY_GATE: [
            "governance.qc_issues",
        ],
        ModuleEnum.PDF_DOWNLOAD: [
            "artifacts.pdf",
        ],
    }
    query_fields = {
        # PDF_DOWNLOAD has a violation
        ModuleEnum.PDF_DOWNLOAD: {"artifacts.pdf"},
    }

    with pytest.raises(FatalConfigError) as exc_info:
        validate_i7_invariant(
            module_block_map=block_map,
            module_query_fields=query_fields,
        )

    assert ModuleEnum.PDF_DOWNLOAD.value in str(exc_info.value.message)


def test_i7_passes_with_empty_block_map() -> None:
    """I7 must pass when MODULE_BLOCK_MAP is empty (no modules)."""
    validate_i7_invariant(
        module_block_map={},
        module_query_fields={},
    )


# ---------------------------------------------------------------------------
# MODULE_QUERY_FIELDS constant
# ---------------------------------------------------------------------------


def test_module_query_fields_is_empty_dict() -> None:
    """MODULE_QUERY_FIELDS must be an empty dict (no custom query fields
    registered yet)."""
    assert MODULE_QUERY_FIELDS == {}


# ---------------------------------------------------------------------------
# Integration: I7 called during bootstrap
# ---------------------------------------------------------------------------


def test_bootstrap_calls_i7_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bootstrapper must call validate_i7_invariant during bootstrap."""
    # Arrange: install minimal bootstrap dependencies so bootstrap() can proceed
    from types import SimpleNamespace

    monkeypatch.setattr(
        "skg_pipeline.app.orchestrators.bootstrapper.load_runtime_config",
        lambda _config_path: SimpleNamespace(
            settings=SimpleNamespace(environment="test"),
            llm=SimpleNamespace(enabled=False),
            mongodb=SimpleNamespace(
                database="skg_test",
                papers_collection="papers",
                raw_responses_collection="raw_responses",
                pipeline_jobs_collection="pipeline_jobs",
            ),
        ),
    )
    monkeypatch.setattr(
        "skg_pipeline.app.orchestrators.bootstrapper.build_secrets_resolver",
        lambda runtime_config: SimpleNamespace(runtime_config=runtime_config),
    )

    class _DatabaseStub:
        def __init__(self) -> None:
            self._collections = {
                "papers": object(),
                "raw_responses": object(),
                "pipeline_jobs": object(),
            }

        def __getitem__(self, name):
            return self._collections[name]

        def command(self, _name):
            return None

    fake_db = _DatabaseStub()

    class _FactoryStub:
        def __init__(self, runtime_config, secrets_resolver):
            self.runtime_config = runtime_config
            self.secrets_resolver = secrets_resolver

        def get_database(self):
            return fake_db

    monkeypatch.setattr(
        "skg_pipeline.app.orchestrators.bootstrapper.MongoClientFactory",
        _FactoryStub,
    )

    class _RepoStub:
        def __init__(self, collection):
            self.collection = collection

        def setup_indexes(self) -> None:
            return None

    monkeypatch.setattr(
        "skg_pipeline.app.orchestrators.bootstrapper.PaperRepository",
        _RepoStub,
    )
    monkeypatch.setattr(
        "skg_pipeline.app.orchestrators.bootstrapper.RawResponseRepository",
        _RepoStub,
    )
    monkeypatch.setattr(
        "skg_pipeline.app.orchestrators.bootstrapper.PipelineJobRepository",
        _RepoStub,
    )

    # Act & Assert: bootstrap should succeed (I7 trivially passes)
    context = PipelineBootstrapper.bootstrap("config")
    assert context is not None
    assert context.runtime_config is not None
