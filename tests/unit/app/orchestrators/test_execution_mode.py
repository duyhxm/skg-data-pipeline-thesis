from skg_pipeline.app.orchestrators.execution_mode import (
    ExecutionMode,
    inject_execution_mode_context,
    parse_execution_mode,
)


def test_parse_execution_mode_prefers_direct_key():
    assert parse_execution_mode({"execution_mode": "continue"}) == ExecutionMode.CONTINUE


def test_parse_execution_mode_supports_nested_context():
    assert parse_execution_mode(
        {"execution_context": {"execution_mode": "reprocess"}}
    ) == ExecutionMode.REPROCESS


def test_parse_execution_mode_ignores_legacy_flag_without_explicit_mode():
    assert parse_execution_mode({"is_reprocess": True}) == ExecutionMode.RUN


def test_parse_execution_mode_defaults_to_run():
    assert parse_execution_mode({}) == ExecutionMode.RUN


def test_inject_execution_mode_context_sets_keys():
    config: dict = {}
    inject_execution_mode_context(
        config,
        execution_mode=ExecutionMode.REPROCESS,
        reprocess_from_module="quality_gate",
    )
    assert config["execution_mode"] == "reprocess"
    assert config["execution_context"]["execution_mode"] == "reprocess"
    assert config["execution_context"]["reprocess_from_module"] == "quality_gate"
