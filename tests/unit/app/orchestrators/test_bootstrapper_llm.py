from types import SimpleNamespace

import pytest

from skg_pipeline.app.orchestrators.bootstrapper import PipelineBootstrapper
from skg_pipeline.app.orchestrators.error_taxonomy import FatalInfrastructureError
from skg_pipeline.infrastructure.base_clients.llm import (
    LlmConfigError,
    LlmConnectionError,
)


class _RepoStub:
    def __init__(self, collection):
        self.collection = collection

    def setup_indexes(self) -> None:
        return None


def _runtime_config(llm_enabled: bool) -> SimpleNamespace:
    return SimpleNamespace(
        settings=SimpleNamespace(environment="test"),
        llm=SimpleNamespace(enabled=llm_enabled),
        mongodb=SimpleNamespace(
            database="skg_test",
            papers_collection="papers",
            raw_responses_collection="raw_responses",
            pipeline_jobs_collection="pipeline_jobs",
        ),
    )


def _install_bootstrap_dependencies(monkeypatch: pytest.MonkeyPatch, *, llm_enabled: bool) -> None:
    monkeypatch.setattr(
        "skg_pipeline.app.orchestrators.bootstrapper.load_runtime_config",
        lambda _config_path: _runtime_config(llm_enabled),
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


def test_bootstrap_sets_llm_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_bootstrap_dependencies(monkeypatch, llm_enabled=True)
    llm_adapter = object()
    monkeypatch.setattr(
        "skg_pipeline.app.orchestrators.bootstrapper.create_llm_adapter",
        lambda runtime_config: llm_adapter,
    )

    context = PipelineBootstrapper.bootstrap("config")

    assert context.llm is llm_adapter


def test_bootstrap_sets_llm_none_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_bootstrap_dependencies(monkeypatch, llm_enabled=False)

    def _unexpected_call(_runtime_config):
        raise AssertionError("create_llm_adapter must not be called when llm is disabled")

    monkeypatch.setattr(
        "skg_pipeline.app.orchestrators.bootstrapper.create_llm_adapter",
        _unexpected_call,
    )

    context = PipelineBootstrapper.bootstrap("config")

    assert context.llm is None


@pytest.mark.parametrize(
    "factory_error",
    [
        LlmConfigError("bad llm config"),
        LlmConnectionError(message="cannot connect"),
    ],
)
def test_bootstrap_wraps_llm_factory_errors(
    monkeypatch: pytest.MonkeyPatch,
    factory_error: Exception,
) -> None:
    _install_bootstrap_dependencies(monkeypatch, llm_enabled=True)

    def _raise_factory_error(_runtime_config):
        raise factory_error

    monkeypatch.setattr(
        "skg_pipeline.app.orchestrators.bootstrapper.create_llm_adapter",
        _raise_factory_error,
    )

    with pytest.raises(FatalInfrastructureError) as exc_info:
        PipelineBootstrapper.bootstrap("config")

    assert exc_info.value.error_code == "LLM_INIT_FAILED"
