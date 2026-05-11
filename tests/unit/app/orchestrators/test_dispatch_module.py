"""Unit tests for PipelineEngine._dispatch_module exception mapping.

Tests verify that exceptions raised during module execution are correctly
mapped to the FATAL error taxonomy, with proper exception chaining.
"""

from unittest.mock import MagicMock, patch

import pymongo.errors
import pytest

from skg_pipeline.app.orchestrators.error_taxonomy import (
    FatalAuthError,
    FatalConfigError,
    FatalInfrastructureError,
    FatalPipelineError,
)
from skg_pipeline.app.orchestrators.pipeline_engine import PipelineEngine
from skg_pipeline.config.secrets_resolver import MissingRequiredSecretsError
from skg_pipeline.contracts.models.enums import ModuleEnum
from skg_pipeline.modules.stage1_primary.openreview_collection.config_manager import (
    ConfigurationError,
)


class TestDispatchModuleExceptionMapping:
    """Unit tests for _dispatch_module exception mapping behavior."""

    def test_propagates_fatal_pipeline_error_unchanged(self, mock_workflow_context):
        """Verify that FatalPipelineError is re-raised as-is (not wrapped).

        Purpose: Ensure that errors already in the FATAL taxonomy are not wrapped
        again, preserving the original error code and message.
        """
        engine = PipelineEngine(mock_workflow_context)

        original_error = FatalPipelineError(
            error_code="SOME_ERROR",
            message="Original fatal error message",
        )

        with patch(
            "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY"
        ) as mock_registry:
            # Mock the factory to return a workflow that raises FatalPipelineError
            mock_workflow = MagicMock()
            mock_workflow.execute.side_effect = original_error
            mock_registry.get.return_value = lambda ctx: mock_workflow

            # Call _dispatch_module and verify FatalPipelineError is re-raised
            with pytest.raises(FatalPipelineError, match=r"Original fatal error"):
                engine._dispatch_module(
                    module=ModuleEnum.OPENREVIEW_COLLECTION,
                    job_id="job_1",
                    run_id="run_1",
                    module_config={},
                )

    def test_maps_configuration_error_to_fatal_config(self, mock_workflow_context):
        """Verify that ConfigurationError is mapped to FatalConfigError.

        Purpose: Ensure that configuration errors from the module layer are
        properly wrapped in FatalConfigError with exception chaining.
        """
        engine = PipelineEngine(mock_workflow_context)

        original_error = ConfigurationError("Config is broken")

        with patch(
            "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY"
        ) as mock_registry:
            # Mock the factory to return a workflow that raises ConfigurationError
            mock_workflow = MagicMock()
            mock_workflow.execute.side_effect = original_error
            mock_registry.get.return_value = lambda ctx: mock_workflow

            # Call _dispatch_module and verify ConfigurationError is mapped
            with pytest.raises(FatalConfigError) as exc_info:
                engine._dispatch_module(
                    module=ModuleEnum.OPENREVIEW_COLLECTION,
                    job_id="job_1",
                    run_id="run_1",
                    module_config={},
                )

            # Verify exception chaining
            assert exc_info.value.__cause__ is not None
            assert isinstance(exc_info.value.__cause__, ConfigurationError)
            assert exc_info.value.error_code == "CONFIG_INVALID"

    def test_maps_secrets_error_to_fatal_auth(self, mock_workflow_context):
        """Verify that MissingRequiredSecretsError is mapped to FatalAuthError.

        Purpose: Ensure that authentication/secrets errors are properly wrapped
        in FatalAuthError with exception chaining.
        """
        engine = PipelineEngine(mock_workflow_context)

        original_error = MissingRequiredSecretsError("Secret not found")

        with patch(
            "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY"
        ) as mock_registry:
            # Mock the factory to return a workflow that raises MissingRequiredSecretsError
            mock_workflow = MagicMock()
            mock_workflow.execute.side_effect = original_error
            mock_registry.get.return_value = lambda ctx: mock_workflow

            # Call _dispatch_module and verify MissingRequiredSecretsError is mapped
            with pytest.raises(FatalAuthError) as exc_info:
                engine._dispatch_module(
                    module=ModuleEnum.OPENREVIEW_COLLECTION,
                    job_id="job_1",
                    run_id="run_1",
                    module_config={},
                )

            # Verify exception chaining
            assert exc_info.value.__cause__ is not None
            assert isinstance(exc_info.value.__cause__, MissingRequiredSecretsError)
            assert exc_info.value.error_code == "AUTH_FAILED"

    def test_maps_pymongo_error_to_fatal_infra(self, mock_workflow_context):
        """Verify that pymongo.errors.PyMongoError is mapped to FatalInfrastructureError.

        Purpose: Ensure that database errors are properly wrapped in
        FatalInfrastructureError with exception chaining.
        """
        engine = PipelineEngine(mock_workflow_context)

        original_error = pymongo.errors.PyMongoError("Connection refused")

        with patch(
            "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY"
        ) as mock_registry:
            # Mock the factory to return a workflow that raises PyMongoError
            mock_workflow = MagicMock()
            mock_workflow.execute.side_effect = original_error
            mock_registry.get.return_value = lambda ctx: mock_workflow

            # Call _dispatch_module and verify PyMongoError is mapped
            with pytest.raises(FatalInfrastructureError) as exc_info:
                engine._dispatch_module(
                    module=ModuleEnum.OPENREVIEW_COLLECTION,
                    job_id="job_1",
                    run_id="run_1",
                    module_config={},
                )

            # Verify exception chaining
            assert exc_info.value.__cause__ is not None
            assert isinstance(exc_info.value.__cause__, pymongo.errors.PyMongoError)
            assert exc_info.value.error_code == "INFRA_ERROR"

    def test_maps_unknown_exception_to_fatal_infra(self, mock_workflow_context):
        """Verify that any unknown Exception is mapped to FatalInfrastructureError.

        Purpose: Ensure that unexpected exceptions during module execution are
        wrapped in FatalInfrastructureError as a fallback with exception chaining.
        """
        engine = PipelineEngine(mock_workflow_context)

        original_error = RuntimeError("Something went wrong")

        with patch(
            "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY"
        ) as mock_registry:
            # Mock the factory to return a workflow that raises RuntimeError
            mock_workflow = MagicMock()
            mock_workflow.execute.side_effect = original_error
            mock_registry.get.return_value = lambda ctx: mock_workflow

            # Call _dispatch_module and verify RuntimeError is mapped
            with pytest.raises(FatalInfrastructureError) as exc_info:
                engine._dispatch_module(
                    module=ModuleEnum.OPENREVIEW_COLLECTION,
                    job_id="job_1",
                    run_id="run_1",
                    module_config={},
                )

            # Verify exception chaining
            assert exc_info.value.__cause__ is not None
            assert isinstance(exc_info.value.__cause__, RuntimeError)
            assert exc_info.value.error_code == "INFRA_ERROR"

    def test_module_not_in_registry_raises_fatal_config(self, mock_workflow_context):
        """Verify that requesting a non-existent module raises FatalConfigError.

        Purpose: Ensure that attempting to dispatch a module not in the registry
        raises FatalConfigError with appropriate error code.
        """
        engine = PipelineEngine(mock_workflow_context)

        with patch(
            "skg_pipeline.app.orchestrators.pipeline_engine.MODULE_REGISTRY"
        ) as mock_registry:
            # Mock the registry to not have the module (return None)
            mock_registry.get.return_value = None

            # Call _dispatch_module and verify FatalConfigError is raised
            with pytest.raises(
                FatalConfigError, match=r"not found in registry"
            ) as exc_info:
                engine._dispatch_module(
                    module=ModuleEnum.OPENREVIEW_COLLECTION,
                    job_id="job_1",
                    run_id="run_1",
                    module_config={},
                )

            # Verify error code
            assert exc_info.value.error_code == "MODULE_NOT_FOUND"
