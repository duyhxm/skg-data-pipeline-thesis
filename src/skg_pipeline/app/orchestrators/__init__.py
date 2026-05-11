"""Pipeline orchestration framework.

Provides the core components for pipeline execution, job lifecycle management,
and module dispatch.
"""

from skg_pipeline.app.orchestrators.error_taxonomy import (
    ErrorSeverity,
    FatalAuthError,
    FatalConfigError,
    FatalInfrastructureError,
    FatalPipelineError,
    PipelineError,
)

__all__ = [
    "ErrorSeverity",
    "PipelineError",
    "FatalPipelineError",
    "FatalConfigError",
    "FatalAuthError",
    "FatalInfrastructureError",
]
