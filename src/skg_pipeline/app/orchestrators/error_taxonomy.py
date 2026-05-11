"""Error taxonomy for the pipeline orchestrator.

Defines error severity levels and exception classes for the SKG data pipeline.
Errors are categorized as either FATAL (stop pipeline) or NON_FATAL (continue pipeline).
"""

from enum import Enum


class ErrorSeverity(str, Enum):
    """Enum for categorizing error severity and recovery strategy."""

    FATAL = "FATAL"
    NON_FATAL = "NON_FATAL"


class PipelineError(Exception):
    """Base class for all pipeline errors.

    Attributes:
        error_code: A unique identifier for the error type (e.g., "AUTH_FAILED").
        message: Human-readable error message.
        severity: The severity level (FATAL or NON_FATAL).
    """

    severity: ErrorSeverity
    error_code: str

    def __init__(self, error_code: str, message: str):
        """Initialize a PipelineError.

        Args:
            error_code: Unique identifier for this error type.
            message: Human-readable error message.
        """
        self.error_code = error_code
        self.message = message
        super().__init__(message)


class FatalPipelineError(PipelineError):
    """Fatal pipeline error that stops execution.

    A FATAL error indicates an unrecoverable failure in infrastructure,
    authentication, or configuration. The pipeline must be stopped and
    the run marked as FAILED.
    """

    severity = ErrorSeverity.FATAL


class FatalConfigError(FatalPipelineError):
    """Raised when pipeline configuration is invalid or incomplete.

    This error occurs when:
    - Required config files are missing
    - YAML is malformed or invalid
    - Venue configuration is incomplete
    - Field mappings are invalid
    """

    error_code = "CONFIG_INVALID"


class FatalAuthError(FatalPipelineError):
    """Raised when authentication or API credentials are missing or invalid.

    This error occurs when:
    - Required environment variables for API keys are missing
    - API credentials have expired or are invalid
    - OAuth tokens cannot be refreshed
    - Permission checks fail for required resources
    """

    error_code = "AUTH_FAILED"


class FatalInfrastructureError(FatalPipelineError):
    """Raised when critical infrastructure is unreachable or unavailable.

    This error occurs when:
    - MongoDB is unreachable or down
    - Storage services (GDrive, S3, etc.) are unavailable
    - Network connectivity is lost
    - System resources are exhausted
    """

    error_code = "INFRA_ERROR"
