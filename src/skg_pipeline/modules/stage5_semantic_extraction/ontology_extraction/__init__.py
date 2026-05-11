"""Ontology extraction module — LLM-based entity and relationship extraction."""

from .errors import (
    ContractMappingError,
    MissingContentError,
    OntologyExtractionError,
    PromptRenderingError,
    StorageDownloadError,
    StructureValidationError,
)
from .prompts import (
    AUDIT_SYSTEM,
    AUDIT_USER_TEMPLATE,
    EXTRACT_SYSTEM,
    EXTRACT_USER_TEMPLATE,
    build_audit_messages,
    build_extract_messages,
)
from .structure_validator import StructureValidator, ValidationResult

__all__ = [
    "AUDIT_SYSTEM",
    "AUDIT_USER_TEMPLATE",
    "ContractMappingError",
    "EXTRACT_SYSTEM",
    "EXTRACT_USER_TEMPLATE",
    "MissingContentError",
    "OntologyExtractionError",
    "PromptRenderingError",
    "StorageDownloadError",
    "StructureValidationError",
    "StructureValidator",
    "ValidationResult",
    "build_audit_messages",
    "build_extract_messages",
]
