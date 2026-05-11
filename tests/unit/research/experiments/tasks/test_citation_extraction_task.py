"""Unit tests for citation extraction task config and fallback validator."""

from __future__ import annotations

import pytest

from skg_pipeline.modules.stage5_semantic_extraction.citation_extraction.response_schema import (
    CitationExtractionResponse,
)
from skg_pipeline.research.experiments.prompts._citation import _CitationPromptWrapper
from skg_pipeline.research.experiments.tasks.citation_extraction import (
    _CitationFallbackValidator,
    CitationEvaluator,
    CitationExperimentTaskConfig,
)


class TestCitationExperimentTaskConfig:
    """Tests for CitationExperimentTaskConfig field changes."""

    def setup_method(self) -> None:
        self.config = CitationExperimentTaskConfig()

    # --- New fields ---

    def test_prompt_class_returns_wrapper_instance(self) -> None:
        """prompt_class() should return a _CitationPromptWrapper instance."""
        wrapper = self.config.prompt_class()
        assert isinstance(wrapper, _CitationPromptWrapper)

    def test_validator_class_returns_fallback_validator_instance(self) -> None:
        """validator_class() should return a _CitationFallbackValidator instance."""
        validator = self.config.validator_class()
        assert isinstance(validator, _CitationFallbackValidator)

    def test_response_schema_is_citation_extraction_response(self) -> None:
        """response_schema should point to production CitationExtractionResponse."""
        assert self.config.response_schema is CitationExtractionResponse

    # --- Bug fix: removed fields ---

    def test_fix_prompt_name_removed(self) -> None:
        """BUG FIX: fix_prompt_name must NOT exist on config."""
        assert not hasattr(self.config, "fix_prompt_name")

    def test_fix_prompt_path_removed(self) -> None:
        """BUG FIX: fix_prompt_path must NOT exist on config."""
        assert not hasattr(self.config, "fix_prompt_path")

    def test_prompt_dir_removed(self) -> None:
        """prompt_dir must NOT exist on config (no longer needed)."""
        assert not hasattr(self.config, "prompt_dir")

    def test_extraction_prompt_name_removed(self) -> None:
        """extraction_prompt_name must NOT exist on config."""
        assert not hasattr(self.config, "extraction_prompt_name")

    def test_extraction_prompt_path_removed(self) -> None:
        """extraction_prompt_path must NOT exist on config."""
        assert not hasattr(self.config, "extraction_prompt_path")

    # --- Kept fields unchanged ---

    def test_task_name_default(self) -> None:
        """task_name should still default to citation-extraction."""
        assert self.config.task_name == "citation-extraction"

    def test_build_evaluator_returns_citation_evaluator(self) -> None:
        """build_evaluator() should return a CitationEvaluator instance (regression)."""
        evaluator = self.config.build_evaluator()
        assert isinstance(evaluator, CitationEvaluator)

    def test_build_pipeline_returns_task_execution_pipeline(self) -> None:
        """build_pipeline() should return a TaskExecutionPipeline (regression)."""
        pipeline = self.config.build_pipeline({})
        assert pipeline is not None
        assert len(pipeline.steps) == 1
        assert pipeline.steps[0].name == "extract"

    # --- Frozen dataclass immutability ---

    def test_config_is_frozen(self) -> None:
        """Config must be a frozen dataclass (immutable after creation)."""
        with pytest.raises(AttributeError):
            self.config.task_name = "something-else"  # type: ignore[misc]


class TestCitationFallbackValidator:
    """Tests for _CitationFallbackValidator."""

    def setup_method(self) -> None:
        self.validator = _CitationFallbackValidator()

    # --- Happy path ---

    def test_validate_valid_json_with_references(self) -> None:
        """Valid JSON with extracted_references list returns (payload, [])."""
        payload, errors = self.validator.validate('{"extracted_references": []}')
        assert errors == []
        assert payload == {"extracted_references": []}

    def test_validate_with_multiple_references(self) -> None:
        """Valid JSON with non-empty references list returns no errors."""
        content = '{"extracted_references": [{"id": 1}, {"id": 2}]}'
        payload, errors = self.validator.validate(content)
        assert errors == []
        assert payload == {"extracted_references": [{"id": 1}, {"id": 2}]}

    def test_validate_with_extra_fields(self) -> None:
        """Extra fields alongside extracted_references should be accepted."""
        content = '{"extracted_references": [], "paper_id": "abc"}'
        payload, errors = self.validator.validate(content)
        assert errors == []
        assert payload["paper_id"] == "abc"

    # --- Failure paths ---

    def test_validate_invalid_json_returns_error(self) -> None:
        """Invalid JSON should return (None, [error_dict])."""
        payload, errors = self.validator.validate("not valid json")
        assert payload is None
        assert len(errors) == 1
        assert errors[0]["type"] == "invalid_json"
        assert "msg" in errors[0]
        assert "loc" in errors[0]
        assert errors[0]["loc"] == []

    def test_validate_non_dict_json_returns_error(self) -> None:
        """A JSON array at root returns (None, [error_dict])."""
        payload, errors = self.validator.validate("[1, 2, 3]")
        assert payload is None
        assert len(errors) == 1
        assert errors[0]["type"] == "invalid_object"

    def test_validate_missing_references_field_returns_error(self) -> None:
        """JSON without extracted_references field returns (None, [error_dict])."""
        payload, errors = self.validator.validate('{"title": "hello"}')
        assert payload is None
        assert len(errors) == 1
        assert errors[0]["type"] == "missing_field"
        assert "extracted_references" in errors[0]["msg"]
        assert errors[0]["loc"] == ["extracted_references"]

    def test_validate_references_not_list_returns_error(self) -> None:
        """extracted_references that is not a list returns error."""
        payload, errors = self.validator.validate('{"extracted_references": "string"}')
        assert payload is None
        assert len(errors) == 1
        assert errors[0]["type"] == "missing_field"

    # --- format_errors_for_retry ---

    def test_format_errors_for_retry_single(self) -> None:
        """Single error formatting."""
        errors = [{"type": "missing_field", "loc": ["extracted_references"]}]
        result = self.validator.format_errors_for_retry(errors)
        assert "missing_field" in result
        assert "extracted_references" in result

    def test_format_errors_for_retry_multiple(self) -> None:
        """Multiple errors joined with semicolons."""
        errors = [
            {"type": "invalid_json", "loc": []},
            {"type": "missing_field", "loc": ["extracted_references"]},
        ]
        result = self.validator.format_errors_for_retry(errors)
        assert "invalid_json" in result
        assert "missing_field" in result
        assert "; " in result

    def test_format_errors_for_retry_empty(self) -> None:
        """Empty errors list returns empty string."""
        assert self.validator.format_errors_for_retry([]) == ""
