"""Tests for task-specific LLM inference policies."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from skg_pipeline.infrastructure.base_clients.llm import (
    INFERENCE_POLICIES,
    resolve_inference_policy,
)


def test_builtin_policies_have_expected_defaults() -> None:
    affiliation = INFERENCE_POLICIES["affiliation_extraction"]
    ontology = INFERENCE_POLICIES["ontology_extraction"]
    citation = INFERENCE_POLICIES["citation_extraction"]

    assert affiliation.temperature == 0.0
    assert affiliation.max_tokens == 5000
    assert affiliation.seed == 42

    assert ontology.temperature == 0.6
    assert ontology.max_tokens == 4096
    assert ontology.top_p == 0.95

    assert citation.temperature == 0.0
    assert citation.max_tokens == 5000
    assert citation.seed == 42


def test_to_complete_kwargs_affiliation_maps_expected_fields() -> None:
    kwargs = INFERENCE_POLICIES["affiliation_extraction"].to_complete_kwargs()

    assert kwargs["temperature"] == 0.0
    assert kwargs["max_tokens"] == 5000
    assert kwargs["extra_body"]["seed"] == 42


def test_with_overrides_returns_new_instance_without_mutation() -> None:
    original = INFERENCE_POLICIES["affiliation_extraction"]
    updated = original.with_overrides(max_tokens=4096)

    assert updated.max_tokens == 4096
    assert original.max_tokens == 5000
    assert updated is not original


def test_resolve_inference_policy_returns_named_policy() -> None:
    policy = resolve_inference_policy("affiliation_extraction")
    assert policy is INFERENCE_POLICIES["affiliation_extraction"]


def test_resolve_inference_policy_unknown_raises_key_error() -> None:
    with pytest.raises(KeyError):
        resolve_inference_policy("unknown")


def test_resolve_inference_policy_rejects_runtime_overrides() -> None:
    with pytest.raises(ValueError):
        resolve_inference_policy("affiliation_extraction", max_tokens=1024)


def test_policy_is_frozen_and_rejects_assignment() -> None:
    policy = INFERENCE_POLICIES["citation_extraction"]
    with pytest.raises(ValidationError):
        policy.max_tokens = 999


def test_guided_decoding_can_be_added_via_overrides() -> None:
    schema = {"type": "object", "properties": {"value": {"type": "string"}}}
    policy = INFERENCE_POLICIES["affiliation_extraction"].with_overrides(
        extra_body={"structured_outputs": {"json": schema}}
    )

    kwargs = policy.to_complete_kwargs()
    assert kwargs["extra_body"]["structured_outputs"]["json"] == schema
