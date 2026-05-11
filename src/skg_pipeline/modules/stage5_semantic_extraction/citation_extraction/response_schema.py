"""Pydantic response models for citation extraction LLM calls.

Defines the schema for:
- ``CitationExtractionResponse``: LLM extraction output (used with Guided Decoding)
  as an envelope over ``ExtractedReference`` items.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from skg_pipeline.contracts.models.paper_blocks.citations import ExtractedReference


class CitationExtractionResponse(BaseModel):
    """Envelope returned by citation extraction LLM per chunk."""

    model_config = ConfigDict(extra="forbid")

    extracted_references: list[ExtractedReference] = Field(
        default_factory=list,
        description="Extracted references from one chunk.",
    )
