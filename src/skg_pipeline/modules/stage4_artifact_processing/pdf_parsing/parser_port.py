"""Parser abstraction contract for stage4 pdf_parsing module."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field


class PdfParseResult(BaseModel):
    """Typed parse result returned by PDF parser adapters."""

    markdown_content: str
    page_count: int | None = None
    parse_duration_ms: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PdfParserPort(Protocol):
    """Engine-agnostic parser contract for PDF to markdown conversion."""

    def parse(self, *, pdf_bytes: bytes, document_name: str) -> PdfParseResult:
        """Parse one PDF payload and return markdown conversion result."""
