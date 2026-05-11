"""Reference locator for extracting bibliography sections from Docling markdown."""

from __future__ import annotations

import re


class ReferenceLocator:
    """Extract the References/Bibliography section from Docling-parsed markdown.

    The input markdown is produced by the stage4 pdf_parsing module using the
    DoclingPdfParserAdapter. The markdown content for the bibliography portion
    is stored in MongoDB at the field path:

        artifacts.markdown.metadata.parsed_parts.rest

    For page 1 (author/affiliation) markdown, the equivalent path is:

        artifacts.markdown.metadata.parsed_parts.p1

    Both paths live under the ArtifactReference block defined in
    contracts/models/paper_blocks/artifacts.py. The actual markdown text is
    fetched from object storage using the URIs stored in these paths.
    """

    _REF_HEADER_RE: re.Pattern[str] = re.compile(
        r"^(?:#{1,3}\s+)?(?:references?|bibliography)\s*$",
        re.MULTILINE | re.IGNORECASE,
    )

    _STOP_KEYWORDS: tuple[str, ...] = (
        "checklist",
        "appendix",
        "acknowledg",
        "supplement",
    )

    _ALLOW_KEYWORDS: tuple[str, ...] = (
        "references?",
        "bibliography",
        "sources",
    )

    _BULLET_PATTERN: re.Pattern[str] = re.compile(
        r"^(\s*[-*]\s*\[\d+\]\s+|^\s*[-*]\s+\d+\.\s+|^\s*\d+\.\s+|^\s*\[\d+\]\s+|^\s*[-*]\s+\S)",
    )

    def extract_reference_block(self, markdown_text: str) -> str | None:
        """Extract reference block from markdown text.

        Uses regex to scan for "References" or "Bibliography" headers
        (case-insensitive), then extracts the subsequent content
        until a stop condition or EOF is reached.

        Args:
            markdown_text: Full markdown text from Docling parsing.

        Returns:
            The extracted references string (trimmed) if found, None otherwise.
        """
        match = self._REF_HEADER_RE.search(markdown_text)
        if not match:
            return None

        start = match.end()
        if start < len(markdown_text) and markdown_text[start] == "\n":
            start += 1

        remaining = markdown_text[start:]
        lines = remaining.split("\n")
        end_idx = len(lines)

        for i, line in enumerate(lines):
            if self._is_stop_line(line):
                end_idx = i
                break

        # Bullet-density fallback: scan for 3+ consecutive non-bullet non-blank lines.
        # Catches cases where header-based stop missed (e.g., unstructured trailing text).
        consecutive_non_bullets = 0
        bullet_fallback_end = len(lines)

        for i, line in enumerate(lines[:end_idx]):
            stripped = line.strip()
            if not stripped:
                consecutive_non_bullets = 0
            elif ReferenceLocator._BULLET_PATTERN.match(stripped):
                consecutive_non_bullets = 0
            else:
                consecutive_non_bullets += 1

            if consecutive_non_bullets >= 3:
                bullet_fallback_end = i - consecutive_non_bullets + 1
                break

        # Only apply bullet-density fallback if we have confidence
        # that we were actually inside a reference section (≥3 bullets found).
        bullet_count = sum(
            1 for line in lines[:bullet_fallback_end]
            if line.strip() and ReferenceLocator._BULLET_PATTERN.match(line.strip())
        )
        if bullet_count >= 3:
            end_idx = min(end_idx, bullet_fallback_end)

        extracted = "\n".join(lines[:end_idx]).strip()
        return extracted if extracted else None

    def chunk_reference_block(
        self,
        reference_text: str,
        chunk_size: int = 10,
    ) -> list[str]:
        """Split reference text into chunks of ≤ chunk_size references each.

        Uses _BULLET_PATTERN to count references. Each chunk contains
        complete references (never cuts mid-reference).

        Args:
            reference_text: The extracted reference block text.
            chunk_size: Maximum references per chunk.

        Returns:
            List of chunk strings. Returns empty list if no references found.
        """
        if not reference_text or not reference_text.strip():
            return []

        lines = reference_text.split("\n")
        ref_boundaries: list[int] = []  # line indices where new references start

        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            if ReferenceLocator._BULLET_PATTERN.match(stripped):
                ref_boundaries.append(i)

        if not ref_boundaries:
            return []

        chunks: list[str] = []
        for chunk_start_idx in range(0, len(ref_boundaries), chunk_size):
            chunk_ref_indices = ref_boundaries[
                chunk_start_idx : chunk_start_idx + chunk_size
            ]
            if not chunk_ref_indices:
                break

            start_line = chunk_ref_indices[0]
            # End: either start of next chunk's first reference, or EOF
            next_chunk_start = chunk_start_idx + chunk_size
            if next_chunk_start < len(ref_boundaries):
                end_line = ref_boundaries[next_chunk_start]
            else:
                end_line = len(lines)

            chunk_text = "\n".join(lines[start_line:end_line]).strip()
            if chunk_text:
                chunks.append(chunk_text)

        return chunks

    @staticmethod
    def _is_stop_line(line: str) -> bool:
        """Check whether a line signals the end of the references block.

        Stop conditions (first match wins):
        1. Horizontal rule ``---`` on its own line.
        2. Any-level header containing stop-list keyword (checklist, appendix,
           acknowledg*, supplement*).
        3. ``# `` single-hash top-level header (not references/bibliography).
        4. ``## `` double-hash header NOT containing allow-list keywords.
        """
        stripped = line.strip()

        # 1. Horizontal rule
        if re.search(r"^---\s*$", stripped):
            return True

        # 2. Any header containing stop-list keyword
        if re.search(r"^#{1,3}\s+", stripped):
            header_text = re.sub(r"^#{1,3}\s+", "", stripped)
            for keyword in ReferenceLocator._STOP_KEYWORDS:
                if re.search(keyword, header_text, re.IGNORECASE):
                    return True
            for keyword in ReferenceLocator._ALLOW_KEYWORDS:
                if re.search(keyword, header_text, re.IGNORECASE):
                    return False

        # 3. Single-hash top-level header (not references/bibliography)
        if re.search(r"^#\s+\S", stripped):
            return True

        # 4. Double-hash header not in allow-list
        if re.search(r"^##\s+\S", stripped):
            return True

        return False
