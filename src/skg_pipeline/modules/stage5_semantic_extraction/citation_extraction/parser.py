from __future__ import annotations

import json
import re
from typing import Any

from .response_schema import CitationExtractionResponse


class OutputParser:
    """Parse and validate LLM JSON output against citation extraction schema."""

    @staticmethod
    def parse_and_validate(raw_output: str) -> list[dict[str, Any]]:
        """Parse raw LLM output and validate against CitationExtractionResponse.

        Args:
            raw_output: Raw string output from LLM (may include markdown fences).

        Returns:
            List of validated extracted reference dicts.

        Raises:
            ValueError: If JSON cannot be parsed or has unexpected structure.
            pydantic.ValidationError: If the parsed data fails schema validation.
        """
        json_str = OutputParser._extract_json(raw_output)

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Failed to parse JSON from LLM output: {exc}") from exc

        # Handle both envelope format and bare array
        if isinstance(data, list):
            data = {"extracted_references": data}

        response = CitationExtractionResponse.model_validate(data)
        return [ref.model_dump(mode="json") for ref in response.extracted_references]

    @staticmethod
    def _extract_json(text: str) -> str:
        """Extract JSON from text that may contain markdown fences.

        Args:
            text: Raw text potentially containing ```json ... ``` fences.

        Returns:
            The extracted JSON string.

        Raises:
            ValueError: If no valid JSON object or array is found.
        """
        fence_pattern = r"```(?:json)?\s*\n?(.*?)\n?```"
        match = re.search(fence_pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()

        text = text.strip()
        open_brace = text.find("{")
        open_bracket = text.find("[")

        if open_brace == -1 and open_bracket == -1:
            raise ValueError("No valid JSON object or array found in text")

        if open_bracket != -1 and (open_brace == -1 or open_bracket < open_brace):
            start_char, end_char = "[", "]"
        else:
            start_char, end_char = "{", "}"

        start_idx = text.find(start_char)
        depth = 0
        for i in range(start_idx, len(text)):
            if text[i] == start_char:
                depth += 1
            elif text[i] == end_char:
                depth -= 1
                if depth == 0:
                    candidate = text[start_idx : i + 1]
                    try:
                        json.loads(candidate)
                        return candidate  # valid JSON found
                    except json.JSONDecodeError:
                        continue  # keep looking for a valid bracket pair

        raise ValueError("No valid JSON object or array found in text")
