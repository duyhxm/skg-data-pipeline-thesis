"""Deterministic post-processing helpers for affiliation extraction."""

from __future__ import annotations

import re

import pycountry

from skg_pipeline.infrastructure.logging import get_logger

from .errors import NormalizationError

logger = get_logger(__name__)

_COUNTRY_CODE_RE = re.compile(r"[\W_]+")


def normalize_country(raw_country: str | None) -> str | None:
    """Normalize countries to ISO-3166 full names when possible.

    Best-effort behavior:
    - None/empty -> None
    - Known country names/codes -> canonical ISO country name
      (e.g., "USA" -> "United States")
    - Unknown values -> original trimmed value
    - Unexpected pycountry failures (e.g., corrupted installation) ->
      log a warning and return original trimmed value (graceful degradation)
    """

    if raw_country is None:
        return None

    raw = str(raw_country).strip()
    if not raw:
        return None

    code_candidate = _COUNTRY_CODE_RE.sub("", raw).upper()
    candidates: list[str] = [raw]
    if code_candidate and code_candidate != raw:
        candidates.append(code_candidate)

    for candidate in candidates:
        try:
            country = pycountry.countries.get(name=candidate)
        except Exception as exc:
            logger.warning(
                "%s pycountry.get(name=%r) failed: %s: %s",
                NormalizationError.error_code,
                candidate,
                type(exc).__name__,
                exc,
            )
            return raw

        if country is not None:
            return country.name

        try:
            country = pycountry.countries.get(common_name=candidate)
        except Exception as exc:
            logger.warning(
                "%s pycountry.get(common_name=%r) failed: %s: %s",
                NormalizationError.error_code,
                candidate,
                type(exc).__name__,
                exc,
            )
            return raw

        if country is not None:
            return getattr(country, "name", candidate)

        try:
            country = pycountry.countries.get(alpha_2=candidate.upper())
        except Exception as exc:
            logger.warning(
                "%s pycountry.get(alpha_2=%r) failed: %s: %s",
                NormalizationError.error_code,
                candidate.upper(),
                type(exc).__name__,
                exc,
            )
            return raw

        if country is not None:
            return country.name

        try:
            country = pycountry.countries.get(alpha_3=candidate.upper())
        except Exception as exc:
            logger.warning(
                "%s pycountry.get(alpha_3=%r) failed: %s: %s",
                NormalizationError.error_code,
                candidate.upper(),
                type(exc).__name__,
                exc,
            )
            return raw

        if country is not None:
            return country.name

    for candidate in candidates:
        try:
            matches = pycountry.countries.search_fuzzy(candidate)
        except LookupError:
            continue
        except Exception as exc:
            logger.warning(
                "%s pycountry.search_fuzzy(%r) failed: %s: %s",
                NormalizationError.error_code,
                candidate,
                type(exc).__name__,
                exc,
            )
            return raw

        if matches:
            return matches[0].name  # type: ignore[attr-defined]

    return raw
