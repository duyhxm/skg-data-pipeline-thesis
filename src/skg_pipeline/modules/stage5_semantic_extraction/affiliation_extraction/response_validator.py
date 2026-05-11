"""4-layer response validator for affiliation extraction output."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from skg_pipeline.contracts.models.enums import AffiliationConfidenceLevel
from skg_pipeline.modules.stage5_semantic_extraction.affiliation_extraction.response_schema import (
    AffiliationExtractionResponse,
)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_EXPECTED_TOP_LEVEL_KEYS = {"audit", "affiliations", "authors"}
_EXPECTED_AUDIT_KEYS = {"confidence", "audit_notes"}
_EXPECTED_AFFILIATION_KEYS = {"raw_string", "parsed"}
_EXPECTED_PARSED_KEYS = {
    "institution",
    "department",
    "laboratory",
    "city",
    "country",
    "state_region",
}
_EXPECTED_AUTHOR_KEYS = {"name", "email", "affiliation_id_refs"}
_VALID_CONFIDENCE_VALUES = {item.value for item in AffiliationConfidenceLevel}
_MAX_AFFILIATIONS = 50
_ALPHA_RE = re.compile(r"[a-zA-Z]")


class ValidationError(BaseModel):
    """Structured validator error used for retry and telemetry."""

    code: str
    path: str
    message: str
    severity: Literal["critical", "warning"] = Field(default="critical")


class ResponseValidator:
    """Validate raw LLM output with layered structural and semantic checks."""

    def validate(self, raw_response: str) -> tuple[AffiliationExtractionResponse | None, list[ValidationError]]:
        payload, layer1_errors = self._validate_layer1(raw_response)
        if layer1_errors:
            return None, layer1_errors

        assert payload is not None  # layer 1 guarantees object payload
        errors: list[ValidationError] = []
        errors.extend(self._validate_layer2(payload))
        errors.extend(self._validate_layer3(payload))
        errors.extend(self._validate_layer4(payload))

        has_critical = any(item.severity == "critical" for item in errors)
        if has_critical:
            return None, errors

        # Parse typed response only after critical validation passes.
        parsed = AffiliationExtractionResponse.model_validate(payload)
        return parsed, errors

    def format_errors_for_retry(self, errors: Sequence[ValidationError]) -> str:
        """Return deduplicated critical errors for fix-prompt injection."""

        dedup: dict[tuple[str, str], ValidationError] = {}
        for error in errors:
            if error.severity != "critical":
                continue
            key = (error.code, error.path)
            if key not in dedup:
                dedup[key] = error

        if not dedup:
            return ""

        lines = [
            f"- {error.code} at {error.path}: {error.message}"
            for error in dedup.values()
        ]
        return "\n".join(lines)

    def _validate_layer1(
        self, raw_response: str
    ) -> tuple[dict[str, object] | None, list[ValidationError]]:
        try:
            payload = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            return None, [
                ValidationError(
                    code="SYNTAX_ERROR",
                    path="$",
                    message=f"Invalid JSON syntax: {exc.msg}.",
                    severity="critical",
                )
            ]

        if not isinstance(payload, dict):
            return None, [
                ValidationError(
                    code="SCHEMA_VIOLATION",
                    path="$",
                    message="Top-level JSON payload must be an object.",
                    severity="critical",
                )
            ]

        payload_keys = set(payload.keys())
        if payload_keys != _EXPECTED_TOP_LEVEL_KEYS:
            return None, [
                ValidationError(
                    code="SCHEMA_VIOLATION",
                    path="$",
                    message=(
                        "Top-level keys must be exactly "
                        "['audit', 'affiliations', 'authors']."
                    ),
                    severity="critical",
                )
            ]

        return payload, []

    def _validate_layer2(self, payload: Mapping[str, object]) -> list[ValidationError]:
        errors: list[ValidationError] = []

        audit = payload.get("audit")
        if not isinstance(audit, dict):
            errors.append(
                ValidationError(
                    code="TYPE_ERROR",
                    path="audit",
                    message="Expected object.",
                    severity="critical",
                )
            )
        else:
            errors.extend(self._validate_audit(audit))

        affiliations = payload.get("affiliations")
        if not isinstance(affiliations, dict):
            errors.append(
                ValidationError(
                    code="TYPE_ERROR",
                    path="affiliations",
                    message="Expected object.",
                    severity="critical",
                )
            )
        else:
            if len(affiliations) > _MAX_AFFILIATIONS:
                errors.append(
                    ValidationError(
                        code="VALUE_ERROR",
                        path="affiliations",
                        message=(
                            f"Too many affiliations: {len(affiliations)} "
                            f"(max {_MAX_AFFILIATIONS})."
                        ),
                        severity="critical",
                    )
                )
            errors.extend(self._validate_affiliations_types(affiliations))

        authors = payload.get("authors")
        if not isinstance(authors, list):
            errors.append(
                ValidationError(
                    code="TYPE_ERROR",
                    path="authors",
                    message="Expected array.",
                    severity="critical",
                )
            )
        else:
            errors.extend(self._validate_authors_types(authors))

        return errors

    def _validate_layer3(self, payload: Mapping[str, object]) -> list[ValidationError]:
        errors: list[ValidationError] = []
        affiliations = payload.get("affiliations")
        authors = payload.get("authors")
        audit = payload.get("audit")

        if isinstance(affiliations, dict):
            errors.extend(self._validate_sequential_affiliation_keys(affiliations))

        if isinstance(affiliations, dict) and isinstance(authors, list):
            valid_keys = set(affiliations.keys())
            for author_index, author in enumerate(authors):
                if not isinstance(author, dict):
                    continue
                refs = author.get("affiliation_id_refs")
                if not isinstance(refs, list):
                    continue
                for ref in refs:
                    if isinstance(ref, str) and ref not in valid_keys:
                        errors.append(
                            ValidationError(
                                code="REFERENCE_ERROR",
                                path=f"authors[{author_index}].affiliation_id_refs",
                                message=f"Key '{ref}' does not exist in affiliations.",
                                severity="critical",
                            )
                        )

        if isinstance(authors, list) and len(authors) == 0:
            if isinstance(affiliations, dict) and len(affiliations) != 0:
                errors.append(
                    ValidationError(
                        code="STATE_ERROR",
                        path="affiliations",
                        message="When authors is empty, affiliations must also be empty.",
                        severity="critical",
                    )
                )

            if isinstance(audit, dict):
                confidence = audit.get("confidence")
                if confidence != AffiliationConfidenceLevel.LOW.value:
                    errors.append(
                        ValidationError(
                            code="STATE_ERROR",
                            path="audit.confidence",
                            message="When authors is empty, confidence must be 'Low'.",
                            severity="critical",
                        )
                    )

        return errors

    def _validate_layer4(self, payload: Mapping[str, object]) -> list[ValidationError]:
        errors: list[ValidationError] = []
        affiliations = payload.get("affiliations")
        authors = payload.get("authors")
        audit = payload.get("audit")

        if isinstance(affiliations, dict):
            errors.extend(self._check_affiliation_semantics(affiliations))
        if isinstance(authors, list):
            errors.extend(self._check_author_semantics(authors))
        if isinstance(audit, dict):
            errors.extend(self._check_audit_semantics(audit))

        return errors

    # ------------------------------------------------------------------
    # L4 helpers
    # ------------------------------------------------------------------

    def _check_affiliation_semantics(
        self, affiliations: Mapping[str, object]
    ) -> list[ValidationError]:
        errors: list[ValidationError] = []
        seen_raw: dict[str, str] = {}  # raw_string → first key (for duplicate detection)

        for aff_key, aff_value in affiliations.items():
            if not isinstance(aff_value, dict):
                continue

            aff_path = f"affiliations.{aff_key}"
            parsed = aff_value.get("parsed")
            raw_string = aff_value.get("raw_string")

            # --- Core fields missing (existing) ---
            if isinstance(parsed, dict):
                institution = parsed.get("institution")
                country = parsed.get("country")
                if institution is None and country is None:
                    errors.append(
                        ValidationError(
                            code="SEMANTIC_WARNING",
                            path=f"{aff_path}.parsed",
                            message="Both institution and country are missing.",
                            severity="warning",
                        )
                    )

            # --- Raw string truncated (existing) ---
            if isinstance(raw_string, str):
                stripped = raw_string.strip()
                if stripped.endswith("...") or len(stripped) < 10:
                    errors.append(
                        ValidationError(
                            code="FORMAT_WARNING",
                            path=f"{aff_path}.raw_string",
                            message="raw_string appears truncated or too short.",
                            severity="warning",
                        )
                    )
                # --- NEW: raw_string lacks alphabetic content ---
                if not _ALPHA_RE.search(stripped):
                    errors.append(
                        ValidationError(
                            code="FORMAT_WARNING",
                            path=f"{aff_path}.raw_string",
                            message="raw_string contains no alphabetic characters — possible noise.",
                            severity="warning",
                        )
                    )

            # --- NEW: duplicate raw_string detection ---
            if isinstance(raw_string, str) and raw_string.strip():
                normalized = raw_string.strip().lower()
                if normalized in seen_raw:
                    errors.append(
                        ValidationError(
                            code="SEMANTIC_WARNING",
                            path=aff_path,
                            message=(
                                f"Duplicate raw_string (also at affiliations.{seen_raw[normalized]})."
                            ),
                            severity="warning",
                        )
                    )
                else:
                    seen_raw[normalized] = aff_key

        return errors

    def _check_author_semantics(
        self, authors: Sequence[object]
    ) -> list[ValidationError]:
        errors: list[ValidationError] = []

        for index, author in enumerate(authors):
            if not isinstance(author, dict):
                continue
            refs = author.get("affiliation_id_refs")
            # --- NEW: empty affiliation_id_refs ---
            if isinstance(refs, list) and len(refs) == 0:
                errors.append(
                    ValidationError(
                        code="SEMANTIC_WARNING",
                        path=f"authors[{index}].affiliation_id_refs",
                        message="affiliation_id_refs is empty — author may be missing links.",
                        severity="warning",
                    )
                )

        return errors

    def _check_audit_semantics(
        self, audit: Mapping[str, object]
    ) -> list[ValidationError]:
        errors: list[ValidationError] = []

        confidence = audit.get("confidence")
        audit_notes = audit.get("audit_notes")
        # --- NEW: audit_notes missing when confidence is Low ---
        if (
            isinstance(confidence, str)
            and confidence == AffiliationConfidenceLevel.LOW.value
            and (audit_notes is None or (isinstance(audit_notes, str) and not audit_notes.strip()))
        ):
            errors.append(
                ValidationError(
                    code="SEMANTIC_WARNING",
                    path="audit.audit_notes",
                    message="audit_notes should explain why confidence is 'Low'.",
                    severity="warning",
                )
            )

        return errors

    def _validate_audit(self, audit: Mapping[str, object]) -> list[ValidationError]:
        errors: list[ValidationError] = []

        extra_keys = set(audit.keys()) - _EXPECTED_AUDIT_KEYS
        for key in sorted(extra_keys):
            errors.append(
                ValidationError(
                    code="SCHEMA_VIOLATION",
                    path=f"audit.{key}",
                    message="Unexpected field.",
                    severity="critical",
                )
            )

        confidence = audit.get("confidence")
        if not isinstance(confidence, str):
            errors.append(
                ValidationError(
                    code="TYPE_ERROR",
                    path="audit.confidence",
                    message="Expected string enum value.",
                    severity="critical",
                )
            )
        elif confidence not in _VALID_CONFIDENCE_VALUES:
            errors.append(
                ValidationError(
                    code="ENUM_ERROR",
                    path="audit.confidence",
                    message=(
                        f"Invalid value '{confidence}'. Allowed: "
                        f"{sorted(_VALID_CONFIDENCE_VALUES)}."
                    ),
                    severity="critical",
                )
            )

        audit_notes = audit.get("audit_notes")
        if audit_notes is not None and not isinstance(audit_notes, str):
            errors.append(
                ValidationError(
                    code="TYPE_ERROR",
                    path="audit.audit_notes",
                    message="Expected string or null.",
                    severity="critical",
                )
            )

        return errors

    def _validate_affiliations_types(self, affiliations: Mapping[str, object]) -> list[ValidationError]:
        errors: list[ValidationError] = []

        for aff_key, aff_value in affiliations.items():
            aff_path = f"affiliations.{aff_key}"
            if not isinstance(aff_value, dict):
                errors.append(
                    ValidationError(
                        code="TYPE_ERROR",
                        path=aff_path,
                        message="Expected object.",
                        severity="critical",
                    )
                )
                continue

            extra_keys = set(aff_value.keys()) - _EXPECTED_AFFILIATION_KEYS
            for key in sorted(extra_keys):
                errors.append(
                    ValidationError(
                        code="SCHEMA_VIOLATION",
                        path=f"{aff_path}.{key}",
                        message="Unexpected field.",
                        severity="critical",
                    )
                )

            raw_string = aff_value.get("raw_string")
            if not isinstance(raw_string, str):
                errors.append(
                    ValidationError(
                        code="TYPE_ERROR",
                        path=f"{aff_path}.raw_string",
                        message="Expected string.",
                        severity="critical",
                    )
                )
            elif not raw_string.strip():
                errors.append(
                    ValidationError(
                        code="VALUE_ERROR",
                        path=f"{aff_path}.raw_string",
                        message="Value must not be empty.",
                        severity="critical",
                    )
                )

            parsed = aff_value.get("parsed")
            if not isinstance(parsed, dict):
                errors.append(
                    ValidationError(
                        code="TYPE_ERROR",
                        path=f"{aff_path}.parsed",
                        message="Expected object.",
                        severity="critical",
                    )
                )
                continue

            extra_parsed_keys = set(parsed.keys()) - _EXPECTED_PARSED_KEYS
            for key in sorted(extra_parsed_keys):
                errors.append(
                    ValidationError(
                        code="SCHEMA_VIOLATION",
                        path=f"{aff_path}.parsed.{key}",
                        message="Unexpected field.",
                        severity="critical",
                    )
                )

            for parsed_key in _EXPECTED_PARSED_KEYS:
                parsed_value = parsed.get(parsed_key)
                if parsed_value is not None and not isinstance(parsed_value, str):
                    errors.append(
                        ValidationError(
                            code="TYPE_ERROR",
                            path=f"{aff_path}.parsed.{parsed_key}",
                            message="Expected string or null.",
                            severity="critical",
                        )
                    )

        return errors

    def _validate_authors_types(self, authors: Sequence[object]) -> list[ValidationError]:
        errors: list[ValidationError] = []

        for index, author in enumerate(authors):
            base_path = f"authors[{index}]"
            if not isinstance(author, dict):
                errors.append(
                    ValidationError(
                        code="TYPE_ERROR",
                        path=base_path,
                        message="Expected object.",
                        severity="critical",
                    )
                )
                continue

            extra_keys = set(author.keys()) - _EXPECTED_AUTHOR_KEYS
            for key in sorted(extra_keys):
                errors.append(
                    ValidationError(
                        code="SCHEMA_VIOLATION",
                        path=f"{base_path}.{key}",
                        message="Unexpected field.",
                        severity="critical",
                    )
                )

            name = author.get("name")
            if not isinstance(name, str):
                errors.append(
                    ValidationError(
                        code="TYPE_ERROR",
                        path=f"{base_path}.name",
                        message="Expected string.",
                        severity="critical",
                    )
                )
            elif not name.strip():
                errors.append(
                    ValidationError(
                        code="VALUE_ERROR",
                        path=f"{base_path}.name",
                        message="Value must not be empty.",
                        severity="critical",
                    )
                )

            email = author.get("email")
            if email is not None:
                if not isinstance(email, str):
                    errors.append(
                        ValidationError(
                            code="TYPE_ERROR",
                            path=f"{base_path}.email",
                            message="Expected string or null.",
                            severity="critical",
                        )
                    )
                elif not _EMAIL_RE.match(email):
                    errors.append(
                        ValidationError(
                            code="FORMAT_ERROR",
                            path=f"{base_path}.email",
                            message=f"Invalid email format '{email}'.",
                            severity="critical",
                        )
                    )

            refs = author.get("affiliation_id_refs")
            if not isinstance(refs, list):
                errors.append(
                    ValidationError(
                        code="TYPE_ERROR",
                        path=f"{base_path}.affiliation_id_refs",
                        message="Expected array of strings.",
                        severity="critical",
                    )
                )
                continue

            for ref_index, ref in enumerate(refs):
                if not isinstance(ref, str):
                    errors.append(
                        ValidationError(
                            code="TYPE_ERROR",
                            path=f"{base_path}.affiliation_id_refs[{ref_index}]",
                            message="Expected string.",
                            severity="critical",
                        )
                    )

        return errors

    def _validate_sequential_affiliation_keys(
        self, affiliations: Mapping[str, object]
    ) -> list[ValidationError]:
        errors: list[ValidationError] = []

        keys = list(affiliations.keys())
        if not keys:
            return errors

        if not all(key.isdigit() for key in keys):
            errors.append(
                ValidationError(
                    code="KEY_ERROR",
                    path="affiliations",
                    message="Affiliation keys must be numeric strings starting from '1'.",
                    severity="critical",
                )
            )
            return errors

        numeric_keys = sorted(int(key) for key in keys)
        expected_keys = list(range(1, len(keys) + 1))
        if numeric_keys != expected_keys:
            errors.append(
                ValidationError(
                    code="KEY_ERROR",
                    path="affiliations",
                    message=(
                        "Affiliation keys must be sequential without gaps: "
                        "['1', '2', ...]."
                    ),
                    severity="critical",
                )
            )

        return errors
