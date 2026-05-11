#!/usr/bin/env python3
"""
RDF-Star capability harness for local validation and optional GraphDB verification.

This script validates whether pyoxigraph + RDF-Star is ready for practical use in
this repository, and returns one verdict token:
- USE_RDF_STAR
- USE_STANDARD_RDF
- HYBRID_TRANSITION

Design goals:
- Deterministic, CI-friendly checks
- No GraphDB required for local validation
- Optional GraphDB online check when endpoint/repository are provided
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

DEFAULT_JSONL_FIXTURE = Path("tests/fixtures/rdf_star/sample_scholarly_records.jsonl")
DEFAULT_TTL_FIXTURE = Path("tests/fixtures/rdf_star/sample_quoted.ttl")
DEFAULT_SKG_TTLS_FIXTURE = Path("tests/fixtures/rdf_star/skg_ontology_smoke.ttls")
DEFAULT_OUTPUT_DIR = Path("tests/artifacts/rdf_star_harness")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VERDICT_RANK = {
    "USE_STANDARD_RDF": 0,
    "HYBRID_TRANSITION": 1,
    "USE_RDF_STAR": 2,
}


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    critical: bool = True
    skipped: bool = False


class PyoxigraphAdapter:
    """Small runtime adapter to avoid importing pyoxigraph at module import time."""

    def __init__(self) -> None:
        import pyoxigraph  # type: ignore

        self.module = pyoxigraph
        self.version = getattr(pyoxigraph, "__version__", "0.0.0")
        self.Store = pyoxigraph.Store
        self.RdfFormat = pyoxigraph.RdfFormat
        self.serialize = pyoxigraph.serialize


class HarnessError(RuntimeError):
    """Custom exception type for deterministic error handling."""


def parse_version(version: str) -> Tuple[int, int, int]:
    numbers = [int(part) for part in re.findall(r"\d+", version)]
    while len(numbers) < 3:
        numbers.append(0)
    return numbers[0], numbers[1], numbers[2]


def normalize_base_iri(base_iri: str) -> str:
    return base_iri.rstrip("/") + "/"


def slugify(value: Any, fallback: str) -> str:
    text = str(value or "").strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return slug or fallback


def iri(base_iri: str, category: str, identifier: Any) -> str:
    safe_id = slugify(identifier, f"{category}_unknown")
    return f"<{base_iri}{category}/{safe_id}>"


def escape_literal(value: Any) -> str:
    text = str(value)
    text = text.replace("\\", "\\\\")
    text = text.replace('"', '\\"')
    text = text.replace("\n", "\\n")
    return text


def to_decimal_lexical(value: Any) -> Optional[str]:
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None

    normalized = format(number.normalize(), "f")
    normalized = normalized.rstrip("0").rstrip(".") if "." in normalized else normalized
    return normalized or "0"


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise HarnessError(
                    f"Invalid JSONL at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(item, dict):
                raise HarnessError(
                    f"JSONL item at {path}:{line_number} must be an object"
                )
            records.append(item)
    return records


def _load_into_store(
    adapter: PyoxigraphAdapter,
    store: Any,
    data: bytes,
    rdf_format: Any,
    temp_dir: Path,
    ext: str,
) -> Optional[str]:
    """
    Tries multiple API call signatures because pyoxigraph signatures vary slightly
    across patch releases/distributions.
    """
    attempts = [
        lambda: store.load(data, format=rdf_format),
        lambda: store.load(data, rdf_format),
        lambda: store.load(input=data, format=rdf_format),
        lambda: store.load(io.BytesIO(data), format=rdf_format),
        lambda: store.load(io.BytesIO(data), rdf_format),
        lambda: store.load(input=io.BytesIO(data), format=rdf_format),
    ]

    temp_path = temp_dir / f"load_input.{ext}"
    temp_path.write_bytes(data)

    attempts.extend(
        [
            lambda: store.load(str(temp_path), format=rdf_format),
            lambda: store.load(str(temp_path), rdf_format),
            lambda: store.load(input=str(temp_path), format=rdf_format),
        ]
    )

    last_error = "unknown"
    for attempt in attempts:
        try:
            attempt()
            return None
        except Exception as exc:  # pragma: no cover - defensive fallback path
            last_error = f"{type(exc).__name__}: {exc}"

    return last_error


def _serialize_store(
    adapter: PyoxigraphAdapter, store: Any, rdf_format: Any
) -> Tuple[Optional[bytes], Optional[str]]:
    attempts = [
        lambda output: adapter.serialize(store, output=output, format=rdf_format),
        lambda output: adapter.serialize(store, output, rdf_format),
    ]

    last_error = "unknown"
    for attempt in attempts:
        output = io.BytesIO()
        try:
            attempt(output)
            payload = output.getvalue()
            if payload:
                return payload, None
            last_error = "serialization produced empty payload"
        except Exception as exc:  # pragma: no cover - defensive fallback path
            last_error = f"{type(exc).__name__}: {exc}"

    return None, last_error


def _ask_query(store: Any, query: str) -> Tuple[Optional[bool], Optional[str]]:
    try:
        result = store.query(query)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"

    if isinstance(result, bool):
        return result, None

    try:
        return bool(result), None
    except Exception as exc:  # pragma: no cover - defensive fallback path
        return None, f"Could not cast ASK result to bool: {type(exc).__name__}: {exc}"


def build_rdf_star_ttl(
    records: List[Dict[str, Any]], base_iri: str
) -> Tuple[str, Dict[str, int]]:
    base_iri = normalize_base_iri(base_iri)

    prefix_block = [
        f"@prefix ex: <{base_iri}> .",
        "@prefix dcterms: <http://purl.org/dc/terms/> .",
        "@prefix foaf: <http://xmlns.com/foaf/0.1/> .",
        "@prefix schema: <http://schema.org/> .",
        "@prefix cito: <http://purl.org/spar/cito/> .",
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .",
        "",
    ]

    lines: List[str] = []
    seen: set[str] = set()
    quoted_triple_signatures: set[str] = set()

    def add_line(statement: str) -> None:
        if statement in seen:
            return
        seen.add(statement)
        lines.append(statement)

    sorted_records = sorted(records, key=lambda item: str(item.get("paper_id") or ""))

    for record in sorted_records:
        paper_id = record.get("paper_id")
        if not paper_id:
            continue

        paper_uri = iri(base_iri, "paper", paper_id)
        add_line(f"{paper_uri} a ex:Paper .")

        title = record.get("title")
        if isinstance(title, str) and title.strip():
            add_line(f'{paper_uri} dcterms:title "{escape_literal(title)}" .')

        authors = record.get("authors") or []
        if isinstance(authors, list):
            sorted_authors = sorted(
                [author for author in authors if isinstance(author, dict)],
                key=lambda author: (
                    str(author.get("profile_id") or ""),
                    str(author.get("name") or ""),
                ),
            )
        else:
            sorted_authors = []

        for author in sorted_authors:
            author_id = author.get("profile_id") or author.get("name")
            if not author_id:
                continue

            author_uri = iri(base_iri, "author", author_id)
            add_line(f"{author_uri} a ex:Author .")
            add_line(f"{paper_uri} dcterms:creator {author_uri} .")

            author_name = author.get("name")
            if isinstance(author_name, str) and author_name.strip():
                add_line(f'{author_uri} foaf:name "{escape_literal(author_name)}" .')

            affiliations = author.get("affiliations") or []
            if isinstance(affiliations, list):
                sorted_affiliations = sorted(
                    [aff for aff in affiliations if isinstance(aff, dict)],
                    key=lambda aff: (
                        str(aff.get("id") or ""),
                        str(aff.get("name") or ""),
                    ),
                )
            else:
                sorted_affiliations = []

            for affiliation in sorted_affiliations:
                org_id = affiliation.get("id") or affiliation.get("name")
                if not org_id:
                    continue

                org_uri = iri(base_iri, "organization", org_id)
                add_line(f"{org_uri} a ex:Organization .")
                add_line(f"{author_uri} schema:affiliation {org_uri} .")

                org_name = affiliation.get("name")
                if isinstance(org_name, str) and org_name.strip():
                    add_line(f'{org_uri} foaf:name "{escape_literal(org_name)}" .')

                quoted = f"<< {author_uri} schema:affiliation {org_uri} >>"
                provenance = affiliation.get("provenance") or {}
                if not isinstance(provenance, dict):
                    provenance = {}

                confidence = to_decimal_lexical(provenance.get("match_confidence"))
                if confidence is not None:
                    add_line(
                        f'{quoted} ex:matchConfidence "{confidence}"^^xsd:decimal .'
                    )
                    quoted_triple_signatures.add(quoted)

                raw_string = provenance.get("raw_string_from_grobid")
                if isinstance(raw_string, str) and raw_string.strip():
                    add_line(f'{quoted} ex:rawString "{escape_literal(raw_string)}" .')
                    quoted_triple_signatures.add(quoted)

                source = affiliation.get("source")
                if isinstance(source, str) and source.strip():
                    add_line(
                        f'{quoted} ex:provenanceSource "{escape_literal(source)}" .'
                    )
                    quoted_triple_signatures.add(quoted)

        cited_references = record.get("cited_references") or []
        if isinstance(cited_references, list):
            sorted_references = sorted(
                [ref for ref in cited_references if isinstance(ref, dict)],
                key=lambda ref: str(
                    (ref.get("internal_citation") or {}).get("matched_paper_id") or ""
                ),
            )
        else:
            sorted_references = []

        for ref in sorted_references:
            internal = ref.get("internal_citation") or {}
            if not isinstance(internal, dict):
                continue

            matched_paper_id = internal.get("matched_paper_id")
            if not matched_paper_id:
                continue

            cited_paper_uri = iri(base_iri, "paper", matched_paper_id)
            add_line(f"{paper_uri} cito:cites {cited_paper_uri} .")

            quoted = f"<< {paper_uri} cito:cites {cited_paper_uri} >>"

            match_score = to_decimal_lexical(internal.get("match_score"))
            if match_score is not None:
                add_line(f'{quoted} ex:matchScore "{match_score}"^^xsd:decimal .')
                quoted_triple_signatures.add(quoted)

            validation_status = ref.get("validation_status")
            if isinstance(validation_status, str) and validation_status.strip():
                add_line(
                    f'{quoted} ex:validationStatus "{escape_literal(validation_status)}" .'
                )
                quoted_triple_signatures.add(quoted)

    output_lines = prefix_block + lines + [""]
    text = "\n".join(output_lines)

    stats = {
        "record_count": len(sorted_records),
        "statement_count": len(lines),
        "quoted_triple_count": len(quoted_triple_signatures),
    }
    return text, stats


def check_pyoxigraph_environment(adapter: Optional[PyoxigraphAdapter]) -> CheckResult:
    if adapter is None:
        return CheckResult(
            name="pyoxigraph_version_and_formats",
            passed=False,
            detail="pyoxigraph import failed; install project dependencies first",
        )

    version = adapter.version
    version_ok = parse_version(version) >= (0, 5, 0)
    format_names = sorted(name for name in dir(adapter.RdfFormat) if name.isupper())

    needed_formats = {"TURTLE", "TRIG", "N_QUADS"}
    missing = sorted(needed_formats - set(format_names))
    formats_ok = not missing

    passed = version_ok and formats_ok
    detail = (
        f"version={version}, formats={','.join(format_names)}, "
        f"missing_required={','.join(missing) if missing else 'none'}"
    )

    return CheckResult(
        name="pyoxigraph_version_and_formats", passed=passed, detail=detail
    )


def check_fixture_parse_load(
    adapter: Optional[PyoxigraphAdapter], ttl_fixture: Path, output_dir: Path
) -> Tuple[CheckResult, Optional[Any]]:
    if adapter is None:
        return (
            CheckResult(
                name="parse_load_turtle_star",
                passed=False,
                detail="pyoxigraph unavailable",
            ),
            None,
        )

    if not ttl_fixture.exists():
        return (
            CheckResult(
                name="parse_load_turtle_star",
                passed=False,
                detail=f"fixture missing: {ttl_fixture}",
            ),
            None,
        )

    data = ttl_fixture.read_bytes()
    if b"<<" not in data or b">>" not in data:
        return (
            CheckResult(
                name="parse_load_turtle_star",
                passed=False,
                detail="fixture does not contain quoted triple syntax",
            ),
            None,
        )

    store = adapter.Store()
    rdf_format = getattr(adapter.RdfFormat, "TURTLE", None)
    if rdf_format is None:
        return (
            CheckResult(
                name="parse_load_turtle_star",
                passed=False,
                detail="RdfFormat.TURTLE unavailable",
            ),
            None,
        )

    error = _load_into_store(adapter, store, data, rdf_format, output_dir, "ttl")
    if error is not None:
        return (
            CheckResult(
                name="parse_load_turtle_star",
                passed=False,
                detail=f"parse/load failed: {error}",
            ),
            None,
        )

    return (
        CheckResult(
            name="parse_load_turtle_star",
            passed=True,
            detail=f"loaded fixture {ttl_fixture}",
        ),
        store,
    )


def check_skg_ontology_smoke_queries(parsed_store: Optional[Any]) -> CheckResult:
    if parsed_store is None:
        return CheckResult(
            name="skg_ontology_smoke_queries",
            passed=False,
            detail="skipped because parse/load check failed",
        )

    queries = [
        (
            "identifier_edge_annotation",
            """
            PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
            PREFIX skgr: <https://duyhxm.github.io/skg-ontology/resource/core/>
            PREFIX exr: <https://duyhxm.github.io/skg-ontology/resource/test/>
            ASK {
              << exr:paper_test_001 skg:hasIdentifier skgr:doiScheme >>
                skg:hasIdentifierValue ?v .
            }
            """,
        ),
        (
            "topic_edge_annotation",
            """
            PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
            PREFIX exr: <https://duyhxm.github.io/skg-ontology/resource/test/>
            ASK {
              << exr:paper_test_001 skg:hasSourceTopic exr:topic_test_cs_lg >>
                skg:sourceSystem ?src ;
                skg:confidenceScore ?c .
            }
            """,
        ),
        (
            "author_affiliation_annotation",
            """
            PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
            PREFIX exr: <https://duyhxm.github.io/skg-ontology/resource/test/>
            ASK {
              << exr:paper_test_001 skg:hasAuthor exr:author_test_alice >>
                skg:affiliatedWith exr:org_test_ou .
            }
            """,
        ),
    ]

    failing: list[str] = []
    for name, query in queries:
        ok, error = _ask_query(parsed_store, query)
        if error is not None:
            return CheckResult(
                name="skg_ontology_smoke_queries",
                passed=False,
                detail=f"{name} query failed: {error}",
            )
        if not ok:
            failing.append(name)

    passed = not failing
    detail = "all_passed" if passed else f"failed={','.join(failing)}"
    return CheckResult(
        name="skg_ontology_smoke_queries",
        passed=passed,
        detail=detail,
        critical=False,
    )


def check_sparql_star_query(parsed_store: Optional[Any]) -> CheckResult:
    if parsed_store is None:
        return CheckResult(
            name="sparql_star_quoted_triple_query",
            passed=False,
            detail="skipped because parse/load check failed",
        )

    query = """
    PREFIX ex: <http://example.org/skg/>
    PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
    PREFIX schema: <https://schema.org/>
    ASK {
      << ex:author_alice schema:affiliation ex:org_ou >> skg:confidenceScore ?conf .
    }
    """

    is_true, error = _ask_query(parsed_store, query)
    if error is not None:
        return CheckResult(
            name="sparql_star_quoted_triple_query",
            passed=False,
            detail=f"query failed: {error}",
        )

    return CheckResult(
        name="sparql_star_quoted_triple_query",
        passed=bool(is_true),
        detail=f"ASK result={is_true}",
    )


def check_jsonl_conversion(
    adapter: Optional[PyoxigraphAdapter],
    jsonl_path: Path,
    output_dir: Path,
    base_iri: str,
) -> Tuple[CheckResult, Optional[Any], Optional[Path]]:
    if adapter is None:
        return (
            CheckResult(
                name="jsonl_to_rdf_star_conversion",
                passed=False,
                detail="pyoxigraph unavailable",
            ),
            None,
            None,
        )

    if not jsonl_path.exists():
        return (
            CheckResult(
                name="jsonl_to_rdf_star_conversion",
                passed=False,
                detail=f"jsonl fixture missing: {jsonl_path}",
            ),
            None,
            None,
        )

    try:
        records = read_jsonl(jsonl_path)
    except HarnessError as exc:
        return (
            CheckResult(
                name="jsonl_to_rdf_star_conversion",
                passed=False,
                detail=str(exc),
            ),
            None,
            None,
        )

    ttl_text, stats = build_rdf_star_ttl(records, base_iri=base_iri)
    ttl_path = output_dir / "converted_rdf_star.ttl"
    ttl_path.write_text(ttl_text, encoding="utf-8")

    store = adapter.Store()
    rdf_format = getattr(adapter.RdfFormat, "TURTLE", None)
    if rdf_format is None:
        return (
            CheckResult(
                name="jsonl_to_rdf_star_conversion",
                passed=False,
                detail="RdfFormat.TURTLE unavailable",
            ),
            None,
            ttl_path,
        )

    error = _load_into_store(
        adapter, store, ttl_text.encode("utf-8"), rdf_format, output_dir, "ttl"
    )
    if error is not None:
        return (
            CheckResult(
                name="jsonl_to_rdf_star_conversion",
                passed=False,
                detail=f"generated Turtle-star failed to parse: {error}",
            ),
            None,
            ttl_path,
        )

    if stats["quoted_triple_count"] <= 0:
        return (
            CheckResult(
                name="jsonl_to_rdf_star_conversion",
                passed=False,
                detail="no quoted-triple assertions were generated from JSONL",
            ),
            None,
            ttl_path,
        )

    ask_any_quoted = """
    ASK {
      << ?s ?p ?o >> ?ap ?ao .
    }
    """
    ask_value, ask_error = _ask_query(store, ask_any_quoted)
    if ask_error is not None:
        return (
            CheckResult(
                name="jsonl_to_rdf_star_conversion",
                passed=False,
                detail=f"post-conversion SPARQL-star query failed: {ask_error}",
            ),
            None,
            ttl_path,
        )

    passed = bool(ask_value)
    detail = (
        f"records={stats['record_count']}, statements={stats['statement_count']}, "
        f"quoted_triples={stats['quoted_triple_count']}, ask_quoted={ask_value}, output={ttl_path}"
    )
    return (
        CheckResult(
            name="jsonl_to_rdf_star_conversion",
            passed=passed,
            detail=detail,
        ),
        store,
        ttl_path,
    )


def check_serialization_for_graphdb_ingest(
    adapter: Optional[PyoxigraphAdapter],
    converted_store: Optional[Any],
    output_dir: Path,
) -> Tuple[
    CheckResult, Optional[bytes], Optional[bytes], Optional[Path], Optional[Path]
]:
    if adapter is None:
        return (
            CheckResult(
                name="serialization_trig_nquads_roundtrip",
                passed=False,
                detail="pyoxigraph unavailable",
            ),
            None,
            None,
            None,
            None,
        )

    if converted_store is None:
        return (
            CheckResult(
                name="serialization_trig_nquads_roundtrip",
                passed=False,
                detail="skipped because conversion check failed",
            ),
            None,
            None,
            None,
            None,
        )

    trigstar_format = getattr(adapter.RdfFormat, "TRIGSTAR", None)
    trig_format = getattr(adapter.RdfFormat, "TRIG", None)
    nquads_format = getattr(adapter.RdfFormat, "N_QUADS", None)
    if (trigstar_format is None and trig_format is None) or nquads_format is None:
        return (
            CheckResult(
                name="serialization_trig_nquads_roundtrip",
                passed=False,
                detail="RdfFormat.TRIGSTAR/TRIG or RdfFormat.N_QUADS unavailable",
            ),
            None,
            None,
            None,
            None,
        )

    preferred_trig_format = trigstar_format or trig_format
    preferred_trig_ext = "trigs" if trigstar_format is not None else "trig"
    preferred_trig_label = "TRIGSTAR" if trigstar_format is not None else "TRIG"

    trig_payload, trig_error = _serialize_store(
        adapter, converted_store, preferred_trig_format
    )
    if trig_payload is None:
        return (
            CheckResult(
                name="serialization_trig_nquads_roundtrip",
                passed=False,
                detail=f"{preferred_trig_label} serialization failed: {trig_error}",
            ),
            None,
            None,
            None,
            None,
        )

    nquads_payload, nquads_error = _serialize_store(
        adapter, converted_store, nquads_format
    )
    if nquads_payload is None:
        return (
            CheckResult(
                name="serialization_trig_nquads_roundtrip",
                passed=False,
                detail=f"N-Quads serialization failed: {nquads_error}",
            ),
            None,
            None,
            None,
            None,
        )

    trig_path = output_dir / f"converted_rdf_star.{preferred_trig_ext}"
    nquads_path = output_dir / "converted_rdf_star.nq"
    trig_path.write_bytes(trig_payload)
    nquads_path.write_bytes(nquads_payload)

    if len(trig_payload) == 0 or len(nquads_payload) == 0:
        return (
            CheckResult(
                name="serialization_trig_nquads_roundtrip",
                passed=False,
                detail="serialized payload is empty",
            ),
            trig_payload,
            nquads_payload,
            trig_path,
            nquads_path,
        )

    trig_store = adapter.Store()
    trig_load_error = _load_into_store(
        adapter,
        trig_store,
        trig_payload,
        preferred_trig_format,
        output_dir,
        preferred_trig_ext,
    )
    if trig_load_error is not None:
        return (
            CheckResult(
                name="serialization_trig_nquads_roundtrip",
                passed=False,
                detail=f"{preferred_trig_label} roundtrip parse failed: {trig_load_error}",
            ),
            trig_payload,
            nquads_payload,
            trig_path,
            nquads_path,
        )

    nquads_store = adapter.Store()
    nq_load_error = _load_into_store(
        adapter, nquads_store, nquads_payload, nquads_format, output_dir, "nq"
    )
    if nq_load_error is not None:
        return (
            CheckResult(
                name="serialization_trig_nquads_roundtrip",
                passed=False,
                detail=f"N-Quads roundtrip parse failed: {nq_load_error}",
            ),
            trig_payload,
            nquads_payload,
            trig_path,
            nquads_path,
        )

    ask_any_quoted = """
    ASK {
      << ?s ?p ?o >> ?ap ?ao .
    }
    """
    trig_ask, trig_ask_error = _ask_query(trig_store, ask_any_quoted)
    nq_ask, nq_ask_error = _ask_query(nquads_store, ask_any_quoted)

    if trig_ask_error is not None:
        return (
            CheckResult(
                name="serialization_trig_nquads_roundtrip",
                passed=False,
                detail=f"TriG ASK query failed after roundtrip: {trig_ask_error}",
            ),
            trig_payload,
            nquads_payload,
            trig_path,
            nquads_path,
        )

    if nq_ask_error is not None:
        return (
            CheckResult(
                name="serialization_trig_nquads_roundtrip",
                passed=False,
                detail=f"N-Quads ASK query failed after roundtrip: {nq_ask_error}",
            ),
            trig_payload,
            nquads_payload,
            trig_path,
            nquads_path,
        )

    passed = bool(trig_ask) and bool(nq_ask)
    detail = (
        f"{preferred_trig_label.lower()}_bytes={len(trig_payload)}, "
        f"nquads_bytes={len(nquads_payload)}, "
        f"{preferred_trig_label.lower()}_quoted={trig_ask}, nquads_quoted={nq_ask}, "
        f"{preferred_trig_label.lower()}={trig_path}, nquads={nquads_path}"
    )

    return (
        CheckResult(
            name="serialization_trig_nquads_roundtrip",
            passed=passed,
            detail=detail,
        ),
        trig_payload,
        nquads_payload,
        trig_path,
        nquads_path,
    )


def _query_graphdb_json(
    query_url: str,
    query: str,
    timeout: float,
    auth: Optional[Tuple[str, str]],
    request_adapter: Any | None = None,
) -> Dict[str, Any]:
    if request_adapter is not None:
        response = request_adapter.request(
            "POST",
            query_url,
            data={"query": query},
            headers={"Accept": "application/sparql-results+json"},
            timeout=timeout,
            auth=auth,
        )
    else:
        response = requests.post(
            query_url,
            data={"query": query},
            headers={"Accept": "application/sparql-results+json"},
            timeout=timeout,
            auth=auth,
        )
    response.raise_for_status()
    return response.json()


@lru_cache(maxsize=1)
def _load_runtime_config_for_graphdb_policy() -> Any | None:
    try:
        from skg_pipeline.config.loader import load_runtime_config

        return load_runtime_config()
    except Exception:
        return None


def _build_graphdb_policy_adapter(operation_name: str) -> Any | None:
    runtime_config = _load_runtime_config_for_graphdb_policy()
    if runtime_config is None:
        return None

    try:
        from skg_pipeline.infrastructure.connectors.requests_policy_adapter import (
            build_requests_policy_adapter_for_runtime,
        )

        return build_requests_policy_adapter_for_runtime(
            runtime_config=runtime_config,
            service_name="graphdb",
            operation_name=operation_name,
        )
    except Exception:
        return None


def check_optional_graphdb(
    graphdb_endpoint: Optional[str],
    graphdb_repository: Optional[str],
    graphdb_timeout: float,
    graphdb_clear_before_upload: bool,
    graphdb_user: Optional[str],
    graphdb_password: Optional[str],
    payload: Optional[bytes],
    content_type: str,
    verification_queries: Optional[List[Tuple[str, str]]] = None,
) -> CheckResult:
    if not graphdb_endpoint or not graphdb_repository:
        return CheckResult(
            name="optional_graphdb_upload_query",
            passed=False,
            detail="not executed (provide --graphdb-endpoint and --graphdb-repository)",
            critical=False,
            skipped=True,
        )

    if payload is None:
        return CheckResult(
            name="optional_graphdb_upload_query",
            passed=False,
            detail="upload payload unavailable",
            critical=False,
            skipped=False,
        )

    endpoint = graphdb_endpoint.rstrip("/")
    query_url = f"{endpoint}/repositories/{graphdb_repository}"
    statements_url = f"{endpoint}/repositories/{graphdb_repository}/statements"

    auth: Optional[Tuple[str, str]] = None
    if graphdb_user:
        auth = (graphdb_user, graphdb_password or "")

    try:
        query_adapter = _build_graphdb_policy_adapter("query")
        clear_adapter = _build_graphdb_policy_adapter("clear_statements")
        upload_adapter = _build_graphdb_policy_adapter("upload_statements")

        # Best-effort normalization for ingest when a producer emits RDF4J-style
        # embedded triple surface syntax (e.g., `<<(... )>>`).
        normalized_payload = payload.replace(b"<<(", b"<<").replace(b")>>", b">>")

        if graphdb_clear_before_upload:
            if clear_adapter is not None:
                clear_response = clear_adapter.request(
                    "DELETE",
                    statements_url,
                    timeout=graphdb_timeout,
                    auth=auth,
                )
            else:
                clear_response = requests.delete(
                    statements_url,
                    timeout=graphdb_timeout,
                    auth=auth,
                )
            if clear_response.status_code not in (200, 202, 204):
                return CheckResult(
                    name="optional_graphdb_upload_query",
                    passed=False,
                    detail=f"clear before upload failed with HTTP {clear_response.status_code}",
                    critical=False,
                )

        if upload_adapter is not None:
            upload_response = upload_adapter.request(
                "POST",
                statements_url,
                headers={"Content-Type": content_type},
                data=normalized_payload,
                timeout=graphdb_timeout,
                auth=auth,
            )
        else:
            upload_response = requests.post(
                statements_url,
                headers={"Content-Type": content_type},
                data=normalized_payload,
                timeout=graphdb_timeout,
                auth=auth,
            )
        upload_response.raise_for_status()

        count_query = """
        SELECT (COUNT(*) AS ?count)
        WHERE { ?s ?p ?o . }
        """
        count_json = _query_graphdb_json(
            query_url,
            count_query,
            graphdb_timeout,
            auth,
            request_adapter=query_adapter,
        )
        bindings = count_json.get("results", {}).get("bindings", [])
        if not bindings:
            return CheckResult(
                name="optional_graphdb_upload_query",
                passed=False,
                detail="GraphDB count query returned no bindings",
                critical=False,
            )

        triple_count = int(bindings[0]["count"]["value"])

        ask_any_quoted_query = """
        ASK {
          << ?s ?p ?o >> ?ap ?ao .
        }
        """
        ask_any_quoted_json = _query_graphdb_json(
            query_url,
            ask_any_quoted_query,
            graphdb_timeout,
            auth,
            request_adapter=query_adapter,
        )
        ask_any_quoted_result = bool(ask_any_quoted_json.get("boolean", False))

        contract_results: list[str] = []
        contract_ok = True
        if verification_queries:
            for name, query in verification_queries:
                json_payload = _query_graphdb_json(
                    query_url,
                    query,
                    graphdb_timeout,
                    auth,
                    request_adapter=query_adapter,
                )
                ok = bool(json_payload.get("boolean", False))
                contract_results.append(f"{name}={ok}")
                contract_ok = contract_ok and ok

        passed = triple_count > 0 and ask_any_quoted_result and contract_ok
        adapter_mode = (
            "policy_adapter"
            if query_adapter is not None
            or clear_adapter is not None
            or upload_adapter is not None
            else "direct_requests"
        )
        contract_detail = (
            f", contract_checks={';'.join(contract_results)}" if contract_results else ""
        )
        detail = (
            f"uploaded_bytes={len(normalized_payload)}, content_type={content_type}, "
            f"triple_count={triple_count}, quoted_triple_ask={ask_any_quoted_result}, "
            f"request_mode={adapter_mode}{contract_detail}"
        )

        return CheckResult(
            name="optional_graphdb_upload_query",
            passed=passed,
            detail=detail,
            critical=False,
        )
    except requests.RequestException as exc:
        response = getattr(exc, "response", None)
        response_detail = ""
        if response is not None:
            snippet = (response.text or "").strip()
            if len(snippet) > 800:
                snippet = snippet[:800] + "…"
            response_detail = (
                f" status_code={response.status_code} reason={response.reason} body={snippet}"
            )
        return CheckResult(
            name="optional_graphdb_upload_query",
            passed=False,
            detail=f"GraphDB request failed: {type(exc).__name__}: {exc}{response_detail}",
            critical=False,
        )
    except (ValueError, KeyError, TypeError) as exc:
        return CheckResult(
            name="optional_graphdb_upload_query",
            passed=False,
            detail=f"GraphDB response parse failed: {type(exc).__name__}: {exc}",
            critical=False,
        )


def decide_verdict(results: Dict[str, CheckResult]) -> Tuple[str, str, Dict[str, Any]]:
    env_ok = results["pyoxigraph_version_and_formats"].passed
    parse_ok = results["parse_load_turtle_star"].passed
    sparql_ok = results["sparql_star_quoted_triple_query"].passed
    conversion_ok = results["jsonl_to_rdf_star_conversion"].passed
    serialization_ok = results["serialization_trig_nquads_roundtrip"].passed

    graphdb_result = results["optional_graphdb_upload_query"]
    graphdb_executed = not graphdb_result.skipped

    local_core = [env_ok, parse_ok, sparql_ok, conversion_ok, serialization_ok]
    local_pass_count = sum(1 for value in local_core if value)
    local_total = len(local_core)
    local_ratio = local_pass_count / local_total

    # Objective thresholds:
    # - USE_RDF_STAR: 100% local core checks pass and GraphDB passes if executed.
    # - HYBRID_TRANSITION: at least 60% local core pass + parser/query/conversion pass,
    #   OR all local checks pass but GraphDB fails.
    # - USE_STANDARD_RDF: otherwise.
    if local_pass_count == local_total and (
        not graphdb_executed or graphdb_result.passed
    ):
        verdict = "USE_RDF_STAR"
        rationale = (
            "All local RDF-Star checks passed; optional GraphDB check is "
            "passing or not requested."
        )
    elif (parse_ok and sparql_ok and conversion_ok and local_ratio >= 0.60) or (
        local_pass_count == local_total
        and graphdb_executed
        and not graphdb_result.passed
    ):
        verdict = "HYBRID_TRANSITION"
        rationale = (
            "RDF-Star is locally viable but not fully proven for end-to-end "
            "ingest in this environment."
        )
    else:
        verdict = "USE_STANDARD_RDF"
        rationale = (
            "Core RDF-Star capability is insufficient; standard "
            "RDF/reification is safer now."
        )

    metrics = {
        "local_core_pass_count": local_pass_count,
        "local_core_total": local_total,
        "local_core_ratio": round(local_ratio, 3),
        "graphdb_executed": graphdb_executed,
        "graphdb_passed": graphdb_result.passed if graphdb_executed else None,
    }
    return verdict, rationale, metrics


def print_check(check: CheckResult) -> None:
    if check.skipped:
        status = "SKIP"
    else:
        status = "PASS" if check.passed else "FAIL"
    print(f"[{status}] {check.name}: {check.detail}")


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RDF-Star validation harness for pyoxigraph and optional GraphDB.",
    )

    parser.add_argument(
        "--jsonl",
        type=Path,
        default=DEFAULT_JSONL_FIXTURE,
        help="Sample JSONL input for conversion test",
    )
    parser.add_argument(
        "--quoted-ttl",
        type=Path,
        default=DEFAULT_TTL_FIXTURE,
        help="Turtle-star fixture containing quoted triples",
    )
    parser.add_argument(
        "--skg-quoted-ttls",
        type=Path,
        default=DEFAULT_SKG_TTLS_FIXTURE,
        help="RDF-star Turtle-star fixture aligned with SKG ontology contract",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write generated artifacts",
    )
    parser.add_argument(
        "--base-iri",
        default="http://example.org/skg/",
        help="Base IRI used while generating RDF-star from JSONL",
    )

    parser.add_argument(
        "--graphdb-endpoint",
        default=None,
        help="GraphDB endpoint, e.g. http://localhost:7200",
    )
    parser.add_argument(
        "--graphdb-repository", default=None, help="GraphDB repository id"
    )
    parser.add_argument(
        "--graphdb-clear-before-upload",
        action="store_true",
        help="Clear repository before upload",
    )
    parser.add_argument(
        "--graphdb-timeout",
        type=float,
        default=20.0,
        help="HTTP timeout (seconds) for GraphDB requests",
    )
    parser.add_argument(
        "--graphdb-user", default=None, help="Optional GraphDB username"
    )
    parser.add_argument(
        "--graphdb-password", default=None, help="Optional GraphDB password"
    )
    parser.add_argument(
        "--graphdb-password-env",
        default="GRAPHDB_PASSWORD",
        help="Read GraphDB password from this env var when --graphdb-password is not provided",
    )

    parser.add_argument(
        "--min-verdict",
        choices=sorted(VERDICT_RANK.keys()),
        default="USE_STANDARD_RDF",
        help="Fail with exit code 1 when final verdict ranks lower than this threshold",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write machine-readable JSON report",
    )

    return parser.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    graphdb_password = args.graphdb_password
    if not graphdb_password and args.graphdb_password_env:
        graphdb_password = os.getenv(args.graphdb_password_env)

    adapter: Optional[PyoxigraphAdapter]
    try:
        adapter = PyoxigraphAdapter()
    except Exception:
        adapter = None

    results: Dict[str, CheckResult] = {}

    env_result = check_pyoxigraph_environment(adapter)
    results[env_result.name] = env_result

    parse_result, parsed_store = check_fixture_parse_load(
        adapter, args.quoted_ttl, args.output_dir
    )
    results[parse_result.name] = parse_result

    sparql_result = check_sparql_star_query(parsed_store)
    results[sparql_result.name] = sparql_result

    skg_parse_result, skg_store = check_fixture_parse_load(
        adapter, args.skg_quoted_ttls, args.output_dir
    )
    skg_parse_result.name = "parse_load_skg_turtle_star"
    results[skg_parse_result.name] = skg_parse_result

    skg_smoke_result = check_skg_ontology_smoke_queries(skg_store)
    results[skg_smoke_result.name] = skg_smoke_result

    conversion_result, converted_store, ttl_output = check_jsonl_conversion(
        adapter=adapter,
        jsonl_path=args.jsonl,
        output_dir=args.output_dir,
        base_iri=args.base_iri,
    )
    results[conversion_result.name] = conversion_result

    serialization_result, trig_payload, _, trig_path, nquads_path = (
        check_serialization_for_graphdb_ingest(
            adapter=adapter,
            converted_store=converted_store,
            output_dir=args.output_dir,
        )
    )
    results[serialization_result.name] = serialization_result

    upload_content_type = (
        "application/x-trigstar"
        if trig_path and trig_path.suffix == ".trigs"
        else "text/x-turtlestar"
    )
    upload_payload = None
    if trig_path and trig_path.suffix == ".trigs" and trig_payload is not None:
        upload_payload = trig_payload
    elif ttl_output is not None and ttl_output.exists():
        converted_bytes = ttl_output.read_bytes()
        skg_bytes = (
            args.skg_quoted_ttls.read_bytes()
            if args.skg_quoted_ttls and args.skg_quoted_ttls.exists()
            else b""
        )
        if skg_bytes:
            upload_payload = skg_bytes.rstrip() + b"\n\n" + converted_bytes.lstrip()
        else:
            upload_payload = converted_bytes
    skg_contract_queries: list[tuple[str, str]] = [
        (
            "skg_identifier",
            """
            PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
            PREFIX skgr: <https://duyhxm.github.io/skg-ontology/resource/core/>
            PREFIX exr: <https://duyhxm.github.io/skg-ontology/resource/test/>
            ASK {
              << exr:paper_test_001 skg:hasIdentifier skgr:doiScheme >>
                skg:hasIdentifierValue ?v .
            }
            """,
        ),
        (
            "skg_topic",
            """
            PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
            PREFIX exr: <https://duyhxm.github.io/skg-ontology/resource/test/>
            ASK {
              << exr:paper_test_001 skg:hasSourceTopic exr:topic_test_cs_lg >>
                skg:sourceSystem ?src ;
                skg:confidenceScore ?c .
            }
            """,
        ),
        (
            "skg_author_affiliation",
            """
            PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
            PREFIX exr: <https://duyhxm.github.io/skg-ontology/resource/test/>
            ASK {
              << exr:paper_test_001 skg:hasAuthor exr:author_test_alice >>
                skg:affiliatedWith exr:org_test_ou .
            }
            """,
        ),
    ]

    graphdb_result = check_optional_graphdb(
        graphdb_endpoint=args.graphdb_endpoint,
        graphdb_repository=args.graphdb_repository,
        graphdb_timeout=args.graphdb_timeout,
        graphdb_clear_before_upload=args.graphdb_clear_before_upload,
        graphdb_user=args.graphdb_user,
        graphdb_password=graphdb_password,
        payload=upload_payload,
        content_type=upload_content_type,
        verification_queries=skg_contract_queries,
    )
    results[graphdb_result.name] = graphdb_result

    print("RDF-Star Harness Results")
    print("========================")
    for check_name in [
        "pyoxigraph_version_and_formats",
        "parse_load_turtle_star",
        "sparql_star_quoted_triple_query",
        "parse_load_skg_turtle_star",
        "skg_ontology_smoke_queries",
        "jsonl_to_rdf_star_conversion",
        "serialization_trig_nquads_roundtrip",
        "optional_graphdb_upload_query",
    ]:
        print_check(results[check_name])

    verdict, rationale, metrics = decide_verdict(results)
    print("")
    print(f"VERDICT: {verdict}")
    print(f"RATIONALE: {rationale}")
    print(f"METRICS: {json.dumps(metrics, sort_keys=True)}")

    if ttl_output:
        print(f"ARTIFACT: generated_ttl={ttl_output}")
    if trig_path:
        print(f"ARTIFACT: generated_trig={trig_path}")
    if nquads_path:
        print(f"ARTIFACT: generated_nquads={nquads_path}")

    threshold_ok = VERDICT_RANK[verdict] >= VERDICT_RANK[args.min_verdict]
    threshold_status = "PASS" if threshold_ok else "FAIL"
    print(f"THRESHOLD_CHECK: {threshold_status} (min_verdict={args.min_verdict})")

    if args.report_json:
        report_payload = {
            "checks": [
                asdict(results[name])
                for name in [
                    "pyoxigraph_version_and_formats",
                    "parse_load_turtle_star",
                    "sparql_star_quoted_triple_query",
                    "jsonl_to_rdf_star_conversion",
                    "serialization_trig_nquads_roundtrip",
                    "optional_graphdb_upload_query",
                ]
            ],
            "verdict": verdict,
            "rationale": rationale,
            "metrics": metrics,
            "min_verdict": args.min_verdict,
            "threshold_passed": threshold_ok,
        }
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(report_payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(f"REPORT: {args.report_json}")

    return 0 if threshold_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
