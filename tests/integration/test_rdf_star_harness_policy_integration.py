from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from scripts.quality import rdf_star_harness as harness


@dataclass
class _FakeResponse:
    status_code: int
    json_payload: dict[str, Any] | None = None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        if self.json_payload is None:
            raise RuntimeError("JSON payload is not available")
        return self.json_payload


class _FakeAdapter:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self._responses = responses
        self.calls: list[dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append(
            {
                "method": method,
                "url": url,
                "timeout": kwargs.get("timeout"),
                "headers": kwargs.get("headers"),
            }
        )
        if not self._responses:
            raise RuntimeError("No fake response configured")
        return self._responses.pop(0)


def test_optional_graphdb_uses_policy_adapter_and_preserves_result_shape(
    monkeypatch,
) -> None:
    query_adapter = _FakeAdapter(
        responses=[
            _FakeResponse(
                status_code=200,
                json_payload={"results": {"bindings": [{"count": {"value": "3"}}]}},
            ),
            _FakeResponse(status_code=200, json_payload={"boolean": True}),
        ]
    )
    clear_adapter = _FakeAdapter(responses=[_FakeResponse(status_code=204)])
    upload_adapter = _FakeAdapter(responses=[_FakeResponse(status_code=204)])

    def _build_adapter(operation_name: str) -> _FakeAdapter:
        if operation_name == "query":
            return query_adapter
        if operation_name == "clear_statements":
            return clear_adapter
        if operation_name == "upload_statements":
            return upload_adapter
        raise AssertionError(f"Unexpected operation: {operation_name}")

    monkeypatch.setattr(harness, "_build_graphdb_policy_adapter", _build_adapter)

    result = harness.check_optional_graphdb(
        graphdb_endpoint="http://localhost:7200",
        graphdb_repository="repo-test",
        graphdb_timeout=12.0,
        graphdb_clear_before_upload=True,
        graphdb_user="user",
        graphdb_password="pass",
        payload=b"@prefix ex: <http://example.org/> .",
        content_type="application/trig",
    )

    assert result.passed is True
    assert "triple_count=3" in result.detail
    assert "quoted_triple_ask=True" in result.detail
    assert "request_mode=policy_adapter" in result.detail

    assert clear_adapter.calls[0]["method"] == "DELETE"
    assert upload_adapter.calls[0]["method"] == "POST"
    assert len(query_adapter.calls) == 2
    assert query_adapter.calls[0]["method"] == "POST"


def test_optional_graphdb_falls_back_to_direct_requests_without_adapter(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        harness, "_build_graphdb_policy_adapter", lambda operation_name: None
    )

    delete_calls: list[dict[str, Any]] = []
    post_calls: list[dict[str, Any]] = []
    query_calls: list[str] = []

    def _fake_delete(url: str, **kwargs: Any) -> _FakeResponse:
        delete_calls.append({"url": url, "timeout": kwargs.get("timeout")})
        return _FakeResponse(status_code=204)

    def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        post_calls.append(
            {
                "url": url,
                "timeout": kwargs.get("timeout"),
                "headers": kwargs.get("headers"),
                "data": kwargs.get("data"),
            }
        )
        if kwargs.get("headers") == {"Content-Type": "application/trig"}:
            return _FakeResponse(status_code=204)

        query_payload = kwargs.get("data")
        if not isinstance(query_payload, dict):
            raise AssertionError("Expected query payload dict for GraphDB query request")

        query_text = query_payload.get("query", "")
        normalized_query = " ".join(query_text.split())
        query_calls.append(normalized_query)

        if "SELECT (COUNT(*) AS ?count)" in normalized_query:
            return _FakeResponse(
                status_code=200,
                json_payload={"results": {"bindings": [{"count": {"value": "2"}}]}},
            )
        if "<< ?s ?p ?o >> ?ap ?ao ." in normalized_query:
            return _FakeResponse(status_code=200, json_payload={"boolean": True})

        raise AssertionError(f"Unexpected query shape: {query_text}")

    monkeypatch.setattr(harness.requests, "delete", _fake_delete)
    monkeypatch.setattr(harness.requests, "post", _fake_post)

    result = harness.check_optional_graphdb(
        graphdb_endpoint="http://localhost:7200",
        graphdb_repository="repo-test",
        graphdb_timeout=9.0,
        graphdb_clear_before_upload=True,
        graphdb_user="user",
        graphdb_password="pass",
        payload=b"@prefix ex: <http://example.org/> .",
        content_type="application/trig",
    )

    assert result.passed is True
    assert "triple_count=2" in result.detail
    assert "quoted_triple_ask=True" in result.detail
    assert "request_mode=direct_requests" in result.detail
    assert len(delete_calls) == 1
    assert len(post_calls) == 3
    assert len(query_calls) == 2
    assert "SELECT (COUNT(*) AS ?count)" in query_calls[0]
    assert "<< ?s ?p ?o >> ?ap ?ao ." in query_calls[1]


def test_graphdb_policy_adapter_builder_uses_runtime_policy_resolution(
    monkeypatch,
) -> None:
    runtime_config = object()

    monkeypatch.setattr(
        harness,
        "_load_runtime_config_for_graphdb_policy",
        lambda: runtime_config,
    )

    adapter = harness._build_graphdb_policy_adapter("upload_statements")
    assert adapter is None


def test_optional_graphdb_requires_v6_semantic_contract_queries_to_pass(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        harness, "_build_graphdb_policy_adapter", lambda operation_name: None
    )

    semantic_query_labels: list[str] = []

    def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        if kwargs.get("headers") == {"Content-Type": "application/trig"}:
            return _FakeResponse(status_code=204)

        query_payload = kwargs.get("data")
        if not isinstance(query_payload, dict):
            raise AssertionError("Expected query payload dict for GraphDB query request")
        query_text = query_payload.get("query", "")
        normalized_query = " ".join(query_text.split())

        if "SELECT (COUNT(*) AS ?count)" in normalized_query:
            return _FakeResponse(
                status_code=200,
                json_payload={"results": {"bindings": [{"count": {"value": "8"}}]}},
            )

        if "<< ?s ?p ?o >> ?ap ?ao ." in normalized_query:
            return _FakeResponse(status_code=200, json_payload={"boolean": True})

        is_identifier_contract = (
            "<< exr:paper_test_001 skg:hasIdentifier skgr:doiScheme >>"
            in normalized_query
            and "skg:hasIdentifierValue ?value ." in normalized_query
        )
        if is_identifier_contract:
            semantic_query_labels.append("v6_identifier_contract")
            return _FakeResponse(status_code=200, json_payload={"boolean": True})

        is_topic_contract = (
            "<< exr:paper_test_001 skg:hasSourceTopic exr:topic_test_cs_lg >>"
            in normalized_query
            and "skg:sourceSystem ?src ;" in normalized_query
            and "skg:confidenceScore ?score ." in normalized_query
        )
        if is_topic_contract:
            semantic_query_labels.append("v6_topic_contract")
            return _FakeResponse(status_code=200, json_payload={"boolean": True})

        raise AssertionError(f"Unexpected semantic contract query: {query_text}")

    monkeypatch.setattr(harness.requests, "post", _fake_post)
    monkeypatch.setattr(harness.requests, "delete", lambda url, **kwargs: _FakeResponse(204))

    verification_queries = [
        (
            "v6_identifier_contract",
            """
            PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
            PREFIX skgr: <https://duyhxm.github.io/skg-ontology/resource/core/>
            PREFIX exr: <https://duyhxm.github.io/skg-ontology/resource/test/>
            ASK {
              << exr:paper_test_001 skg:hasIdentifier skgr:doiScheme >>
                skg:hasIdentifierValue ?value .
            }
            """,
        ),
        (
            "v6_topic_contract",
            """
            PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
            PREFIX exr: <https://duyhxm.github.io/skg-ontology/resource/test/>
            ASK {
              << exr:paper_test_001 skg:hasSourceTopic exr:topic_test_cs_lg >>
                skg:sourceSystem ?src ;
                skg:confidenceScore ?score .
            }
            """,
        ),
    ]

    result = harness.check_optional_graphdb(
        graphdb_endpoint="http://localhost:7200",
        graphdb_repository="repo-test",
        graphdb_timeout=10.0,
        graphdb_clear_before_upload=True,
        graphdb_user=None,
        graphdb_password=None,
        payload=b"@prefix ex: <http://example.org/> .",
        content_type="application/trig",
        verification_queries=verification_queries,
    )

    assert result.passed is True
    assert "contract_checks=v6_identifier_contract=True;v6_topic_contract=True" in result.detail
    assert semantic_query_labels == ["v6_identifier_contract", "v6_topic_contract"]


def test_optional_graphdb_fails_when_v6_contract_query_returns_false(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        harness, "_build_graphdb_policy_adapter", lambda operation_name: None
    )

    contract_queries_seen: list[str] = []

    def _fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        if kwargs.get("headers") == {"Content-Type": "application/trig"}:
            return _FakeResponse(status_code=204)

        query_payload = kwargs.get("data")
        if not isinstance(query_payload, dict):
            raise AssertionError("Expected query payload dict for GraphDB query request")
        query_text = query_payload.get("query", "")
        normalized_query = " ".join(query_text.split())

        if "SELECT (COUNT(*) AS ?count)" in normalized_query:
            return _FakeResponse(
                status_code=200,
                json_payload={"results": {"bindings": [{"count": {"value": "5"}}]}},
            )
        if "<< ?s ?p ?o >> ?ap ?ao ." in normalized_query:
            return _FakeResponse(status_code=200, json_payload={"boolean": True})

        contract_queries_seen.append(normalized_query)
        if "skg:confidenceScore ?score ." in normalized_query:
            return _FakeResponse(status_code=200, json_payload={"boolean": False})
        return _FakeResponse(status_code=200, json_payload={"boolean": True})

    monkeypatch.setattr(harness.requests, "post", _fake_post)
    monkeypatch.setattr(harness.requests, "delete", lambda url, **kwargs: _FakeResponse(204))

    verification_queries = [
        (
            "v6_identifier_contract",
            """
            PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
            PREFIX skgr: <https://duyhxm.github.io/skg-ontology/resource/core/>
            PREFIX exr: <https://duyhxm.github.io/skg-ontology/resource/test/>
            ASK {
              << exr:paper_test_001 skg:hasIdentifier skgr:doiScheme >>
                skg:hasIdentifierValue ?value .
            }
            """,
        ),
        (
            "v6_topic_contract",
            """
            PREFIX skg: <https://duyhxm.github.io/skg-ontology/core#>
            PREFIX exr: <https://duyhxm.github.io/skg-ontology/resource/test/>
            ASK {
              << exr:paper_test_001 skg:hasSourceTopic exr:topic_test_cs_lg >>
                skg:sourceSystem ?src ;
                skg:confidenceScore ?score .
            }
            """,
        ),
    ]

    result = harness.check_optional_graphdb(
        graphdb_endpoint="http://localhost:7200",
        graphdb_repository="repo-test",
        graphdb_timeout=10.0,
        graphdb_clear_before_upload=True,
        graphdb_user=None,
        graphdb_password=None,
        payload=b"@prefix ex: <http://example.org/> .",
        content_type="application/trig",
        verification_queries=verification_queries,
    )

    assert result.passed is False
    assert "contract_checks=v6_identifier_contract=True;v6_topic_contract=False" in result.detail
    assert len(contract_queries_seen) == 2
