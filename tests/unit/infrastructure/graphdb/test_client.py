"""Unit tests for ``GraphDbClient`` (httpx adapter).

Tests cover all public methods of the client, including happy paths,
error paths, edge cases, configuration scenarios, and network-failure
translation to the ``GraphDbError`` hierarchy.

See ``docs/designs/pipelines/06-graph-export/modules/graphdb-loader.md``
§11.1 for the full test matrix.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from skg_pipeline.infrastructure.graphdb.client import GraphDbClient
from skg_pipeline.infrastructure.graphdb.errors import (
    GraphDbConnectionError,
    GraphDbLoadError,
    GraphDbQueryError,
    GraphDbRepositoryError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_httpx_client():
    """Patch ``httpx.Client`` used inside ``GraphDbClient.__init__``.

    Yields a tuple ``(client_instance, mock_class)`` so tests can configure
    return values on the instance *and* assert constructor call arguments
    on the class.
    """
    with patch("skg_pipeline.infrastructure.graphdb.client.httpx.Client") as mock:
        client_instance = MagicMock()
        mock.return_value = client_instance
        yield client_instance, mock


@pytest.fixture
def graphdb_client(mock_httpx_client: tuple[MagicMock, MagicMock]) -> GraphDbClient:
    """Construct a ``GraphDbClient`` with mocked HTTP transport."""
    client_instance, _mock_class = mock_httpx_client
    return GraphDbClient(endpoint_url="http://localhost:7200")


# ---------------------------------------------------------------------------
# Helper to build a success-response mock
# ---------------------------------------------------------------------------


def _success_response(status_code: int = 200, json_data: list | None = None, text: str = ""):
    """Return a ``MagicMock`` shaped like a successful ``httpx.Response``."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.is_success = status_code < 400
    if json_data is not None:
        resp.json.return_value = json_data
    resp.text = text
    return resp


def _error_response(status_code: int, text: str = "Error"):
    """Return a ``MagicMock`` shaped like an error ``httpx.Response``."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.is_success = False
    resp.text = text
    return resp


# ===================================================================
# Test cases — repository_exists
# ===================================================================


class TestRepositoryExists:
    """GraphDbClient.repository_exists()"""

    def test_repository_exists_returns_true(
        self, graphdb_client: GraphDbClient, mock_httpx_client: tuple[MagicMock, MagicMock]
    ) -> None:
        """GET /rest/repositories/test-repo returns 200 → True."""
        client_instance, _mock_class = mock_httpx_client
        client_instance.get.return_value = _success_response(status_code=200)

        result = graphdb_client.repository_exists("test-repo")

        assert result is True
        client_instance.get.assert_called_once_with("/rest/repositories/test-repo")

    def test_repository_exists_returns_false(
        self, graphdb_client: GraphDbClient, mock_httpx_client: tuple[MagicMock, MagicMock]
    ) -> None:
        """GET /rest/repositories/test-repo returns 404 → False."""
        client_instance, _mock_class = mock_httpx_client
        client_instance.get.return_value = _success_response(status_code=404)

        result = graphdb_client.repository_exists("test-repo")

        assert result is False
        client_instance.get.assert_called_once_with("/rest/repositories/test-repo")

    def test_repository_exists_unexpected_status(
        self, graphdb_client: GraphDbClient, mock_httpx_client: tuple[MagicMock, MagicMock]
    ) -> None:
        """GET returns 500 → raises GraphDbRepositoryError."""
        client_instance, _mock_class = mock_httpx_client
        client_instance.get.return_value = _error_response(status_code=500)

        with pytest.raises(GraphDbRepositoryError, match="Unexpected HTTP 500"):
            graphdb_client.repository_exists("test-repo")


# ===================================================================
# Test cases — list_repositories
# ===================================================================


class TestListRepositories:
    """GraphDbClient.list_repositories()"""

    def test_list_repositories_returns_list(
        self, graphdb_client: GraphDbClient, mock_httpx_client: tuple[MagicMock, MagicMock]
    ) -> None:
        """GET /rest/repositories returns JSON array → sorted list of IDs."""
        client_instance, _mock_class = mock_httpx_client
        client_instance.get.return_value = _success_response(
            status_code=200,
            json_data=[{"id": "repo2"}, {"id": "repo1"}],
        )

        result = graphdb_client.list_repositories()

        assert result == ["repo1", "repo2"]
        client_instance.get.assert_called_once_with("/rest/repositories")


# ===================================================================
# Test cases — create_repository
# ===================================================================


class TestCreateRepository:
    """GraphDbClient.create_repository()"""

    def test_create_repository_success(
        self, graphdb_client: GraphDbClient, mock_httpx_client: tuple[MagicMock, MagicMock]
    ) -> None:
        """POST /rest/repositories returns 201 → completes without error."""
        client_instance, _mock_class = mock_httpx_client
        client_instance.post.return_value = _success_response(status_code=201)

        graphdb_client.create_repository(
            "test-repo",
            config_ttl="@prefix : <#> . [] a :Repo .",
        )

        client_instance.post.assert_called_once()
        call_kwargs = client_instance.post.call_args[1]
        assert call_kwargs["files"] is not None
        assert call_kwargs["files"]["config"][0] == "repo-config.ttl"

    def test_create_repository_conflict(
        self, graphdb_client: GraphDbClient, mock_httpx_client: tuple[MagicMock, MagicMock]
    ) -> None:
        """POST returns 409 → raises GraphDbRepositoryError."""
        client_instance, _mock_class = mock_httpx_client
        client_instance.post.return_value = _error_response(status_code=409, text="already exists")

        with pytest.raises(
            GraphDbRepositoryError,
            match="already exists",
        ):
            graphdb_client.create_repository(
                "test-repo",
                config_ttl="@prefix : <#> . [] a :Repo .",
            )

    def test_create_repository_server_error(
        self, graphdb_client: GraphDbClient, mock_httpx_client: tuple[MagicMock, MagicMock]
    ) -> None:
        """POST returns 500 → raises GraphDbRepositoryError."""
        client_instance, _mock_class = mock_httpx_client
        client_instance.post.return_value = _error_response(status_code=500, text="Internal error")

        with pytest.raises(GraphDbRepositoryError, match="Failed to create repository"):
            graphdb_client.create_repository(
                "test-repo",
                config_ttl="@prefix : <#> . [] a :Repo .",
            )


# ===================================================================
# Test cases — load_file
# ===================================================================


class TestLoadFile:
    """GraphDbClient.load_file()"""

    def test_load_file_success(
        self,
        graphdb_client: GraphDbClient,
        mock_httpx_client: tuple[MagicMock, MagicMock],
        tmp_path: Path,
    ) -> None:
        """POST /repositories/test-repo/statements returns 200 → returns 200.

        Verifies the ``content_type`` header matches the argument.
        """
        rdf_file = tmp_path / "test.ttl"
        rdf_file.write_text("<http://example.org/s> <http://example.org/p> <http://example.org/o> .")

        client_instance, _mock_class = mock_httpx_client
        client_instance.post.return_value = _success_response(status_code=200)

        status = graphdb_client.load_file(
            "test-repo",
            rdf_file,
            content_type="text/turtle",
        )

        assert status == 200
        client_instance.post.assert_called_once()
        call_args, call_kwargs = client_instance.post.call_args
        assert call_args[0] == "/repositories/test-repo/statements"
        assert call_kwargs["headers"]["Content-Type"] == "text/turtle"

    def test_load_file_file_not_found(
        self,
        graphdb_client: GraphDbClient,
        tmp_path: Path,
    ) -> None:
        """Non-existent file path → raises GraphDbLoadError with descriptive message."""
        missing_file = tmp_path / "nonexistent.ttl"

        with pytest.raises(GraphDbLoadError, match="File not found") as exc_info:
            graphdb_client.load_file("test-repo", missing_file)

        assert str(missing_file) in str(exc_info.value)
        assert exc_info.value.http_status is None

    def test_load_file_http_error(
        self,
        graphdb_client: GraphDbClient,
        mock_httpx_client: tuple[MagicMock, MagicMock],
        tmp_path: Path,
    ) -> None:
        """POST returns 500 → raises GraphDbLoadError with http_status=500."""
        rdf_file = tmp_path / "test.ttl"
        rdf_file.write_text("<http://example.org/s> <http://example.org/p> <http://example.org/o> .")

        client_instance, _mock_class = mock_httpx_client
        client_instance.post.return_value = _error_response(status_code=500, text="Internal error")

        with pytest.raises(GraphDbLoadError, match="HTTP 500") as exc_info:
            graphdb_client.load_file("test-repo", rdf_file)

        assert exc_info.value.http_status == 500

    def test_load_file_with_base_iri(
        self,
        graphdb_client: GraphDbClient,
        mock_httpx_client: tuple[MagicMock, MagicMock],
        tmp_path: Path,
    ) -> None:
        """POST includes ``baseURI`` query parameter when ``base_iri`` is provided."""
        rdf_file = tmp_path / "test.ttl"
        rdf_file.write_text("@prefix : <http://example.org/> . :s :p :o .")

        client_instance, _mock_class = mock_httpx_client
        client_instance.post.return_value = _success_response(status_code=200)

        graphdb_client.load_file(
            "test-repo",
            rdf_file,
            content_type="text/turtle",
            base_iri="http://example.org/",
        )

        call_kwargs = client_instance.post.call_args[1]
        assert call_kwargs["params"] == {"baseURI": "http://example.org/"}


# ===================================================================
# Test cases — get_repository_size
# ===================================================================


class TestGetRepositorySize:
    """GraphDbClient.get_repository_size()"""

    def test_get_repository_size(
        self, graphdb_client: GraphDbClient, mock_httpx_client: tuple[MagicMock, MagicMock]
    ) -> None:
        """GET /rest/repositories/test-repo/size returns '12345' → returns 12345."""
        client_instance, _mock_class = mock_httpx_client
        client_instance.get.return_value = _success_response(status_code=200, text="12345")

        size = graphdb_client.get_repository_size("test-repo")

        assert size == 12345
        client_instance.get.assert_called_once_with("/rest/repositories/test-repo/size")

    def test_get_repository_size_json_response(
        self, graphdb_client: GraphDbClient, mock_httpx_client: tuple[MagicMock, MagicMock]
    ) -> None:
        """JSON response with 'total' field → returns total."""
        client_instance, _mock_class = mock_httpx_client
        client_instance.get.return_value = _success_response(
            status_code=200,
            json_data={"total": 1409, "explicit": 1139, "inferred": 270},
        )

        size = graphdb_client.get_repository_size("test-repo")

        assert size == 1409
        client_instance.get.assert_called_once_with("/rest/repositories/test-repo/size")

    def test_get_repository_size_invalid_response(
        self, graphdb_client: GraphDbClient, mock_httpx_client: tuple[MagicMock, MagicMock]
    ) -> None:
        """Response is not an integer or valid JSON → raises GraphDbQueryError."""
        import json

        client_instance, _mock_class = mock_httpx_client
        resp = _success_response(status_code=200, text="not-a-number")
        # Ensure json() raises JSONDecodeError for an unparseable response
        resp.json.side_effect = json.JSONDecodeError("Expecting value", "not-a-number", 0)
        client_instance.get.return_value = resp

        with pytest.raises(GraphDbQueryError, match="expected integer or JSON"):
            graphdb_client.get_repository_size("test-repo")

    def test_get_repository_size_json_missing_total(
        self, graphdb_client: GraphDbClient, mock_httpx_client: tuple[MagicMock, MagicMock]
    ) -> None:
        """JSON response missing 'total' key → raises GraphDbQueryError."""
        client_instance, _mock_class = mock_httpx_client
        client_instance.get.return_value = _success_response(
            status_code=200,
            json_data={"explicit": 100, "inferred": 50},
            text='{"explicit": 100, "inferred": 50}',
        )

        with pytest.raises(GraphDbQueryError, match="missing 'total' key"):
            graphdb_client.get_repository_size("test-repo")


# ===================================================================
# Test cases — connection errors
# ===================================================================


class TestConnectionErrors:
    """All methods raise ``GraphDbConnectionError`` on network failure."""

    @pytest.fixture
    def _setup_connect_error(self, mock_httpx_client: tuple[MagicMock, MagicMock]):
        """Make the mock client raise ``httpx.ConnectError`` on any call."""
        client_instance, _mock_class = mock_httpx_client
        client_instance.get.side_effect = httpx.ConnectError("Connection refused")
        client_instance.post.side_effect = httpx.ConnectError("Connection refused")

    def test_repository_exists_connection_error(
        self,
        graphdb_client: GraphDbClient,
        _setup_connect_error,
    ) -> None:
        """repository_exists → GraphDbConnectionError."""
        with pytest.raises(GraphDbConnectionError, match="Connection failed"):
            graphdb_client.repository_exists("test-repo")

    def test_list_repositories_connection_error(
        self,
        graphdb_client: GraphDbClient,
        _setup_connect_error,
    ) -> None:
        """list_repositories → GraphDbConnectionError."""
        with pytest.raises(GraphDbConnectionError, match="Connection failed"):
            graphdb_client.list_repositories()

    def test_create_repository_connection_error(
        self,
        graphdb_client: GraphDbClient,
        mock_httpx_client: tuple[MagicMock, MagicMock],
    ) -> None:
        """create_repository → GraphDbConnectionError."""
        client_instance, _mock_class = mock_httpx_client
        # Only post is used for create_repository
        client_instance.post.side_effect = httpx.ConnectError("Connection refused")

        with pytest.raises(GraphDbConnectionError, match="Connection failed"):
            graphdb_client.create_repository("test-repo", config_ttl="")

    def test_load_file_connection_error(
        self,
        graphdb_client: GraphDbClient,
        mock_httpx_client: tuple[MagicMock, MagicMock],
        tmp_path: Path,
    ) -> None:
        """load_file → GraphDbConnectionError."""
        rdf_file = tmp_path / "test.ttl"
        rdf_file.write_text("data")

        client_instance, _mock_class = mock_httpx_client
        client_instance.post.side_effect = httpx.ConnectError("Connection refused")

        with pytest.raises(GraphDbConnectionError, match="Connection failed"):
            graphdb_client.load_file("test-repo", rdf_file)

    def test_get_repository_size_connection_error(
        self,
        graphdb_client: GraphDbClient,
        _setup_connect_error,
    ) -> None:
        """get_repository_size → GraphDbConnectionError."""
        with pytest.raises(GraphDbConnectionError, match="Connection failed"):
            graphdb_client.get_repository_size("test-repo")


# ===================================================================
# Test cases — timeout errors
# ===================================================================


class TestTimeoutErrors:
    """All methods raise ``GraphDbConnectionError`` on httpx.TimeoutException."""

    @pytest.fixture
    def _setup_timeout_error(
        self, mock_httpx_client: tuple[MagicMock, MagicMock]
    ) -> None:
        """Make the mock client raise ``httpx.TimeoutException`` on any call."""
        client_instance, _mock_class = mock_httpx_client
        exc = httpx.TimeoutException("Request timed out")
        client_instance.get.side_effect = exc
        client_instance.post.side_effect = exc

    def test_repository_exists_timeout(
        self,
        graphdb_client: GraphDbClient,
        _setup_timeout_error,
    ) -> None:
        """repository_exists → GraphDbConnectionError."""
        with pytest.raises(GraphDbConnectionError, match="Timeout"):
            graphdb_client.repository_exists("test-repo")

    def test_list_repositories_timeout(
        self,
        graphdb_client: GraphDbClient,
        _setup_timeout_error,
    ) -> None:
        """list_repositories → GraphDbConnectionError."""
        with pytest.raises(GraphDbConnectionError, match="Timeout"):
            graphdb_client.list_repositories()

    def test_create_repository_timeout(
        self,
        graphdb_client: GraphDbClient,
        mock_httpx_client: tuple[MagicMock, MagicMock],
    ) -> None:
        """create_repository → GraphDbConnectionError."""
        client_instance, _mock_class = mock_httpx_client
        client_instance.post.side_effect = httpx.TimeoutException("Request timed out")

        with pytest.raises(GraphDbConnectionError, match="Timeout"):
            graphdb_client.create_repository("test-repo", config_ttl="")

    def test_load_file_timeout(
        self,
        graphdb_client: GraphDbClient,
        mock_httpx_client: tuple[MagicMock, MagicMock],
        tmp_path: Path,
    ) -> None:
        """load_file → GraphDbConnectionError."""
        rdf_file = tmp_path / "test.ttl"
        rdf_file.write_text("data")

        client_instance, _mock_class = mock_httpx_client
        client_instance.post.side_effect = httpx.TimeoutException("Request timed out")

        with pytest.raises(GraphDbConnectionError, match="Timeout"):
            graphdb_client.load_file("test-repo", rdf_file)

    def test_get_repository_size_timeout(
        self,
        graphdb_client: GraphDbClient,
        _setup_timeout_error,
    ) -> None:
        """get_repository_size → GraphDbConnectionError."""
        with pytest.raises(GraphDbConnectionError, match="Timeout"):
            graphdb_client.get_repository_size("test-repo")


# ===================================================================
# Test cases — client construction
# ===================================================================


class TestClientConstruction:
    """GraphDbClient.__init__() configuration scenarios."""

    def test_init_with_password_env(self) -> None:
        """``password_env`` loads password from the designated env var."""
        env_var = "_TEST_GRAPHDB_PASSWORD"
        with patch.dict(os.environ, {env_var: "s3cret"}, clear=False):
            with patch("skg_pipeline.infrastructure.graphdb.client.httpx.Client") as mock:
                mock_client = MagicMock()
                mock.return_value = mock_client

                GraphDbClient(
                    "http://localhost:7200",
                    username="admin",
                    password_env=env_var,
                )

        # The resolved password should be used in the auth tuple
        call_kwargs = mock.call_args[1]
        assert call_kwargs["auth"] == ("admin", "s3cret")

    def test_init_explicit_password_overrides_env(self) -> None:
        """Explicit ``password`` takes precedence over ``password_env``."""
        env_var = "_TEST_GRAPHDB_PASSWORD_2"
        with patch.dict(os.environ, {env_var: "wrong"}, clear=False):
            with patch("skg_pipeline.infrastructure.graphdb.client.httpx.Client") as mock:
                mock_client = MagicMock()
                mock.return_value = mock_client

                GraphDbClient(
                    "http://localhost:7200",
                    username="admin",
                    password="explicit_pass",
                    password_env=env_var,
                )

        call_kwargs = mock.call_args[1]
        assert call_kwargs["auth"] == ("admin", "explicit_pass")

    def test_init_no_auth(self) -> None:
        """No username/password → ``auth`` is ``None``."""
        with patch("skg_pipeline.infrastructure.graphdb.client.httpx.Client") as mock:
            mock_client = MagicMock()
            mock.return_value = mock_client

            GraphDbClient("http://localhost:7200")

        call_kwargs = mock.call_args[1]
        assert call_kwargs["auth"] is None

    def test_init_endpoint_url_trailing_slash_stripped(self) -> None:
        """Trailing slash on ``endpoint_url`` is stripped."""
        with patch("skg_pipeline.infrastructure.graphdb.client.httpx.Client") as mock:
            mock_client = MagicMock()
            mock.return_value = mock_client

            client = GraphDbClient("http://localhost:7200/")

        assert client._endpoint_url == "http://localhost:7200"
        call_kwargs = mock.call_args[1]
        assert call_kwargs["base_url"] == "http://localhost:7200"

    def test_init_default_timeout_and_retries(self) -> None:
        """Default timeout is 300 s and max_retries is 3."""
        with patch("skg_pipeline.infrastructure.graphdb.client.httpx.Client") as mock:
            mock_client = MagicMock()
            mock.return_value = mock_client

            GraphDbClient("http://localhost:7200")

        call_kwargs = mock.call_args[1]
        assert call_kwargs["timeout"] == 300.0

        # Check transport retries
        transport = call_kwargs.get("transport")
        assert transport is not None
        assert transport._pool._retries == 3


# ===================================================================
# Test cases — context manager
# ===================================================================


class TestContextManager:
    """GraphDbClient context manager support."""

    def test_context_manager_closes_client(self) -> None:
        """``with`` block calls ``close()`` on exit."""
        with patch("skg_pipeline.infrastructure.graphdb.client.httpx.Client") as mock:
            mock_client = MagicMock()
            mock.return_value = mock_client

            with GraphDbClient("http://localhost:7200") as client:
                assert client is not None

        mock_client.close.assert_called_once()

    def test_explicit_close(self) -> None:
        """``close()`` delegates to the underlying client."""
        with patch("skg_pipeline.infrastructure.graphdb.client.httpx.Client") as mock:
            mock_client = MagicMock()
            mock.return_value = mock_client

            client = GraphDbClient("http://localhost:7200")
            client.close()

        mock_client.close.assert_called_once()
