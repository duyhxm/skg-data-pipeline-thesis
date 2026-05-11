"""End-to-end integration tests for graphdb_loader with live GraphDB.

Tests exercise the full GraphDbClient against a real GraphDB instance.
All tests are skipped unless the ``GRAPHDB_TEST_ENDPOINT`` environment
variable is set (e.g. ``http://localhost:7200``).

Each test:

* Creates a temporary test repository (``test-e2e-*`` prefix).
* Loads RDF files via ``GraphDbClient.load_file()``.
* Verifies repository state via ``GraphDbClient.get_repository_size()``.
* Cleans up by deleting the test repository.

Test repositories are isolated — they never collide with production
repositories because of the ``test-`` prefix convention.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from skg_pipeline.infrastructure.graphdb.client import GraphDbClient

# ---------------------------------------------------------------------------
# Skip if no GraphDB instance is available
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.skipif(
    not os.environ.get("GRAPHDB_TEST_ENDPOINT"),
    reason="GRAPHDB_TEST_ENDPOINT not set — requires a running GraphDB instance",
)

# ---------------------------------------------------------------------------
# Shared repository ID suffix for all integration tests
# ---------------------------------------------------------------------------

REPO_ID = "test-e2e-neurips"

# ---------------------------------------------------------------------------
# Paths to packaged fixture files
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).parents[2] / "fixtures" / "stage6"

FIXTURE_MANIFEST = FIXTURES_DIR / "manifest.json"
FIXTURE_ABOX = FIXTURES_DIR / "skg-test-job-001.ttls"
FIXTURE_TBOX = FIXTURES_DIR / "skg-core-test.ttl"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def graphdb_client() -> GraphDbClient:
    """Create a GraphDbClient wired to the endpoint in ``GRAPHDB_TEST_ENDPOINT``.

    Post-test cleanup: the module-scoped fixture deletes the test repository
    after all tests in the module have run, ensuring no state leaks between
    test sessions.
    """
    endpoint: str = os.environ["GRAPHDB_TEST_ENDPOINT"]  # guaranteed by skipif
    client = GraphDbClient(endpoint_url=endpoint, timeout=30.0)
    yield client
    _cleanup_repository(client)


def _cleanup_repository(client: GraphDbClient) -> None:
    """Delete the test repository, ignoring errors if it does not exist."""
    endpoint = client._endpoint_url  # pylint: disable=protected-access
    try:
        httpx.delete(f"{endpoint}/rest/repositories/{REPO_ID}")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Helper: write a small Turtle file to a given path
# ---------------------------------------------------------------------------


def _write_ttl(path: Path, content: str) -> Path:
    """Write a Turtle string to *path* and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGraphDbLoaderE2E:
    """End-to-end tests for GraphDbClient against a live GraphDB instance.

    Every test follows the pattern:
      1. Delete any leftover test repository (clean slate).
      2. Create a new test repository.
      3. Exercise the client method(s) under test.
      4. Verify results.
      5. Clean up (handled by module-scoped fixture teardown).
    """

    # ── Constants ──────────────────────────────────────────────────────

    TBOX_MINIMAL = """\
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
<http://example.org/TestClass> a owl:Class ; rdfs:label "Test" .\
"""

    SEED_MINIMAL = """\
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
<http://example.org/SeedA> a rdfs:Resource .\
"""

    ABOX_MINIMAL = """\
@prefix dcterms: <http://purl.org/dc/terms/> .
@prefix foaf: <http://xmlns.com/foaf/0.1/> .
<http://example.org/paper-1> dcterms:title "Integration Test" ;
    foaf:maker [ a foaf:Person ; foaf:name "Author A" ] .\
"""

    A_TRIPLE = """\
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
<http://example.org/A> a rdfs:Resource .\
"""

    B_TRIPLE = """\
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
<http://example.org/B> a rdfs:Resource .\
"""

    # ── Helpers ────────────────────────────────────────────────────────

    def _ensure_repo(self, client: GraphDbClient, label: str = "Test E2E") -> None:
        """Delete any existing test repo, then create a fresh one.

        This gives each test a clean slate regardless of what previous
        tests (or failed runs) may have left behind.
        """
        _cleanup_repository(client)

        config_ttl = GraphDbClient.REPO_CONFIG_TEMPLATE.format(
            repository_id=REPO_ID,
            repository_label=label,
        )
        client.create_repository(REPO_ID, config_ttl)

    # ── Test: Full E2E ─────────────────────────────────────────────────

    def test_full_e2e_create_load_verify(
        self,
        graphdb_client: GraphDbClient,
        tmp_path: Path,
    ) -> None:
        """Create repo -> load TBox -> load seed -> load ABox -> verify size > 0.

        This test exercises the full load sequence that ``graphdb_loader``
        uses in production: ontology loading (TBox), seed individuals, and
        ABox data.  Each file is created in ``tmp_path`` to keep the test
        self-contained.
        """
        # Arrange
        self._ensure_repo(graphdb_client, "Test E2E Full")

        tbox = _write_ttl(tmp_path / "skg-core-test.ttl", self.TBOX_MINIMAL)
        seed = _write_ttl(tmp_path / "skg-neurips-seed.ttl", self.SEED_MINIMAL)
        abox = _write_ttl(tmp_path / "test-abox.ttls", self.ABOX_MINIMAL)

        # Act
        graphdb_client.load_file(REPO_ID, tbox, content_type="text/turtle")
        graphdb_client.load_file(REPO_ID, seed, content_type="text/turtle")
        graphdb_client.load_file(REPO_ID, abox, content_type="application/x-turtlestar")

        # Assert
        size = graphdb_client.get_repository_size(REPO_ID)
        assert size > 0, f"Expected >0 triples in repository, got {size}"

    # ── Test: Idempotent reload ────────────────────────────────────────

    def test_idempotent_reload(
        self,
        graphdb_client: GraphDbClient,
        tmp_path: Path,
    ) -> None:
        """Load the same RDF file twice -> size must be unchanged.

        GraphDB deduplicates triples by IRI, so reloading an identical
        file must not increase the triple count.  This verifies that the
        ``load_file`` method is idempotent with respect to the repository
        state.
        """
        # Arrange
        self._ensure_repo(graphdb_client, "Test E2E Idempotent")

        tbox = _write_ttl(tmp_path / "test-onto.ttl", self.TBOX_MINIMAL)

        # Act
        graphdb_client.load_file(REPO_ID, tbox, content_type="text/turtle")
        size1 = graphdb_client.get_repository_size(REPO_ID)

        graphdb_client.load_file(REPO_ID, tbox, content_type="text/turtle")
        size2 = graphdb_client.get_repository_size(REPO_ID)

        # Assert
        assert size1 == size2, (
            f"Idempotent reload failed — expected same size, "
            f"got size1={size1}, size2={size2}.  "
            f"GraphDB should deduplicate identical triples."
        )

    # ── Test: Append ───────────────────────────────────────────────────

    def test_append_to_existing(
        self,
        graphdb_client: GraphDbClient,
        tmp_path: Path,
    ) -> None:
        """Load file A, then file B -> total must be >= 2 (sum of distinct triples).

        When distinct files are loaded, the repository size must reflect
        the union of triples (no deduplication collision between unrelated
        triples).
        """
        # Arrange
        self._ensure_repo(graphdb_client, "Test E2E Append")

        file_a = _write_ttl(tmp_path / "a.ttl", self.A_TRIPLE)
        file_b = _write_ttl(tmp_path / "b.ttl", self.B_TRIPLE)

        # Act
        graphdb_client.load_file(REPO_ID, file_a, content_type="text/turtle")
        graphdb_client.load_file(REPO_ID, file_b, content_type="text/turtle")

        # Assert
        size = graphdb_client.get_repository_size(REPO_ID)
        assert size >= 2, f"Expected >=2 triples for A+B, got {size}"

    # ── Test: Fixture-based ────────────────────────────────────────────

    def test_load_with_fixture_files(
        self,
        graphdb_client: GraphDbClient,
    ) -> None:
        """Load the packaged test fixtures (TBox + ABox) and verify.

        Uses the fixture files from ``tests/fixtures/stage6/`` to
        exercise ``load_file`` with realistic content.  This test
        validates that the fixture files are well-formed and can be
        ingested by GraphDB without error.
        """
        # Arrange
        self._ensure_repo(graphdb_client, "Test E2E Fixtures")

        assert FIXTURE_TBOX.exists(), f"Fixture TBox not found: {FIXTURE_TBOX}"
        assert FIXTURE_ABOX.exists(), f"Fixture ABox not found: {FIXTURE_ABOX}"

        # Act
        graphdb_client.load_file(REPO_ID, FIXTURE_TBOX, content_type="text/turtle")
        graphdb_client.load_file(REPO_ID, FIXTURE_ABOX, content_type="application/x-turtlestar")

        # Assert
        size = graphdb_client.get_repository_size(REPO_ID)
        assert size > 0, f"Expected >0 triples after loading fixtures, got {size}"

        # Verify manifest is valid JSON
        assert FIXTURE_MANIFEST.exists()
        import json
        with open(FIXTURE_MANIFEST) as f:
            manifest = json.load(f)
        assert manifest["papers_processed"] == 2
        assert manifest["job_id"] == "test-job-001"

    # ── Test: Load non-existent file ───────────────────────────────────

    def test_load_nonexistent_file_raises(
        self,
        graphdb_client: GraphDbClient,
        tmp_path: Path,
    ) -> None:
        """Attempting to load a non-existent file must raise ``GraphDbLoadError``.

        This validates the defensive file-existence check in
        ``GraphDbClient.load_file()``.
        """
        # Arrange
        self._ensure_repo(graphdb_client, "Test E2E Not Found")

        missing_file = tmp_path / "does-not-exist.ttl"

        # Act / Assert
        from skg_pipeline.infrastructure.graphdb.errors import GraphDbLoadError

        with pytest.raises(GraphDbLoadError, match="File not found"):
            graphdb_client.load_file(REPO_ID, missing_file, content_type="text/turtle")
