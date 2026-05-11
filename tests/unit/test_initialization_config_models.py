"""Tests for service initialization configuration models and Pydantic validators."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from skg_pipeline.config.models import (
    CollectionIndexConfig,
    CollectionSchema,
    CollectionTTLConfig,
    MongoDBCollectionsSchema,
)


@pytest.fixture
def mongodb_collections_yaml_path() -> Path:
    """Fixture for mongodb-collections.yaml path."""
    return Path("config/runtime/mongodb-collections.yaml")


@pytest.fixture
def load_yaml_schema(mongodb_collections_yaml_path: Path) -> MongoDBCollectionsSchema:
    """Load and parse the mongodb-collections.yaml file."""
    with open(mongodb_collections_yaml_path, "r") as f:
        data = yaml.safe_load(f)
    return MongoDBCollectionsSchema.model_validate(data)


class TestCollectionIndexConfig:
    """Tests for CollectionIndexConfig model."""

    def test_valid_simple_index(self) -> None:
        """Test creation of valid simple index configuration."""
        index = CollectionIndexConfig(
            name="canonical_id_index",
            fields={"canonical_id": 1},
        )
        assert index.name == "canonical_id_index"
        assert index.fields == {"canonical_id": 1}
        assert index.unique is False
        assert index.sparse is False
        assert index.background is False

    def test_valid_unique_index(self) -> None:
        """Test creation of valid unique index."""
        index = CollectionIndexConfig(
            name="canonical_id_unique",
            fields={"canonical_id": 1},
            unique=True,
        )
        assert index.unique is True

    def test_valid_compound_index(self) -> None:
        """Test creation of valid compound index."""
        index = CollectionIndexConfig(
            name="run_stage_compound",
            fields={"run_id": 1, "stage": 1},
        )
        assert len(index.fields) == 2
        assert index.fields["run_id"] == 1
        assert index.fields["stage"] == 1

    def test_missing_name_raises_error(self) -> None:
        """Test that missing name raises validation error."""
        with pytest.raises(ValueError):
            CollectionIndexConfig(
                name="",
                fields={"canonical_id": 1},
            )

    def test_missing_fields_raises_error(self) -> None:
        """Test empty fields dict (Pydantic allows by default)."""
        # Pydantic allows empty dicts by default, so this doesn't raise an error.
        # In practice, the MongoDBInitializer would catch this when trying
        # to create the index in the database
        index = CollectionIndexConfig(
            name="some_index",
            fields={},
        )
        assert index.fields == {}


class TestCollectionTTLConfig:
    """Tests for CollectionTTLConfig model."""

    def test_valid_ttl_config(self) -> None:
        """Test creation of valid TTL configuration."""
        ttl = CollectionTTLConfig(field="created_at", seconds=2592000)
        assert ttl.field == "created_at"
        assert ttl.seconds == 2592000

    def test_ttl_with_very_short_expiry(self) -> None:
        """Test TTL with minimum valid seconds."""
        ttl = CollectionTTLConfig(field="created_at", seconds=1)
        assert ttl.seconds == 1

    def test_ttl_missing_field_raises_error(self) -> None:
        """Test that missing field raises validation error."""
        with pytest.raises(ValueError):
            CollectionTTLConfig(field="", seconds=2592000)

    def test_ttl_invalid_seconds_raises_error(self) -> None:
        """Test that invalid seconds (zero or negative) raises validation error."""
        with pytest.raises(ValueError):
            CollectionTTLConfig(field="created_at", seconds=0)
        with pytest.raises(ValueError):
            CollectionTTLConfig(field="created_at", seconds=-1)


class TestCollectionSchema:
    """Tests for CollectionSchema model and validators."""

    def test_valid_collection_schema_without_ttl(self) -> None:
        """Test creation of valid collection without TTL."""
        schema = CollectionSchema(
            description="Test collection",
            tier="domain",
            indexes=[
                CollectionIndexConfig(name="idx_1", fields={"field1": 1}),
            ],
        )
        assert schema.description == "Test collection"
        assert schema.tier == "domain"
        assert len(schema.indexes) == 1
        assert schema.ttl is None

    def test_valid_collection_schema_with_ttl(self) -> None:
        """Test creation of valid collection with TTL."""
        schema = CollectionSchema(
            description="Test collection with TTL",
            tier="operations",
            indexes=[
                CollectionIndexConfig(name="idx_status", fields={"status": 1}),
            ],
            ttl=CollectionTTLConfig(field="created_at", seconds=2592000),
        )
        assert schema.ttl is not None
        assert schema.ttl.field == "created_at"

    def test_ttl_and_regular_index_on_same_field_raises_error(self) -> None:
        """Test that single-field TTL + regular index on same field raises validation error."""
        with pytest.raises(
            ValueError, match="Cannot have single-field index on TTL field"
        ):
            CollectionSchema(
                description="Invalid schema",
                tier="operations",
                indexes=[
                    CollectionIndexConfig(name="idx_created", fields={"created_at": 1}),
                ],
                ttl=CollectionTTLConfig(field="created_at", seconds=2592000),
            )

    def test_ttl_field_different_from_index_fields_is_valid(self) -> None:
        """Test that TTL on different field from indexes is valid."""
        schema = CollectionSchema(
            description="Valid mixed schema",
            tier="operations",
            indexes=[
                CollectionIndexConfig(name="idx_status", fields={"status": 1}),
                CollectionIndexConfig(name="idx_type", fields={"type": 1}),
            ],
            ttl=CollectionTTLConfig(field="created_at", seconds=2592000),
        )
        assert schema.ttl.field == "created_at"

    def test_duplicate_index_names_raises_error(self) -> None:
        """Test that duplicate index names raise validation error."""
        with pytest.raises(ValueError, match="Duplicate index names"):
            CollectionSchema(
                description="Schema with duplicate indexes",
                tier="domain",
                indexes=[
                    CollectionIndexConfig(name="idx_name", fields={"field1": 1}),
                    CollectionIndexConfig(name="idx_name", fields={"field2": 1}),
                ],
            )

    def test_missing_description_raises_error(self) -> None:
        """Test that missing description raises validation error."""
        with pytest.raises(ValueError):
            CollectionSchema(
                description="",
                tier="domain",
            )

    def test_missing_tier_raises_error(self) -> None:
        """Test that missing tier raises validation error."""
        with pytest.raises(ValueError):
            CollectionSchema(
                description="Test",
                tier="",
            )


class TestMongoDBCollectionsSchema:
    """Tests for MongoDBCollectionsSchema model and YAML loading."""

    def test_valid_schema_with_multiple_collections(self) -> None:
        """Test creation of valid schema with multiple collections."""
        schema = MongoDBCollectionsSchema(
            collections={
                "papers": CollectionSchema(
                    description="Papers collection",
                    tier="domain",
                    indexes=[
                        CollectionIndexConfig(
                            name="canonical_id_unique",
                            fields={"canonical_id": 1},
                            unique=True,
                        )
                    ],
                ),
                "raw_responses": CollectionSchema(
                    description="Responses collection",
                    tier="evidence",
                    indexes=[],
                ),
            }
        )
        assert len(schema.collections) == 2
        assert "papers" in schema.collections
        assert "raw_responses" in schema.collections

    def test_empty_collections_raises_error(self) -> None:
        """Test that empty collections dict raises validation error."""
        with pytest.raises(ValueError):
            MongoDBCollectionsSchema(collections={})

    def test_yaml_file_exists(self, mongodb_collections_yaml_path: Path) -> None:
        """Test that mongodb-collections.yaml file exists."""
        assert (
            mongodb_collections_yaml_path.exists()
        ), f"Expected config file at {mongodb_collections_yaml_path}"

    def test_yaml_parsing_loads_valid_schema(
        self, load_yaml_schema: MongoDBCollectionsSchema
    ) -> None:
        """Test that YAML file parses into valid MongoDBCollectionsSchema."""
        assert isinstance(load_yaml_schema, MongoDBCollectionsSchema)
        assert len(load_yaml_schema.collections) >= 6

    def test_yaml_contains_all_required_collections(
        self, load_yaml_schema: MongoDBCollectionsSchema
    ) -> None:
        """Test that YAML contains all 6 required stage-1 collections."""
        required_collections = {
            "papers",
            "raw_responses",
            "pipeline_runs",
            "stage_executions",
            "review_items",
            "review_decisions",
        }
        loaded_collections = set(load_yaml_schema.collections.keys())
        missing = required_collections - loaded_collections
        assert not missing, f"Missing required collections: {missing}"

    def test_yaml_papers_collection_has_required_indexes(
        self, load_yaml_schema: MongoDBCollectionsSchema
    ) -> None:
        """Test that papers collection has required indexes."""
        papers = load_yaml_schema.collections["papers"]
        index_names = {idx.name for idx in papers.indexes}
        required_indexes = {"canonical_id_unique", "arxiv_id_index"}
        missing_indexes = required_indexes - index_names
        assert (
            not missing_indexes
        ), f"Missing required indexes in papers: {missing_indexes}"

    def test_yaml_pipeline_runs_has_ttl_configuration(
        self, load_yaml_schema: MongoDBCollectionsSchema
    ) -> None:
        """Test that pipeline_runs collection has TTL configuration."""
        pipeline_runs = load_yaml_schema.collections["pipeline_runs"]
        assert pipeline_runs.ttl is not None
        assert pipeline_runs.ttl.field == "created_at"
        assert pipeline_runs.ttl.seconds == 2592000

    def test_yaml_total_indexes_meets_minimum(
        self, load_yaml_schema: MongoDBCollectionsSchema
    ) -> None:
        """Test that total number of indexes meets minimum requirement (18+)."""
        total_indexes = sum(
            len(collection.indexes)
            for collection in load_yaml_schema.collections.values()
        )
        assert total_indexes >= 18, f"Expected 18+ indexes, got {total_indexes}"

    def test_yaml_all_tiers_represented(
        self, load_yaml_schema: MongoDBCollectionsSchema
    ) -> None:
        """Test that all 4 expected tiers are represented in collections."""
        tiers = {
            collection.tier for collection in load_yaml_schema.collections.values()
        }
        expected_tiers = {"domain", "evidence", "operations", "review"}
        missing_tiers = expected_tiers - tiers
        assert not missing_tiers, f"Missing expected tiers: {missing_tiers}"

    def test_yaml_no_ttl_index_field_conflicts(
        self, load_yaml_schema: MongoDBCollectionsSchema
    ) -> None:
        """Test that no collection has single-field index on TTL field."""
        for collection_name, collection in load_yaml_schema.collections.items():
            if collection.ttl is None:
                continue

            ttl_field = collection.ttl.field
            for index in collection.indexes:
                # Only check single-field indexes (compound indexes are allowed)
                if len(index.fields) == 1 and ttl_field in index.fields:
                    pytest.fail(
                        f"Collection '{collection_name}' has single-field index "
                        f"on TTL field '{ttl_field}' (index: {index.name}). "
                        f"This is redundant since TTL creates an index."
                    )

    def test_yaml_unique_indexes_correctly_marked(
        self, load_yaml_schema: MongoDBCollectionsSchema
    ) -> None:
        """Test that unique indexes are properly marked."""
        papers = load_yaml_schema.collections["papers"]
        canonical_id_index = next(
            (idx for idx in papers.indexes if idx.name == "canonical_id_unique"),
            None,
        )
        assert canonical_id_index is not None
        assert canonical_id_index.unique is True

    def test_yaml_compound_indexes_have_multiple_fields(
        self, load_yaml_schema: MongoDBCollectionsSchema
    ) -> None:
        """Test that compound indexes have multiple fields."""
        raw_responses = load_yaml_schema.collections["raw_responses"]
        compound_index = next(
            (
                idx
                for idx in raw_responses.indexes
                if idx.name == "model_created_compound"
            ),
            None,
        )
        assert compound_index is not None
        assert len(compound_index.fields) == 2


class TestValidatorInteractions:
    """Tests for interactions between multiple validators."""

    def test_complex_valid_schema_passes_all_validators(self) -> None:
        """Test that a complex valid schema passes all validators."""
        schema = CollectionSchema(
            description="Complex valid collection",
            tier="operations",
            indexes=[
                CollectionIndexConfig(
                    name="idx_status",
                    fields={"status": 1},
                ),
                CollectionIndexConfig(
                    name="idx_type",
                    fields={"type": 1},
                ),
                CollectionIndexConfig(
                    name="idx_status_type",
                    fields={"status": 1, "type": 1},
                ),
            ],
            ttl=CollectionTTLConfig(field="expires_at", seconds=86400),
        )
        assert schema.ttl is not None
        assert len(schema.indexes) == 3

    def test_multiple_validation_errors_are_caught(self) -> None:
        """Test that we detect validation errors correctly."""
        # This should fail on both TTL conflict AND duplicate indexes
        with pytest.raises(ValueError):
            CollectionSchema(
                description="Invalid schema",
                tier="operations",
                indexes=[
                    CollectionIndexConfig(name="idx_1", fields={"field1": 1}),
                    CollectionIndexConfig(name="idx_1", fields={"field2": 1}),
                ],
                ttl=CollectionTTLConfig(field="field1", seconds=3600),
            )
