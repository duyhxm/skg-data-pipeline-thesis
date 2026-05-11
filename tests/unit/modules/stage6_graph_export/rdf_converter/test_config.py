"""Tests for rdf_converter configuration schema."""

from skg_pipeline.config.models import (
    RdfConverterModuleConfig,
    RdfConverterOutputConfig,
    RdfConverterMapperConfig,
    RdfConverterCoreMapperConfig,
    RdfConverterSourceMapperConfig,
    RdfConverterAffiliationsMapperConfig,
    RdfConverterSemanticsMapperConfig,
    RdfConverterCitationsMapperConfig,
    VenueMappingConfig,
)


class TestRdfConverterModuleConfig:
    def test_default_enabled_false(self):
        config = RdfConverterModuleConfig()
        assert config.enabled is False

    def test_default_batch_size(self):
        config = RdfConverterModuleConfig()
        assert config.batch_size == 200

    def test_output_config_defaults(self):
        config = RdfConverterModuleConfig()
        assert "core/" in config.output.base_iri_resource
        assert "neurips/" in config.output.base_iri_by_venue["neurips"]
        assert config.output.base_iri_by_venue["neurips"] == (
            "https://duyhxm.github.io/skg-ontology/resource/neurips/"
        )

    def test_output_base_iri_by_venue_custom(self):
        config = RdfConverterModuleConfig(
            output=RdfConverterOutputConfig(
                base_iri_by_venue={
                    "neurips": "http://example.com/neurips/",
                    "iclr": "http://example.com/iclr/",
                }
            )
        )
        assert config.output.base_iri_by_venue["neurips"] == "http://example.com/neurips/"
        assert config.output.base_iri_by_venue["iclr"] == "http://example.com/iclr/"

    def test_mapper_config_nested(self):
        config = RdfConverterModuleConfig()
        assert config.mappers.core.enabled is True
        assert config.mappers.source.enabled is True
        assert config.mappers.affiliations.enabled is True
        assert config.mappers.semantics.enabled is True
        assert config.mappers.citations.enabled is True

    def test_venue_mappings_defaults(self):
        config = RdfConverterModuleConfig()
        assert "neurips" in config.venue_mappings
        neurips = config.venue_mappings["neurips"]
        assert isinstance(neurips, VenueMappingConfig)
        assert neurips.track_mapping["main"] == "skgr-neurips:trackMain"
        assert (
            neurips.track_mapping["datasets and benchmarks"]
            == "skgr-neurips:trackDatasetsAndBenchmarks"
        )
        assert neurips.presentation_mapping["Oral"] == "skgr-neurips:presentationOral"
        assert neurips.presentation_mapping["Poster"] == "skgr-neurips:presentationPoster"
        assert (
            neurips.presentation_mapping["Spotlight"]
            == "skgr-neurips:presentationSpotlight"
        )

    def test_venue_mappings_accepts_custom_venue(self):
        """venue_mappings accepts a non-neurips venue without error."""
        config = RdfConverterModuleConfig(
            venue_mappings={
                "icml": VenueMappingConfig(
                    track_mapping={
                        "main": "skgr-icml:trackMain",
                    },
                    presentation_mapping={
                        "Oral": "skgr-icml:presentationOral",
                    },
                ),
            }
        )
        assert "icml" in config.venue_mappings
        icml = config.venue_mappings["icml"]
        assert isinstance(icml, VenueMappingConfig)
        assert icml.track_mapping["main"] == "skgr-icml:trackMain"
        assert icml.presentation_mapping["Oral"] == "skgr-icml:presentationOral"

    def test_venue_mapping_config_rejects_extra(self):
        from pydantic import ValidationError
        import pytest
        with pytest.raises(ValidationError):
            VenueMappingConfig(**{"unknown_field": "value"})

    def test_rejects_old_flat_track_mapping(self):
        """Old config with top-level track_mapping should fail (extra='forbid')."""
        from pydantic import ValidationError
        import pytest
        with pytest.raises(ValidationError):
            RdfConverterModuleConfig(**{"track_mapping": {"a": "b"}})

    def test_rejects_old_flat_presentation_mapping(self):
        """Old config with top-level presentation_mapping should fail (extra='forbid')."""
        from pydantic import ValidationError
        import pytest
        with pytest.raises(ValidationError):
            RdfConverterModuleConfig(**{"presentation_mapping": {"a": "b"}})

    def test_store_backend_default_disk(self):
        config = RdfConverterModuleConfig()
        assert config.store_backend == "disk"

    def test_canonical_identifier_priority(self):
        config = RdfConverterModuleConfig()
        assert config.canonical_identifier_priority == ["doi", "arxiv", "openreview"]

    def test_rejects_extra_fields(self):
        from pydantic import ValidationError
        import pytest
        with pytest.raises(ValidationError):
            RdfConverterModuleConfig(**{"unknown_field": "value"})

    def test_rejects_invalid_store_backend(self):
        from pydantic import ValidationError
        import pytest
        with pytest.raises(ValidationError):
            RdfConverterModuleConfig(**{"store_backend": "invalid"})

    def test_limit_removed(self):
        """Verify that the legacy 'limit' field is NOT present."""
        config = RdfConverterModuleConfig()
        assert not hasattr(config, "limit")
