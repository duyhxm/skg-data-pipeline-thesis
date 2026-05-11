"""Configuration manager for OpenReview connectors."""

from dataclasses import dataclass
from typing import Any

from skg_pipeline.config.models import RuntimeConfig
from skg_pipeline.config.secrets_resolver import SecretsResolver


@dataclass(frozen=True)
class ResolvedOpenReviewConfig:
    """Resolved OpenReview configuration for a given query.

    This dataclass is immutable and contains all runtime-resolved values needed
    to initialize OpenReview client and mapper.

    OpenReview API credentials (username, password) are REQUIRED for authenticated access.
    If missing, MissingRequiredSecretsError is raised during config resolution.
    """

    target_venue_ids: list[str]
    api_version: str
    mapping_profile: str
    mapping_rules: dict[str, Any]
    venue_type: str
    track: (
        str  # Track being collected: "conference", "datasets_and_benchmarks", or "all"
    )
    api_username: str  # REQUIRED: OpenReview username (from OPENREVIEW_USERNAME env)
    api_password: str  # REQUIRED: OpenReview password (from OPENREVIEW_PASSWORD env)


class ConfigurationError(Exception):
    """Raised when the configuration is invalid or missing."""


class OpenReviewConfigManager:
    """Config manager for OpenReview connector.

    Responsibilities:
    - Load and validate venue profiles from runtime config
    - Resolve API version, mapping rules, and venue IDs based on venue/year/track query
    - Resolve OpenReview API credentials from secrets registry

    Decouples specific venue layout configurations from the Python logic.
    """

    def __init__(
        self,
        runtime_config: RuntimeConfig,
        secrets_resolver: SecretsResolver | None = None,
    ) -> None:
        self._config = runtime_config
        self._secrets_resolver = secrets_resolver

    def _get_tracks_venues(
        self, tracks: dict[str, list[str] | str], track_query: str
    ) -> list[str]:
        target_venue_ids: list[str] = []
        if track_query == "all":
            for track_venues in tracks.values():
                if isinstance(track_venues, str):
                    target_venue_ids.append(track_venues)
                else:
                    target_venue_ids.extend(track_venues)
        else:
            if track_query not in tracks:
                raise ConfigurationError(f"Track '{track_query}' not found.")
            track_venues = tracks[track_query]
            if isinstance(track_venues, str):
                target_venue_ids.append(track_venues)
            else:
                target_venue_ids.extend(track_venues)
        return target_venue_ids

    def resolve_config(
        self, source_request: dict[str, Any]
    ) -> ResolvedOpenReviewConfig:
        """Resolve and build the runtime config payload for a source query."""
        venue = source_request.get("venue")
        if not venue:
            raise ConfigurationError("Missing 'venue' in source_request.")

        venue_lower = str(venue).lower()
        if venue_lower not in self._config.venues:
            raise ConfigurationError(f"Venue '{venue}' not found in configuration.")

        venue_profile = self._config.venues[venue_lower]

        year_val = source_request.get("year")
        if not year_val:
            raise ConfigurationError("Missing 'year' in source_request.")
        year = str(year_val)

        if (
            year not in venue_profile.api_by_year
            or year not in venue_profile.venue_ids_by_year_track
        ):
            raise ConfigurationError(
                f"Year '{year}' not configured for venue '{venue}'."
            )

        api_version = venue_profile.api_by_year[year]
        tracks_by_year = venue_profile.venue_ids_by_year_track[year]

        track_query = str(source_request.get("track") or "all").lower()
        target_venue_ids = self._get_tracks_venues(tracks_by_year, track_query)

        if not target_venue_ids:
            raise ConfigurationError(
                f"No venue IDs found for year '{year}' and track '{track_query}'."
            )

        mapping_profile = f"{venue_lower}_{year}"
        mapping_config = self._config.field_mappings.get(mapping_profile)
        if not mapping_config:
            raise ConfigurationError(
                f"Mapping profile '{mapping_profile}' not found in field_mappings."
            )
        metadata_fields = {"version", "source", "venue", "profile_schema_id"}
        mapping_rules = {
            k: v
            for k, v in mapping_config.model_dump().items()
            if k not in metadata_fields and v is not None
        }

        venue_type = venue_profile.defaults.get("venue_type", "other")

        # Resolve credentials from secrets registry (REQUIRED)
        if self._secrets_resolver is None:
            raise ConfigurationError(
                "SecretsResolver not provided to ConfigManager. "
                "OpenReview credentials cannot be resolved. "
                "Pass secrets_resolver to OpenReviewConfigManager constructor."
            )

        # Both username and password are REQUIRED for OpenReview API access
        # If missing, MissingRequiredSecretsError will be raised
        api_username = self._secrets_resolver.resolve_secret(
            service_name="openreview",
            reference_name="username",
            required=True,
        )
        api_password = self._secrets_resolver.resolve_secret(
            service_name="openreview",
            reference_name="password",
            required=True,
        )

        return ResolvedOpenReviewConfig(
            target_venue_ids=target_venue_ids,
            api_version=api_version,
            mapping_profile=mapping_profile,
            mapping_rules=mapping_rules,
            venue_type=venue_type,
            track=track_query,
            api_username=api_username,
            api_password=api_password,
        )
