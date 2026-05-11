"""Unit tests for OpenReviewPrimaryWorkflow.

Rules:
- NO live MongoDB connections
- NO live API calls
- ALL external dependencies must be mocked
"""

from unittest.mock import Mock, patch


import pytest

from skg_pipeline.app.workflows.stage1_primary.openreview_flow import (
    OpenReviewPrimaryWorkflow,
)
from skg_pipeline.contracts.models.paper_blocks.governance import FailureType


class TestOpenReviewPrimaryWorkflowUnit:
    """Unit tests for workflow logic in isolation."""

    def test_execute_resolves_config_with_venue_year_track(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
    ):
        """Verify config manager is called with correct lookup dict."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        # Mock ConfigManager
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        # Mock worker to yield empty batches
        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([])

            # Action
            result = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021, "track": "conference"},
            )

        # Assert
        workflow.config_manager.resolve_config.assert_called_once_with(
            {"venue": "neurips", "year": "2021", "track": "conference"}
        )
        assert result["processed_count"] == 0
        assert result["failed_count"] == 0
        assert "message" in result

    def test_execute_emits_structured_lifecycle_events(
        self,
        caplog,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
    ):
        """Verify workflow emits structured started/completed lifecycle events."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([])
            with caplog.at_level(
                "INFO",
                logger="skg_pipeline.app.workflows.stage1_primary.openreview_flow",
            ):
                workflow.execute(
                    job_id="job_1",
                    run_id="run_1",
                    config={"venue": "neurips", "year": 2021},
                )

        events = [getattr(record, "event", None) for record in caplog.records]
        assert "stage1_openreview_collection_started" in events
        assert "stage1_openreview_collection_completed" in events

    def test_execute_iterates_all_target_venues(
        self, mock_runtime_config, mock_paper_repo, mock_raw_repo, mock_secrets_resolver
    ):
        """Verify workflow processes ALL venue IDs from resolved config."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        # Mock ConfigManager with 2 venue IDs
        mock_config = Mock()
        mock_config.target_venue_ids = [
            "NeurIPS.cc/2021/Conference",
            "NeurIPS.cc/2021/Track/Datasets",
        ]
        mock_config.api_version = "v2"
        mock_config.mapping_profile = "neurips_2021"
        mock_config.mapping_rules = {}
        mock_config.venue_type = "conference"

        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = mock_config

        # Mock worker to yield empty batches
        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([])

            # Action
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021},
            )

        # Assert: process_venue called exactly 2 times
        assert mock_worker.process_venue.call_count == 2

        # Verify each call has correct venue_id
        calls = mock_worker.process_venue.call_args_list
        assert calls[0][1]["venue_id"] == "NeurIPS.cc/2021/Conference"
        assert calls[1][1]["venue_id"] == "NeurIPS.cc/2021/Track/Datasets"

    def test_pack_patches_slices_only_stage1_blocks(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        test_paper_document,
    ):
        """Verify _pack_patches() extracts stage1 blocks with individual governance fields."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        # Action
        patches = workflow._pack_patches([test_paper_document])

        # Assert
        assert len(patches) == 1
        patch_dict = patches[0]
        assert patch_dict["paper_id"] == test_paper_document.paper_id
        assert "blocks" in patch_dict

        blocks = patch_dict["blocks"]
        # 5 keys: core + source.openreview + source.raw_references + audit
        # + governance.state (individual field write)
        assert len(blocks) == 5
        assert set(blocks.keys()) == {
            "core",
            "source.openreview",
            "source.raw_references",
            "audit",
            "governance.state",
        }

        # Verify no other blocks present
        assert "source.arxiv" not in blocks
        assert "citations" not in blocks
        assert "semantics" not in blocks
        assert "governance" not in blocks  # Full block not written — individual fields only

        # Verify governance field written as individual dot-notation key
        assert blocks["governance.state"] == "METADATA_COLLECTED"

    def test_execute_writes_raw_responses_then_patches(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify correct write order: raw_responses inserted BEFORE domain patches."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        # Create batch
        batch = {
            "domain_data": [test_paper_document] * 5,
            "raw_responses": [test_raw_response_success] * 5,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])

            # Action
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021},
            )

        # Assert: insert_responses called before bulk_patch_blocks
        assert mock_raw_repo.insert_responses.call_count == 1
        assert mock_paper_repo.bulk_patch_blocks.call_count == 1

        # Verify order: insert_responses called first
        assert (
            mock_raw_repo.insert_responses.call_args_list[0][0][0]
            == batch["raw_responses"]
        )
        patches_arg = mock_paper_repo.bulk_patch_blocks.call_args_list[0][0][0]
        assert len(patches_arg) == 5

    def test_execute_aggregates_metrics_across_batches(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
        test_raw_response_failure,
    ):
        """Verify metrics counters accumulate correctly across multiple batches."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        # Create 3 batches with different counts
        batch1 = {
            "domain_data": [test_paper_document] * 100,
            "raw_responses": [test_raw_response_success] * 100
            + [test_raw_response_failure] * 2,
        }
        batch2 = {
            "domain_data": [test_paper_document] * 150,
            "raw_responses": [test_raw_response_success] * 150
            + [test_raw_response_failure] * 5,
        }
        batch3 = {
            "domain_data": [test_paper_document] * 200,
            "raw_responses": [test_raw_response_success] * 200
            + [test_raw_response_failure] * 3,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch1, batch2, batch3])

            # Action
            result = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021},
            )

        # Assert
        assert result["processed_count"] == 450  # 100 + 150 + 200
        assert result["failed_count"] == 10  # 2 + 5 + 3
        assert "message" in result

    def test_execute_constructs_venue_context_correctly(
        self, mock_runtime_config, mock_paper_repo, mock_raw_repo, mock_secrets_resolver
    ):
        """Verify venue_context dict passed to worker has correct structure and values."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        # Mock ConfigManager
        mock_config = Mock()
        mock_config.target_venue_ids = ["NeurIPS.cc/2021/Conference"]
        mock_config.api_version = "v2"
        mock_config.mapping_profile = "neurips_2021"
        mock_config.mapping_rules = {}
        mock_config.venue_type = "conference"

        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = mock_config

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([])

            # Action
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={
                    "venue": "neurips",
                    "year": 2021,
                    "track": "conference",
                },
            )

        # Assert
        call_kwargs = mock_worker.process_venue.call_args[1]
        venue_context = call_kwargs["venue_context"]

        # Verify venue_context structure matches mapper expectations
        # Keys: name (venue name), year (int), type (venue type), track (conference/datasets_and_benchmarks)
        assert venue_context["name"] == "neurips"
        assert venue_context["year"] == 2021
        assert venue_context["type"] == "conference"
        assert venue_context["track"] == "conference"
        assert len(venue_context) == 4

    def test_execute_returns_correct_metrics_schema(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
        test_raw_response_failure,
    ):
        """Verify return dict has exact required keys for orchestrator integration."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        # Create batch with 10 papers, 1 failure
        batch = {
            "domain_data": [test_paper_document] * 10,
            "raw_responses": [test_raw_response_success] * 10
            + [test_raw_response_failure],
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])

            # Action
            result = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021},
            )

        # Assert schema
        assert isinstance(result, dict)
        assert set(result.keys()) == {"processed_count", "failed_count", "message"}
        assert isinstance(result["processed_count"], int)
        assert isinstance(result["failed_count"], int)
        assert isinstance(result["message"], str)
        assert result["processed_count"] >= 0
        assert result["failed_count"] >= 0
        assert len(result["message"]) > 0

    def test_pack_patches_empty_input_returns_empty_list(
        self, mock_runtime_config, mock_paper_repo, mock_raw_repo, mock_secrets_resolver
    ):
        """Verify no errors on edge case (empty batch)."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        # Action
        patches = workflow._pack_patches([])

        # Assert
        assert patches == []
        assert isinstance(patches, list)

    # ------------------------------------------------------------------
    # T-P01: _classify_openreview_error tests
    # ------------------------------------------------------------------

    def test_classify_error_value_error_is_terminal(
        self, mock_runtime_config, mock_paper_repo, mock_raw_repo, mock_secrets_resolver
    ):
        """ValueError (config/auth error per spec §7.7.3) => TERMINAL regardless of tier."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        result = workflow._classify_openreview_error(
            ValueError("validation failed"),
            error_tier="per_paper",
        )
        assert result == FailureType.TERMINAL

    def test_classify_error_value_error_per_batch_is_terminal(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
    ):
        """ValueError at per_batch tier (config/auth errors per spec §7.7.3) => TERMINAL."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        # ValueError at per_batch tier should be TERMINAL (config/auth errors)
        result = workflow._classify_openreview_error(
            ValueError("missing job_id"),
            error_tier="per_batch",
            attempt_count=1,
            max_attempts=3,
        )
        assert result == FailureType.TERMINAL

    def test_classify_error_timeout_is_transient_first_attempt(
        self, mock_runtime_config, mock_paper_repo, mock_raw_repo, mock_secrets_resolver
    ):
        """Timeout on first attempt => TRANSIENT."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        result = workflow._classify_openreview_error(
            TimeoutError("connection timed out"),
            error_tier="per_batch",
            attempt_count=1,
            max_attempts=3,
        )
        assert result == FailureType.TRANSIENT

    def test_classify_error_timeout_upgrades_to_terminal_after_max_attempts(
        self, mock_runtime_config, mock_paper_repo, mock_raw_repo, mock_secrets_resolver
    ):
        """Timeout after max attempts => TERMINAL (auto-upgrade)."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        result = workflow._classify_openreview_error(
            TimeoutError("still timing out"),
            error_tier="per_batch",
            attempt_count=3,
            max_attempts=3,
        )
        assert result == FailureType.TERMINAL

    def test_classify_error_unknown_transient_first_attempt(
        self, mock_runtime_config, mock_paper_repo, mock_raw_repo, mock_secrets_resolver
    ):
        """Unknown RuntimeError on first attempt => TRANSIENT (fallback)."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        result = workflow._classify_openreview_error(
            RuntimeError("unexpected"),
            error_tier="per_batch",
            attempt_count=1,
        )
        assert result == FailureType.TRANSIENT

    def test_classify_error_unknown_upgrades_to_terminal_after_max_attempts(
        self, mock_runtime_config, mock_paper_repo, mock_raw_repo, mock_secrets_resolver
    ):
        """Unknown error after max attempts => TERMINAL (auto-upgrade fallback)."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        result = workflow._classify_openreview_error(
            RuntimeError("still unexpected"),
            error_tier="per_batch",
            attempt_count=3,
            max_attempts=3,
        )
        assert result == FailureType.TERMINAL

    def test_classify_error_validationerror_class_name_match(
        self, mock_runtime_config, mock_paper_repo, mock_raw_repo, mock_secrets_resolver
    ):
        """Custom exception with 'ValidationError' in class name => TERMINAL."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        class MyValidationError(Exception):
            pass

        result = workflow._classify_openreview_error(
            MyValidationError("bad data"),
            error_tier="per_batch",
        )
        assert result == FailureType.TERMINAL

    def test_classify_error_per_paper_unknown_is_terminal(
        self, mock_runtime_config, mock_paper_repo, mock_raw_repo, mock_secrets_resolver
    ):
        """Per-paper unknown exceptions => TERMINAL (deterministic data issue)."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        result = workflow._classify_openreview_error(
            RuntimeError("per-paper failure"),
            error_tier="per_paper",
            attempt_count=1,
        )
        assert result == FailureType.TERMINAL

    # ------------------------------------------------------------------
    # End T-P01 tests
    # ------------------------------------------------------------------

    def test_execute_config_validation_missing_venue(
        self, mock_runtime_config, mock_paper_repo, mock_raw_repo, mock_secrets_resolver
    ):
        """Verify KeyError is raised if config missing 'venue' key."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        # Action & Assert
        with pytest.raises(KeyError):
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"year": 2021},  # Missing venue
            )

    def test_execute_config_validation_missing_year_and_years(
        self, mock_runtime_config, mock_paper_repo, mock_raw_repo, mock_secrets_resolver
    ):
        """Verify ValueError is raised if config missing both 'year' and 'years'."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        # Action & Assert
        from skg_pipeline.app.orchestrators.error_taxonomy import FatalConfigError

        with pytest.raises(FatalConfigError) as exc_info:
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips"},  # Missing year and years
            )

        assert "year" in str(exc_info.value) and "years" in str(exc_info.value)

    def test_execute_multi_year_support_with_years_list(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify multi-year collection via config['years'] list."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        workflow.config_manager = Mock()
        # Mock resolve_config to return same config each time (one per year)
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        batch = {
            "domain_data": [test_paper_document] * 50,
            "raw_responses": [test_raw_response_success] * 50,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            # Return a new iterator for each year (3 calls = 3 years)
            mock_worker.process_venue.side_effect = [
                iter([batch]),
                iter([batch]),
                iter([batch]),
            ]

            # Action: collect 3 years
            result = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "years": [2021, 2022, 2023]},
            )

        # Assert: resolve_config called 3 times (once per year)
        assert workflow.config_manager.resolve_config.call_count == 3

        # Verify each call resolves for the correct year
        calls = workflow.config_manager.resolve_config.call_args_list
        assert calls[0][0][0] == {"venue": "neurips", "year": "2021", "track": "all"}
        assert calls[1][0][0] == {"venue": "neurips", "year": "2022", "track": "all"}
        assert calls[2][0][0] == {"venue": "neurips", "year": "2023", "track": "all"}

        # Verify metrics accumulated across all years
        # Each year processes 1 batch with 50 papers
        assert result["processed_count"] == 150  # 50 * 3 years
        assert result["failed_count"] == 0
        assert "3 year" in result["message"]

    def test_execute_single_year_via_years_list_with_one_element(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify config['years'] with single element [2021] works correctly."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        batch = {
            "domain_data": [test_paper_document] * 100,
            "raw_responses": [test_raw_response_success] * 100,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])

            # Action: collect 1 year via years list
            result = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "years": [2021]},
            )

        # Assert
        assert workflow.config_manager.resolve_config.call_count == 1
        assert result["processed_count"] == 100
        assert "1 year" in result["message"]

    @pytest.mark.parametrize("execution_mode", ["run", "continue", "reprocess"])
    def test_execute_uses_same_source_request_shape_across_modes(
        self,
        execution_mode,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
    ):
        """OpenReview is source-driven; all modes keep the same source request."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([])
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021, "execution_mode": execution_mode},
            )

        workflow.config_manager.resolve_config.assert_called_once_with(
            {"venue": "neurips", "year": "2021", "track": "all"}
        )

    def test_execute_metrics_accumulation_across_years_with_failures(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        test_paper_document,
        test_raw_response_success,
        test_raw_response_failure,
    ):
        """Verify metrics accumulate correctly across multiple years with failures."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )

        # Mock ConfigManager with different results per year
        def resolve_config_side_effect(source_request):
            mock_config = Mock()
            mock_config.target_venue_ids = ["NeurIPS.cc/2021/Conference"]
            mock_config.api_version = "v2"
            mock_config.mapping_rules = {}
            mock_config.venue_type = "conference"
            return mock_config

        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.side_effect = resolve_config_side_effect

        # Create batches with different failure rates per year
        batch_2021 = {
            "domain_data": [test_paper_document] * 100,
            "raw_responses": [test_raw_response_success] * 100
            + [test_raw_response_failure] * 2,
        }
        batch_2022 = {
            "domain_data": [test_paper_document] * 75,
            "raw_responses": [test_raw_response_success] * 75
            + [test_raw_response_failure] * 5,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            # First call returns batch_2021, second returns batch_2022
            mock_worker.process_venue.side_effect = [
                iter([batch_2021]),
                iter([batch_2022]),
            ]

            # Action
            result = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "years": [2021, 2022]},
            )

        # Assert
        assert result["processed_count"] == 175  # 100 + 75
        assert result["failed_count"] == 7  # 2 + 5
        assert "2 year" in result["message"]

    # ------------------------------------------------------------------
    # T-P02: module_completion + module_failures writes
    # ------------------------------------------------------------------

    def test_execute_writes_module_completion_on_success(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify successfully mapped papers get module_completion = True in patches."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        batch = {
            "domain_data": [test_paper_document],
            "raw_responses": [test_raw_response_success],
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021},
            )

        # Assert: bulk_patch_blocks called with patches containing module_completion
        patches_arg = mock_paper_repo.bulk_patch_blocks.call_args[0][0]
        assert len(patches_arg) == 1
        p0 = patches_arg[0]
        blocks = p0["blocks"]
        assert blocks["governance.module_completion.openreview_collection"] is True

    def test_execute_writes_module_completion_for_all_papers_in_batch(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify ALL papers in a batch get module_completion = True."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        batch = {
            "domain_data": [test_paper_document] * 5,
            "raw_responses": [test_raw_response_success] * 5,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021},
            )

        # Assert: every patch has module_completion.openreview_collection = True
        patches_arg = mock_paper_repo.bulk_patch_blocks.call_args[0][0]
        assert len(patches_arg) == 5
        for p in patches_arg:
            assert (
                p["blocks"]["governance.module_completion.openreview_collection"]
                is True
            )

    def test_execute_module_completion_not_written_on_empty_batch(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
    ):
        """Verify no patches generated when domain_data is empty (no crash)."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        # Empty batch — all notes failed
        batch = {"domain_data": [], "raw_responses": []}

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021},
            )

        # Assert: bulk_patch_blocks NOT called (no patches to write)
        mock_paper_repo.bulk_patch_blocks.assert_not_called()

    def test_execute_module_completion_does_not_write_for_failed_papers(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
        test_raw_response_failure,
    ):
        """Verify failed papers (no PaperDocument) don't get module_failures patches.

        Failed papers have no paper_id → no MongoDB document to write to.
        Module_failures cannot be written for Stage 1 per-paper errors because
        the paper does not exist yet. The raw_responses are already in the DLQ.
        """
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        # 3 success + 2 failed responses
        batch = {
            "domain_data": [test_paper_document] * 3,
            "raw_responses": [test_raw_response_success] * 3
            + [test_raw_response_failure] * 2,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            result = workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021},
            )

        # Assert: only 3 patches (one per successful paper)
        patches_arg = mock_paper_repo.bulk_patch_blocks.call_args[0][0]
        assert len(patches_arg) == 3
        for p in patches_arg:
            blocks = p["blocks"]
            assert (
                blocks["governance.module_completion.openreview_collection"] is True
            )
            # module_failures should NOT be present (no paper_id for failed papers)
            assert (
                "governance.module_failures.openreview_collection"
                not in blocks
            )

        # Assert: metrics reflect actual counts
        assert result["processed_count"] == 3
        assert result["failed_count"] == 2

    def test_execute_module_completion_across_multiple_batches(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify module_completion is written per-batch, not accumulated."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        batch1 = {
            "domain_data": [test_paper_document] * 2,
            "raw_responses": [test_raw_response_success] * 2,
        }
        batch2 = {
            "domain_data": [test_paper_document] * 3,
            "raw_responses": [test_raw_response_success] * 3,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch1, batch2])
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021},
            )

        # Assert: bulk_patch_blocks called TWICE (once per batch)
        assert mock_paper_repo.bulk_patch_blocks.call_count == 2

        # First batch: 2 patches, all with module_completion = True
        first_patches = mock_paper_repo.bulk_patch_blocks.call_args_list[0][0][0]
        assert len(first_patches) == 2
        for p in first_patches:
            assert (
                p["blocks"]["governance.module_completion.openreview_collection"]
                is True
            )

        # Second batch: 3 patches, all with module_completion = True
        second_patches = mock_paper_repo.bulk_patch_blocks.call_args_list[1][0][0]
        assert len(second_patches) == 3
        for p in second_patches:
            assert (
                p["blocks"]["governance.module_completion.openreview_collection"]
                is True
            )

    def test_execute_module_completion_key_format(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify the exact dot-notation key format for module_completion."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        batch = {
            "domain_data": [test_paper_document],
            "raw_responses": [test_raw_response_success],
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021},
            )

        patches_arg = mock_paper_repo.bulk_patch_blocks.call_args[0][0]
        p0 = patches_arg[0]
        blocks = p0["blocks"]

        # Verify the exact key: governance.module_completion.openreview_collection
        assert "governance.module_completion.openreview_collection" in blocks

        # Verify no full governance block (enforced by _pack_patches + PESSM design)
        assert "governance" not in blocks  # Full block not written — dot-notation only

        # Verify module_failures is NOT written (no failures in this batch)
        assert "governance.module_failures.openreview_collection" not in blocks

    # ------------------------------------------------------------------
    # T-P04: Continue-mode skip-check (find_projections)
    # ------------------------------------------------------------------

    def test_continue_skips_completed_papers(
        self,
        caplog,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify continue mode skips papers already marked as completed."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        # Create 5 papers with distinct hex paper_ids
        papers = [
            test_paper_document.model_copy(update={"paper_id": f"{i:064x}"})
            for i in range(5)
        ]

        # Mock find_projections: 2 papers are already completed
        mock_paper_repo.find_projections.return_value = iter([
            {"paper_id": f"{i:064x}"} for i in [0, 2]
        ])

        batch = {
            "domain_data": papers,
            "raw_responses": [test_raw_response_success] * 5,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            with caplog.at_level(
                "INFO",
                logger="skg_pipeline.app.workflows.stage1_primary.openreview_flow",
            ):
                result = workflow.execute(
                    job_id="job_1",
                    run_id="run_1",
                    config={
                        "venue": "neurips",
                        "year": 2021,
                        "execution_mode": "continue",
                    },
                )

        # Assert: only 3 patches written (5 total - 2 skipped)
        patches_arg = mock_paper_repo.bulk_patch_blocks.call_args[0][0]
        assert len(patches_arg) == 3
        patch_ids = {p["paper_id"] for p in patches_arg}
        assert f"{0:064x}" not in patch_ids
        assert f"{2:064x}" not in patch_ids
        assert f"{1:064x}" in patch_ids
        assert f"{3:064x}" in patch_ids
        assert f"{4:064x}" in patch_ids

        # Verify metrics: processed_count counts ALL papers mapped from API,
        # not just the 3 patches written (see A02 fix)
        assert result["processed_count"] == 5
        assert result["failed_count"] == 0

        # Verify skipped events logged
        events = [getattr(record, "event", None) for record in caplog.records]
        skipped_events = [
            e for e in events if e == "stage1_openreview_paper_skipped"
        ]
        assert len(skipped_events) == 2

        # Verify each skipped event has the correct reason
        skipped_records = [
            r
            for r in caplog.records
            if getattr(r, "event", None) == "stage1_openreview_paper_skipped"
        ]
        for rec in skipped_records:
            assert getattr(rec, "reason", None) == "already_completed"

    def test_continue_all_papers_skipped(
        self,
        caplog,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify when ALL papers are completed, no patches are written."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        # Create 3 papers
        papers = [
            test_paper_document.model_copy(update={"paper_id": f"{i:064x}"})
            for i in range(3)
        ]

        # Mock find_projections: ALL papers are already completed
        mock_paper_repo.find_projections.return_value = iter([
            {"paper_id": f"{i:064x}"} for i in range(3)
        ])

        batch = {
            "domain_data": papers,
            "raw_responses": [test_raw_response_success] * 3,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            with caplog.at_level(
                "INFO",
                logger="skg_pipeline.app.workflows.stage1_primary.openreview_flow",
            ):
                result = workflow.execute(
                    job_id="job_1",
                    run_id="run_1",
                    config={
                        "venue": "neurips",
                        "year": 2021,
                        "execution_mode": "continue",
                    },
                )

        # Assert: no patches written (all skipped)
        mock_paper_repo.bulk_patch_blocks.assert_not_called()

        # Verify metrics: processed_count counts ALL papers mapped from API,
        # not just patches written (see A02 fix)
        assert result["processed_count"] == 3
        assert result["failed_count"] == 0

        # Verify all 3 skipped events
        events = [getattr(record, "event", None) for record in caplog.records]
        skipped_events = [
            e for e in events if e == "stage1_openreview_paper_skipped"
        ]
        assert len(skipped_events) == 3

    def test_run_mode_does_not_skip(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify run mode processes all papers without skip-check."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        # Create 3 papers (would be "completed" in MongoDB, but run mode ignores it)
        papers = [
            test_paper_document.model_copy(update={"paper_id": f"{i:064x}"})
            for i in range(3)
        ]

        batch = {
            "domain_data": papers,
            "raw_responses": [test_raw_response_success] * 3,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={"venue": "neurips", "year": 2021, "execution_mode": "run"},
            )

        # Assert: find_projections NOT called (run mode skips continue logic)
        mock_paper_repo.find_projections.assert_not_called()

        # Assert: all 3 patches written
        patches_arg = mock_paper_repo.bulk_patch_blocks.call_args[0][0]
        assert len(patches_arg) == 3

    def test_reprocess_mode_does_not_skip(
        self,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify reprocess mode processes all papers without skip-check."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        papers = [
            test_paper_document.model_copy(update={"paper_id": f"{i:064x}"})
            for i in range(3)
        ]

        batch = {
            "domain_data": papers,
            "raw_responses": [test_raw_response_success] * 3,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            workflow.execute(
                job_id="job_1",
                run_id="run_1",
                config={
                    "venue": "neurips",
                    "year": 2021,
                    "execution_mode": "reprocess",
                },
            )

        # Assert: find_projections NOT called (reprocess mode skips continue logic)
        mock_paper_repo.find_projections.assert_not_called()

        # Assert: all 3 patches written
        patches_arg = mock_paper_repo.bulk_patch_blocks.call_args[0][0]
        assert len(patches_arg) == 3

    # ------------------------------------------------------------------
    # T-P05: PESSM logging event tests
    # ------------------------------------------------------------------

    def test_emits_paper_completed_event(
        self,
        caplog,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify stage1_openreview_paper_completed event is emitted for mapped papers."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        batch = {
            "domain_data": [test_paper_document],
            "raw_responses": [test_raw_response_success],
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            with caplog.at_level(
                "INFO",
                logger="skg_pipeline.app.workflows.stage1_primary.openreview_flow",
            ):
                workflow.execute(
                    job_id="job_1",
                    run_id="run_1",
                    config={"venue": "neurips", "year": 2021},
                )

        # Verify completed event
        events = [getattr(record, "event", None) for record in caplog.records]
        assert "stage1_openreview_paper_completed" in events

        completed_records = [
            r
            for r in caplog.records
            if getattr(r, "event", None) == "stage1_openreview_paper_completed"
        ]
        assert len(completed_records) == 1
        rec = completed_records[0]
        assert getattr(rec, "paper_id", None) == test_paper_document.paper_id
        assert getattr(rec, "module_completion", None) is True

    def test_emits_paper_skipped_event(
        self,
        caplog,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify stage1_openreview_paper_skipped event is emitted for skipped papers."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        papers = [
            test_paper_document.model_copy(update={"paper_id": f"{i:064x}"})
            for i in range(3)
        ]

        # Mock find_projections: paper 0 is completed
        mock_paper_repo.find_projections.return_value = iter([
            {"paper_id": f"{0:064x}"}
        ])

        batch = {
            "domain_data": papers,
            "raw_responses": [test_raw_response_success] * 3,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            with caplog.at_level(
                "INFO",
                logger="skg_pipeline.app.workflows.stage1_primary.openreview_flow",
            ):
                workflow.execute(
                    job_id="job_1",
                    run_id="run_1",
                    config={
                        "venue": "neurips",
                        "year": 2021,
                        "execution_mode": "continue",
                    },
                )

        # Verify skipped event
        events = [getattr(record, "event", None) for record in caplog.records]
        assert "stage1_openreview_paper_skipped" in events

        skipped_records = [
            r
            for r in caplog.records
            if getattr(r, "event", None) == "stage1_openreview_paper_skipped"
        ]
        assert len(skipped_records) == 1
        rec = skipped_records[0]
        assert getattr(rec, "paper_id", None) == f"{0:064x}"
        assert getattr(rec, "reason", None) == "already_completed"

    def test_emits_paper_failed_event(
        self,
        caplog,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
        test_raw_response_failure,
    ):
        """Verify stage1_openreview_paper_failed event is emitted for failed responses."""
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        # 2 success + 1 failure
        batch = {
            "domain_data": [test_paper_document] * 2,
            "raw_responses": [test_raw_response_success] * 2
            + [test_raw_response_failure],
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            with caplog.at_level(
                "INFO",
                logger="skg_pipeline.app.workflows.stage1_primary.openreview_flow",
            ):
                workflow.execute(
                    job_id="job_1",
                    run_id="run_1",
                    config={"venue": "neurips", "year": 2021},
                )

        # Verify failed event
        events = [getattr(record, "event", None) for record in caplog.records]
        assert "stage1_openreview_paper_failed" in events

        failed_records = [
            r
            for r in caplog.records
            if getattr(r, "event", None) == "stage1_openreview_paper_failed"
        ]
        assert len(failed_records) == 1
        rec = failed_records[0]
        assert getattr(rec, "paper_id", None) == test_raw_response_failure.response_id
        assert getattr(rec, "error_type", None) == "TERMINAL"
        assert getattr(rec, "error_code", None) is not None
        assert getattr(rec, "error_message", None) is not None
        assert "Validation Error" in getattr(rec, "error_message", "")

    # ------------------------------------------------------------------
    # T-P04/T-P05: Dual-read fallback (legacy papers)
    # ------------------------------------------------------------------

    def test_dual_read_fallback_legacy_papers(
        self,
        caplog,
        mock_runtime_config,
        mock_paper_repo,
        mock_raw_repo,
        mock_secrets_resolver,
        resolved_config_fixture,
        test_paper_document,
        test_raw_response_success,
    ):
        """Verify legacy papers (no module_completion key) are treated as not processed and collected.

        Legacy papers created before the PESSM control-plane was introduced will
        not have `governance.module_completion.openreview_collection`. The MongoDB
        query `find_projections` filters for papers WITH this flag only, so legacy
        papers are not matched and are reprocessed.
        """
        workflow = OpenReviewPrimaryWorkflow(
            runtime_config=mock_runtime_config,
            paper_repo=mock_paper_repo,
            raw_repo=mock_raw_repo,
            secrets_resolver=mock_secrets_resolver,
        )
        workflow.config_manager = Mock()
        workflow.config_manager.resolve_config.return_value = resolved_config_fixture

        papers = [
            test_paper_document.model_copy(update={"paper_id": f"{i:064x}"})
            for i in range(3)
        ]

        # Mock find_projections: NO papers matched because they lack module_completion flag.
        # This simulates legacy papers that were created before the field existed.
        mock_paper_repo.find_projections.return_value = iter([])

        batch = {
            "domain_data": papers,
            "raw_responses": [test_raw_response_success] * 3,
        }

        with patch(
            "skg_pipeline.app.workflows.stage1_primary.openreview_flow.openreview_worker"
        ) as mock_worker:
            mock_worker.process_venue.return_value = iter([batch])
            with caplog.at_level(
                "INFO",
                logger="skg_pipeline.app.workflows.stage1_primary.openreview_flow",
            ):
                result = workflow.execute(
                    job_id="job_1",
                    run_id="run_1",
                    config={
                        "venue": "neurips",
                        "year": 2021,
                        "execution_mode": "continue",
                    },
                )

        # Assert: all 3 papers processed (no papers were skipped)
        patches_arg = mock_paper_repo.bulk_patch_blocks.call_args[0][0]
        assert len(patches_arg) == 3
        assert result["processed_count"] == 3
        assert result["failed_count"] == 0

        # Verify NO skipped events (no papers had the module_completion flag)
        events = [getattr(record, "event", None) for record in caplog.records]
        assert "stage1_openreview_paper_skipped" not in events
