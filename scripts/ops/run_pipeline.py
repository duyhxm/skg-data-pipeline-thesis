#!/usr/bin/env python3
"""
Pipeline Orchestrator CLI — Run, continue, or reprocess pipeline jobs.

Usage:
    uv run python scripts/ops/run_pipeline.py run --job-id JOB_ID --modules MODULE1 MODULE2... --collectors-config \
          JSON_CONFIG
    uv run python scripts/ops/run_pipeline.py continue --job-id JOB_ID
    uv run python scripts/ops/run_pipeline.py reprocess --job-id JOB_ID --from-module MODULE_NAME
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from skg_pipeline.app.orchestrators.bootstrapper import PipelineBootstrapper
from skg_pipeline.app.orchestrators.error_taxonomy import FatalPipelineError
from skg_pipeline.app.orchestrators.pipeline_engine import PipelineEngine
from skg_pipeline.app.orchestrators.shutdown_coordinator import ShutdownCoordinator
from skg_pipeline.contracts.models.enums import ModuleEnum

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def get_project_root() -> Path:
    """Get project root directory."""
    return Path(__file__).parent.parent.parent


def main():
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Pipeline Orchestrator CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # === RUN subcommand ===
    run_parser = subparsers.add_parser("run", help="Start a new pipeline job")
    run_parser.add_argument(
        "--job-id", required=False, type=str, help="Unique job identifier"
    )
    run_parser.add_argument(
        "--all-jobs",
        action="store_true",
        help="Run for all known job IDs from repository",
    )
    run_parser.add_argument(
        "--modules",
        required=True,
        nargs="+",
        type=str,
        help="Modules to execute (space-separated ModuleEnum values)",
    )
    run_parser.add_argument(
        "--collectors-config",
        required=True,
        type=str,
        help="JSON string with collectors configuration",
    )

    # === CONTINUE subcommand ===
    continue_parser = subparsers.add_parser("continue", help="Resume a pipeline job")
    continue_parser.add_argument(
        "--job-id", required=True, type=str, help="Unique job identifier"
    )

    # === REPROCESS subcommand ===
    reprocess_parser = subparsers.add_parser(
        "reprocess", help="Reprocess from a specific module"
    )
    reprocess_parser.add_argument(
        "--job-id", required=True, type=str, help="Unique job identifier"
    )
    reprocess_parser.add_argument(
        "--from-module", required=True, type=str, help="Module name to reprocess from"
    )

    # Parse arguments
    args = parser.parse_args()

    # Validate command is provided
    if not args.command:
        parser.print_help()
        return 2

    # Get config path (hardcoded)
    config_path = get_project_root() / "config"

    try:
        # Bootstrap orchestrator
        shutdown = ShutdownCoordinator()
        shutdown.install_signal_handlers()
        logger.info("Bootstrapping orchestrator...")
        context = PipelineBootstrapper.bootstrap(config_path, shutdown=shutdown)
        engine = PipelineEngine(context)

        # Dispatch to appropriate command
        if args.command == "run":
            return _handle_run(engine, context, args)
        elif args.command == "continue":
            return _handle_continue(engine, args)
        elif args.command == "reprocess":
            return _handle_reprocess(engine, args)
        else:
            logger.error(f"Unknown command: {args.command}")
            return 2

    except FatalPipelineError as e:
        logger.error(f"Pipeline error: {e.message} (code: {e.error_code})")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return 2


def _handle_run(engine: PipelineEngine, context, args) -> int:
    """Handle 'run' subcommand."""
    has_job_id = bool(args.job_id)
    has_all_jobs = bool(args.all_jobs)
    if has_job_id == has_all_jobs:
        logger.error("Exactly one of --job-id or --all-jobs must be provided for run")
        return 2

    if has_job_id:
        logger.info(f"Starting job: {args.job_id}")
    else:
        logger.info("Starting run for all jobs")

    # Parse modules
    try:
        target_modules = []
        for module_str in args.modules:
            try:
                module = ModuleEnum[module_str.upper()]
                target_modules.append(module)
            except KeyError:
                logger.error(f"Unknown module: {module_str}")
                return 2
    except Exception as e:
        logger.error(f"Failed to parse modules: {e}")
        return 2

    # Parse collectors config
    try:
        collectors_config = json.loads(args.collectors_config)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in --collectors-config: {e}")
        return 2

    # Execute
    try:
        if has_job_id:
            exit_code = engine.run_job(args.job_id, target_modules, collectors_config)
            logger.info(f"Job completed with exit code: {exit_code}")
            return exit_code

        any_failed = False
        job_ids = context.job_repo.get_all_job_ids()
        for job_id in job_ids:
            try:
                exit_code = engine.run_job(job_id, target_modules, collectors_config)
                logger.info(f"Job {job_id} completed with exit code: {exit_code}")
                if exit_code in {
                    ShutdownCoordinator.EXIT_SIGINT_DEFAULT,
                    ShutdownCoordinator.EXIT_SIGTERM_DEFAULT,
                }:
                    logger.warning(
                        "Stopping --all-jobs run due to cooperative shutdown (exit_code=%s)",
                        exit_code,
                    )
                    return exit_code
                if exit_code != 0:
                    any_failed = True
                    logger.error(f"Job {job_id} failed with exit code: {exit_code}")
            except FatalPipelineError as e:
                any_failed = True
                logger.error(f"Job {job_id} failed: {e.message}")

        return 1 if any_failed else 0
    except FatalPipelineError as e:
        logger.error(f"Job failed: {e.message}")
        return 1


def _handle_continue(engine: PipelineEngine, args) -> int:
    """Handle 'continue' subcommand."""
    logger.info(f"Continuing job: {args.job_id}")

    try:
        exit_code = engine.continue_job(args.job_id)
        logger.info(f"Job completed with exit code: {exit_code}")
        return exit_code
    except FatalPipelineError as e:
        logger.error(f"Job failed: {e.message}")
        return 1


def _handle_reprocess(engine: PipelineEngine, args) -> int:
    """Handle 'reprocess' subcommand."""
    logger.info(f"Reprocessing job {args.job_id} from module: {args.from_module}")

    # Parse from_module
    try:
        from_module = ModuleEnum[args.from_module.upper()]
    except KeyError:
        logger.error(f"Unknown module: {args.from_module}")
        return 2

    try:
        exit_code = engine.reprocess_job(args.job_id, from_module)
        logger.info(f"Job completed with exit code: {exit_code}")
        return exit_code
    except FatalPipelineError as e:
        logger.error(f"Job failed: {e.message}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
