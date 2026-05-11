"""CLI entrypoint for HITL export/import tool."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Sequence

from skg_pipeline.config import load_runtime_config
from skg_pipeline.config.secrets_resolver import build_secrets_resolver
from skg_pipeline.infrastructure.persistence.mongo_client import MongoClientFactory
from skg_pipeline.infrastructure.persistence.paper_repository import PaperRepository
from skg_pipeline.tools.hitl.engine import HITLEngine


def build_parser() -> ArgumentParser:
    """Build and return the HITL argument parser."""
    parser = ArgumentParser(prog="skg_pipeline.tools.hitl.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export", help="Export quarantined rows to HITL CSV.")
    export_parser.add_argument("--profile", required=True, help="HITL profile name.")
    export_parser.add_argument(
        "--format",
        choices=("csv", "jsonl"),
        default="csv",
        help="Export format (csv|jsonl).",
    )
    export_parser.add_argument("--job-id", required=False, help="Pipeline job identifier.")
    export_parser.add_argument("--run-id", required=False, help="Optional HITL run_id.")
    export_parser.add_argument(
        "--out",
        required=False,
        help="Optional override CSV output path.",
    )

    import_parser = subparsers.add_parser("import", help="Import reviewed HITL CSV decisions.")
    import_parser.add_argument("--profile", required=True, help="HITL profile name.")
    import_parser.add_argument(
        "--format",
        choices=("csv", "jsonl"),
        required=True,
        help="Import format (csv|jsonl).",
    )
    import_parser.add_argument(
        "--in",
        dest="in_path",
        required=True,
        help="Input reviewed CSV file path.",
    )
    import_parser.add_argument("--reviewer", required=True, help="Reviewer identity.")
    import_parser.add_argument("--run-id", required=False, help="Optional HITL run_id.")

    return parser


def _build_engine() -> HITLEngine:
    runtime_config = load_runtime_config()
    secrets_resolver = build_secrets_resolver(runtime_config=runtime_config)
    database = MongoClientFactory(
        runtime_config=runtime_config,
        secrets_resolver=secrets_resolver,
    ).get_database()
    paper_repo = PaperRepository(database[runtime_config.mongodb.papers_collection])
    return HITLEngine(paper_repo, runtime_config=runtime_config)


def run(args: Namespace) -> int:
    """Execute HITL CLI command from parsed arguments."""
    engine = _build_engine()
    if args.command == "export":
        summary = engine.run_export(
            profile=args.profile,
            job_id=args.job_id,
            run_id=args.run_id,
            out=args.out,
            file_format=args.format,
        )
        print(
            "HITL export summary: "
            f"{summary['exported_count']}/{summary['total_count']} papers in QUARANTINED state. "
            f"run_id={summary['run_id']} format={summary['file_format']} "
            f"export={summary['export_path']} review={summary['review_path']}"
        )
        if summary["exported_count"] == 0:
            print(
                "No QUARANTINED papers found. If you just reprocessed quality_gate, "
                "the batch may have been promoted to QUALITY_CHECKED."
            )
        return 0
    if args.command == "import":
        engine.run_import(
            profile=args.profile,
            reviewer=args.reviewer,
            run_id=args.run_id,
            input_path=args.in_path,
            file_format=args.format,
        )
        return 0
    raise ValueError(f"Unsupported command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

