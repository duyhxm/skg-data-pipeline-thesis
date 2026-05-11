"""Canonical experiment framework for run/evaluate/report commands."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from skg_pipeline.config.loader import load_runtime_config
from skg_pipeline.infrastructure.base_clients.llm import LlmMessage, create_llm_adapter
from skg_pipeline.infrastructure.logging import build_event_extra, get_logger
from skg_pipeline.research.experiments.core.dataset import ExperimentDataset as CoreExperimentDataset
from skg_pipeline.research.experiments.core.evaluator import MetricResult
from skg_pipeline.research.experiments.config_resolver import (
    BenchmarkLocalConfigResolver,
    BenchmarkLocalInferencePolicyResolver,
    benchmark_config_schema,
    benchmark_policy_base,
    build_benchmark_request_contract,
    task_policy_defaults,
)
from skg_pipeline.research.experiments.artifact_writer import BenchmarkArtifactWriter
from skg_pipeline.research.experiments.core.runner import (
    ExperimentExecution,
)
from skg_pipeline.research.experiments.core.tuning import OptunaTuner, parse_search_space
from skg_pipeline.research.experiments.telemetry import BenchmarkTelemetryCollector, GpuMonitor
from skg_pipeline.research.experiments.tasks.registry import resolve_task_config
from skg_pipeline.research.experiments.tasks.tuning_adapters import (
    OntologyTrialObjective,
    build_tuning_adapter,
)

logger = get_logger(__name__)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if payload:
                rows.append(json.loads(payload))
    return rows


def _resolve_latest_jsonl(path: Path) -> Path:
    if path.suffix == ".jsonl" and path.is_file():
        return path
    if path.is_dir():
        candidates = sorted(path.glob("*.jsonl"), key=lambda item: item.stat().st_mtime)
        if not candidates:
            raise FileNotFoundError(f"No JSONL artifact found in {path}")
        return candidates[-1]
    raise FileNotFoundError(f"Path not found: {path}")


def _resolve_latest_json(path: Path) -> Path:
    if path.suffix == ".json" and path.is_file():
        return path
    if path.is_dir():
        candidates = sorted(path.glob("*.json"), key=lambda item: item.stat().st_mtime)
        if not candidates:
            raise FileNotFoundError(f"No JSON artifact found in {path}")
        return candidates[-1]
    raise FileNotFoundError(f"Path not found: {path}")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _chunk_content(content: str, max_refs_per_chunk: int = 5) -> list[str]:
    """Split content into chunks by counting reference lines.

    Analysis of 30 benchmark samples confirms that each reference occupies
    exactly one line, starts with ``- [N]``, and lines are separated by
    ``\\n`` (single newline). Each chunk contains at most
    ``max_refs_per_chunk`` lines, preserving complete references.

    Args:
        content: The text to split into chunks.
        max_refs_per_chunk: Maximum number of reference lines per chunk.
            Defaults to 5.

    Returns:
        A list of chunk strings.  At least one chunk is always returned.
    """
    lines = content.split("\n")
    chunks: list[str] = []
    for i in range(0, len(lines), max_refs_per_chunk):
        chunk_lines = lines[i : i + max_refs_per_chunk]
        chunks.append("\n".join(chunk_lines))
    return chunks if chunks else [content]


def _task_config_for(task: str) -> Any:
    return resolve_task_config(task)


def _resolve_benchmark_execution_contract(
    *,
    task: str,
    task_config: Any,
    concurrency: int | None,
    tuning_overrides: dict[str, Any] | None,
) -> tuple[dict[str, Any], Any]:
    runtime_config = load_runtime_config()
    semantic_stage_cfg = getattr(getattr(runtime_config, "stages", None), "semantic", None)
    stage_cfg = getattr(semantic_stage_cfg, task.replace("-", "_"), None)
    run_overrides = {
        "max_retries": getattr(stage_cfg, "max_retries", 1),
        "use_guided_decoding": getattr(stage_cfg, "use_guided_decoding", False),
        "enable_thinking": getattr(stage_cfg, "enable_thinking", False),
        "enable_audit": getattr(stage_cfg, "enable_audit", True),
        "concurrency": concurrency if concurrency is not None else 1,
    }
    resolver = BenchmarkLocalConfigResolver()
    policy_resolver = BenchmarkLocalInferencePolicyResolver()
    layered_config = resolver.resolve(
        layers=[
            benchmark_policy_base(),
            task_policy_defaults(task),
            run_overrides,
            dict(tuning_overrides or {}),
        ]
    )
    validated_config = resolver.validate(config=layered_config, schema=benchmark_config_schema())
    effective_config = policy_resolver.resolve(task_name=task, config=validated_config)
    response_schema = getattr(task_config, "response_schema", None)
    guided_schema = None
    if response_schema is not None and hasattr(response_schema, "model_json_schema"):
        guided_schema = response_schema.model_json_schema()
    request_contract = build_benchmark_request_contract(
        task_name=task,
        config=effective_config,
        guided_schema=guided_schema,
    )
    return runtime_config, {
        "effective_config": effective_config,
        "request_contract": request_contract,
        "response_schema": response_schema,
    }


class ExperimentDataset:
    """CLI-facing dataset contract wrapper."""

    @classmethod
    def load(cls, *, task: str, dataset_path: Path) -> CoreExperimentDataset:
        del cls
        _task_config_for(task)
        input_dir = dataset_path / "input" if (dataset_path / "input").exists() else dataset_path
        return CoreExperimentDataset.from_directory(input_dir, task_name=task)


class ExperimentRunner:
    """CLI-facing experiment run orchestration."""

    def run(
        self,
        *,
        task: str,
        model: str,
        dataset: CoreExperimentDataset,
        concurrency: int | None = None,
        tuning_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        task_config = _task_config_for(task)

        runtime_config, execution_contract = _resolve_benchmark_execution_contract(
            task=task,
            task_config=task_config,
            concurrency=concurrency,
            tuning_overrides=tuning_overrides,
        )
        llm = create_llm_adapter(runtime_config, skip_health_check=True)
        effective_config = execution_contract["effective_config"]
        request_contract = execution_contract["request_contract"]
        run_id = str(uuid4())

        # Instantiate production components via task config
        prompt = task_config.prompt_class()
        validator = task_config.validator_class()

        # Citation extraction uses a fallback validator (not production)
        if type(validator).__name__ == "_CitationFallbackValidator":
            logger.warning(
                "Citation extraction using fallback validator.",
                extra=build_event_extra(
                    event="benchmark_citation_fallback_validator_used",
                    status="warning",
                    task=task,
                ),
            )

        # ── GPU monitoring (background thread during inference) ────────
        gpu_monitor = GpuMonitor(interval_seconds=5)
        gpu_monitor.start()

        # ── Thin benchmark loop ──────────────────────────────────────────
        effective_concurrency = int(effective_config.get("concurrency", 1))
        sample_iter: list[Any] = list(dataset.samples)
        total = len(sample_iter)

        # Shared LLM helper for both general path and citation chunking
        def _llm_complete(messages: list[LlmMessage]) -> Any:
            return llm.complete(
                model=model,
                messages=messages,
                temperature=float(request_contract.top_level.get("temperature", 0.0)),
                max_tokens=int(request_contract.top_level.get("max_tokens", 4096)),
                response_format=request_contract.top_level.get("response_format", {"type": "json_object"}),
                extra_body=dict(request_contract.extra_body) if request_contract.extra_body else None,
            )

        def _process_citation_with_chunking(index: int, sample: Any) -> ExperimentExecution:
            """Process citation extraction with content chunking.

            Splits long reference sections into chunks, processes each chunk
            independently (extract → validate), then merges all
            ``extracted_references`` arrays into one flat list.

            Does NOT attempt retry or audit steps (citation has no fix/audit
            pipeline steps per operator decision).
            """
            del index
            sample_started_at = _utc_now()
            title = (
                sample.metadata.get("title", "")
                if isinstance(sample.metadata, dict)
                else ""
            )

            chunks = _chunk_content(sample.content)
            all_references: list[dict[str, Any]] = []
            total_chunks = len(chunks)
            failed_chunks = 0
            last_response = None

            for chunk in chunks:
                try:
                    messages = prompt.render_extraction(
                        content=chunk, title=title, metadata=sample.metadata,
                    )
                    response = _llm_complete(messages)
                    parsed, errors = validator.validate(response.content)

                    if parsed is None or errors:
                        failed_chunks += 1
                        continue

                    # Extract references from this chunk
                    chunk_refs: list[dict[str, Any]] = []
                    if isinstance(parsed, dict):
                        chunk_refs = parsed.get("extracted_references", [])
                        if not isinstance(chunk_refs, list):
                            chunk_refs = []
                    elif hasattr(parsed, "model_dump"):
                        chunk_dict = parsed.model_dump(mode="json")
                        chunk_refs = chunk_dict.get("extracted_references", [])
                        if not isinstance(chunk_refs, list):
                            chunk_refs = []

                    all_references.extend(chunk_refs)
                    last_response = response
                except Exception:
                    failed_chunks += 1

            # Build final prediction
            prediction: dict[str, Any] = {
                "extracted_references": all_references,
                "total_chunks": total_chunks,
                "failed_chunks": failed_chunks,
            }

            schema_compliant = failed_chunks < total_chunks
            usage = getattr(last_response, "usage", None) if last_response else None
            latency_ms = getattr(last_response, "latency_ms", 0) if last_response else 0

            sample_completed_at = _utc_now()
            run_metadata = {
                "model": model,
                "run_id": run_id,
                "latency_ms": latency_ms,
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
                "total_tokens": getattr(usage, "total_tokens", 0) if usage else 0,
                "finish_reason": (
                    getattr(last_response, "finish_reason", None) if last_response else None
                ),
                "timestamp_start": sample_started_at,
                "timestamp_end": sample_completed_at,
            }

            return ExperimentExecution(
                sample_id=sample.sample_id,
                prediction=prediction,
                schema_compliant=schema_compliant,
                retry={"attempted": False, "count": 0, "succeeded": False},
                run_metadata=run_metadata,
                validation_errors=(
                    []
                    if schema_compliant
                    else [
                        {
                            "type": "all_chunks_failed",
                            "msg": f"{failed_chunks}/{total_chunks} chunks failed",
                            "loc": [],
                        }
                    ]
                ),
            )

        def _process_one_sample(index: int, sample: Any) -> ExperimentExecution:
            """Process a single sample through the thin benchmark loop."""

            # Citation chunking path — intercept before general pipeline
            if task_config.task_name == "citation-extraction":
                return _process_citation_with_chunking(index, sample)

            sample_started_at = _utc_now()
            title = (
                sample.metadata.get("title", "")
                if isinstance(sample.metadata, dict)
                else ""
            )

            # 1. Render extraction prompt → call LLM
            messages = prompt.render_extraction(
                content=sample.content, title=title, metadata=sample.metadata,
            )
            try:
                response = _llm_complete(messages)
            except Exception as exc:
                latency_ms = getattr(exc, "latency_ms", 0)
                logger.error(
                    "Benchmark sample failed.",
                    extra=build_event_extra(
                        event="benchmark_sample_failed",
                        status="failed",
                        sample_id=sample.sample_id,
                        sample_index=index,
                        samples_total=total,
                        error_class=type(exc).__name__,
                        error_message=str(exc),
                    ),
                )
                return ExperimentExecution(
                    sample_id=sample.sample_id,
                    prediction={},
                    schema_compliant=False,
                    retry={"attempted": False, "count": 0, "succeeded": False},
                    run_metadata={
                        "model": model,
                        "latency_ms": latency_ms,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "run_id": run_id,
                        "error": str(exc),
                    },
                    validation_errors=[{"type": "llm_error", "msg": str(exc), "loc": []}],
                )

            # 2. Validate
            parsed, errors = validator.validate(response.content)

            # 3. Result normalization: convert Pydantic → dict for JSON serialization
            prediction: dict[str, Any] = {}
            retry_attempted = False
            retry_count = 0
            retry_succeeded = False

            if parsed is not None:
                if hasattr(parsed, "model_dump"):
                    prediction = parsed.model_dump(mode="json")
                elif isinstance(parsed, dict):
                    prediction = parsed

            # 4. Retry if validation failed AND task has render_fix
            max_retries = int(effective_config.get("max_retries", 1))
            if errors and hasattr(prompt, "render_fix"):
                for attempt in range(max_retries):
                    try:
                        error_text = validator.format_errors_for_retry(errors)
                        fix_msgs = prompt.render_fix(
                            title=title,
                            original_markdown=sample.content,
                            invalid_json=response.content,
                            validation_errors=error_text,
                        )
                        fix_response = _llm_complete(fix_msgs)
                        parsed, errors = validator.validate(fix_response.content)
                        retry_attempted = True
                        retry_count = attempt + 1
                        retry_succeeded = (errors == [])

                        if parsed is not None:
                            if hasattr(parsed, "model_dump"):
                                prediction = parsed.model_dump(mode="json")
                            elif isinstance(parsed, dict):
                                prediction = parsed

                        if errors == []:
                            break
                    except Exception as exc:
                        retry_attempted = True
                        retry_count = attempt + 1
                        retry_succeeded = False
                        errors = errors or [{"type": "retry_error", "msg": str(exc), "loc": []}]
                        break

            # 5. Ontology audit step
            if effective_config.get("enable_audit", True) and hasattr(prompt, "render_audit"):
                if prediction:
                    try:
                        audit_msgs = prompt.render_audit(
                            title=title,
                            source_text=sample.content,
                            extraction_output=json.dumps(prediction),
                        )
                        audit_response = _llm_complete(audit_msgs)
                        audit_parsed, audit_errors = validator.validate(audit_response.content)
                        if audit_parsed is not None:
                            audit_dict = (
                                audit_parsed
                                if isinstance(audit_parsed, dict)
                                else audit_parsed.model_dump(mode="json")
                                if hasattr(audit_parsed, "model_dump")
                                else {}
                            )
                            corrected_kg = audit_dict.get("corrected_kg", {})
                            if isinstance(corrected_kg, dict):
                                if corrected_kg.get("entities"):
                                    prediction["entities"] = corrected_kg["entities"]
                                if corrected_kg.get("relationships"):
                                    prediction["relationships"] = corrected_kg["relationships"]
                    except Exception:
                        pass  # Audit failure is non-fatal

            # 6. Collect timing and usage
            usage = getattr(response, "usage", None) if response else None
            latency_ms = getattr(response, "latency_ms", 0) if response else 0

            # Serialize errors to dicts for ExperimentExecution
            serialized_errors: list[dict[str, Any]] = []
            for e in (errors or []):
                if hasattr(e, "model_dump"):
                    serialized_errors.append(e.model_dump(mode="json"))
                elif isinstance(e, dict):
                    serialized_errors.append(e)
                else:
                    serialized_errors.append({"msg": str(e)})

            logger.info(
                "Benchmark sample completed.",
                extra=build_event_extra(
                    event="benchmark_sample_completed",
                    status="completed",
                    sample_id=sample.sample_id,
                    sample_index=index,
                    samples_total=total,
                    schema_compliant=(errors == []),
                    latency_ms=latency_ms,
                ),
            )

            sample_completed_at = _utc_now()
            run_metadata = {
                "model": model,
                "run_id": run_id,
                "latency_ms": latency_ms,
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
                "total_tokens": getattr(usage, "total_tokens", 0) if usage else 0,
                "finish_reason": (
                    getattr(response, "finish_reason", None) if response else None
                ),
                "timestamp_start": sample_started_at,
                "timestamp_end": sample_completed_at,
            }

            return ExperimentExecution(
                sample_id=sample.sample_id,
                prediction=prediction,
                schema_compliant=(errors == []),
                retry={
                    "attempted": retry_attempted,
                    "count": retry_count,
                    "succeeded": retry_succeeded,
                },
                run_metadata=run_metadata,
                validation_errors=serialized_errors,
            )

        logger.info(
            "Benchmark run started.",
            extra=build_event_extra(
                event="benchmark_run_started",
                status="started",
                task=task,
                model=model,
                samples_total=total,
                concurrency=effective_concurrency,
                run_id=run_id,
            ),
        )

        started_at = _utc_now()

        try:
            # Execute: serial or parallel
            if effective_concurrency <= 1 or total <= 1:
                executions = [
                    _process_one_sample(idx, sample)
                    for idx, sample in enumerate(sample_iter)
                ]
            else:
                with ThreadPoolExecutor(max_workers=effective_concurrency) as executor:
                    future_to_idx = {
                        executor.submit(_process_one_sample, idx, sample): idx
                        for idx, sample in enumerate(sample_iter)
                    }
                    results_with_idx: list[tuple[int, ExperimentExecution]] = []
                    for future in as_completed(future_to_idx):
                        idx = future_to_idx[future]
                        results_with_idx.append((idx, future.result()))
                    executions = [
                        result
                        for _, result in sorted(results_with_idx, key=lambda x: x[0])
                    ]

            completed_at = _utc_now()
            gpu_monitor.stop()

            telemetry_collector = BenchmarkTelemetryCollector()
            output_root = dataset.source_path.parent / "output"
            gpu_samples = gpu_monitor.samples
            system_rows = telemetry_collector.build_system_rows(
                run_id=run_id,
                executions=executions,
                started_at=started_at,
                completed_at=completed_at,
                gpu_samples=gpu_samples,
            )
            telemetry_summary = telemetry_collector.build_run_aggregates(
                executions=executions,
                system_rows=system_rows,
                started_at=started_at,
                completed_at=completed_at,
                gpu_samples=gpu_samples,
            )
            summary: dict[str, Any] = {
                "run_id": run_id,
                "task": task,
                "model": model,
                "samples_total": len(executions),
                "schema_compliant_count": sum(1 for item in executions if item.schema_compliant),
                "predictions_path": str(output_root / "predictions" / f"predictions-{run_id}.jsonl"),
                "timestamp_start": started_at,
                "timestamp_end": completed_at,
                "max_concurrency": effective_config["concurrency"],
                "effective_config": effective_config,
                "request_trace": request_contract.trace(),
            }
            summary.update(telemetry_summary)
            artifact_writer = BenchmarkArtifactWriter()
            artifacts = artifact_writer.write_run_artifacts(
                output_root=output_root,
                run_id=run_id,
                executions=executions,
                system_rows=system_rows,
                summary=summary,
            )
            summary["predictions_path"] = str(artifacts["predictions_path"])

            schema_compliant_count = sum(1 for item in executions if item.schema_compliant)
            failed_count = len(executions) - schema_compliant_count
            total_tokens = summary.get("token_usage", {}).get("all_tokens_total", 0)
            throughput = summary.get("throughput_samples_per_second", 0.0)
            logger.info(
                "Benchmark run completed.",
                extra=build_event_extra(
                    event="benchmark_run_completed",
                    status="completed",
                    task=task,
                    model=model,
                    samples_total=len(executions),
                    schema_compliant_count=schema_compliant_count,
                    failed_count=failed_count,
                    total_tokens=total_tokens,
                    throughput=throughput,
                ),
            )
            return summary
        except Exception as exc:
            gpu_monitor.stop()
            logger.error(
                "Benchmark run failed.",
                extra=build_event_extra(
                    event="benchmark_run_failed",
                    status="failed",
                    task=task,
                    model=model,
                    error_class=type(exc).__name__,
                    error_message=str(exc),
                ),
            )
            raise


class ExperimentEvaluator:
    """CLI-facing evaluation and report generation."""

    def evaluate(
        self,
        *,
        task: str,
        predictions_path: Path,
        ground_truths_path: Path,
    ) -> dict[str, Any]:
        logger.info(
            "Benchmark evaluation started.",
            extra=build_event_extra(
                event="benchmark_evaluate_started",
                status="started",
                task=task,
                predictions_path=str(predictions_path),
                ground_truths_path=str(ground_truths_path),
            ),
        )
        task_config = _task_config_for(task)
        resolved_predictions = _resolve_latest_jsonl(predictions_path)
        resolved_ground_truths = _resolve_latest_jsonl(ground_truths_path)
        predictions = _jsonl_rows(resolved_predictions)
        ground_truths = _jsonl_rows(resolved_ground_truths)

        evaluator = task_config.build_evaluator()
        metrics: list[MetricResult] = evaluator.evaluate(predictions=predictions, samples=ground_truths)
        evaluation = {
            "task": task,
            "predictions_path": str(resolved_predictions),
            "ground_truths_path": str(resolved_ground_truths),
            "evaluated_at": _utc_now(),
            "metrics": [
                {"name": metric.name, "value": metric.value, "details": metric.details}
                for metric in metrics
            ],
        }

        output_path = resolved_predictions.parent.parent / "evaluation" / (
            f"evaluation-{resolved_predictions.stem.replace('predictions-', '')}.json"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(evaluation, indent=2, ensure_ascii=False), encoding="utf-8")

        logger.info(
            "Benchmark evaluation completed.",
            extra=build_event_extra(
                event="benchmark_evaluate_completed",
                status="completed",
                task=task,
                metrics_count=len(metrics),
            ),
        )
        return {"evaluation_path": str(output_path), **evaluation}

    def report(
        self,
        *,
        task: str,
        evaluation_path: Path,
        output_path: Path,
        summary_path: Path | None = None,
    ) -> dict[str, Any]:
        _task_config_for(task)

        resolved_evaluation = _resolve_latest_json(evaluation_path)
        payload = json.loads(resolved_evaluation.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", [])

        # ── Header ────────────────────────────────────────────────────────
        lines = [
            f"# Experiment Report: {task}",
            "",
            f"- **Generated at**: {payload.get('evaluated_at', _utc_now())}",
            f"- **Task**: {task}",
            f"- **Predictions**: `{payload.get('predictions_path', '')}`",
            f"- **Ground truths**: `{payload.get('ground_truths_path', '')}`",
        ]

        # ── Try to load summary for model/run/operational info ──────────
        summary_data: dict[str, Any] = {}
        if summary_path is not None and summary_path.is_file():
            try:
                summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                summary_data = {}
        if not summary_data:
            # Auto-locate from evaluation path — match by run_id
            predictions_path = str(payload.get("predictions_path", ""))
            run_id_match = ""
            import re as _re
            _m = _re.search(r"predictions-([a-f0-9-]+)\.jsonl", predictions_path)
            if _m:
                run_id_match = _m.group(1)
            evaluation_dir = resolved_evaluation.parent.parent / "performance"
            if evaluation_dir.exists():
                pattern = f"summary-{run_id_match}.json" if run_id_match else "summary-*.json"
                summary_candidates = sorted(evaluation_dir.glob(pattern))
                if summary_candidates:
                    try:
                        summary_data = json.loads(summary_candidates[-1].read_text(encoding="utf-8"))
                    except Exception:
                        summary_data = {}

        if summary_data:
            model_name = summary_data.get("model", "N/A")
            run_id = summary_data.get("run_id", "N/A")
            lines.append(f"- **Model**: {model_name}")
            lines.append(f"- **Run ID**: {run_id}")

            # Config section
            effective_config = summary_data.get("effective_config", {})
            lines.append("")
            lines.append("## Configuration")
            lines.append("")
            lines.append(f"- **Temperature**: {effective_config.get('temperature', 'N/A')}")
            lines.append(f"- **Max tokens**: {effective_config.get('max_tokens', 'N/A')}")
            lines.append(f"- **Concurrency**: {summary_data.get('max_concurrency', 'N/A')}")
            lines.append(f"- **Max retries**: {effective_config.get('max_retries', 'N/A')}")

            # Operational section
            lines.append("")
            lines.append("## Operational")
            lines.append("")
            total_tokens = summary_data.get("token_usage", {}).get("all_tokens_total", "N/A")
            throughput = summary_data.get("throughput_samples_per_second", "N/A")
            latency_ms = summary_data.get("latency_ms", {})
            lines.append(f"- **Total tokens**: {total_tokens}")
            lines.append(f"- **Throughput**: {throughput} samples/s")
            if isinstance(latency_ms, dict):
                lines.append(f"- **Latency p50**: {latency_ms.get('p50', 'N/A')}ms")
                lines.append(f"- **Latency p95**: {latency_ms.get('p95', 'N/A')}ms")
                lines.append(f"- **Latency p99**: {latency_ms.get('p99', 'N/A')}ms")
            else:
                lines.append(f"- **Latency**: {latency_ms}")

            # GPU usage (from real-time monitoring during inference)
            sys_usage = summary_data.get("system_usage", {})
            gpu_util = sys_usage.get("gpu_util_percent_avg")
            gpu_source = sys_usage.get("gpu_source")
            gpu_samples_count = sys_usage.get("gpu_samples_count", 0)
            if gpu_util is not None:
                lines.append("")
                lines.append("### GPU (LLM Server)")
                lines.append("")
                lines.append(f"- **GPU util**: {gpu_util:.1f}% avg / {sys_usage.get('gpu_util_percent_max', 'N/A')}% max "
                             f"/ {sys_usage.get('gpu_util_percent_min', 'N/A')}% min "
                             f"({gpu_samples_count} samples during inference)")
                lines.append(f"- **VRAM**: {sys_usage.get('vram_used_mb_avg', 'N/A')}MB avg "
                             f"/ {sys_usage.get('vram_used_mb_max', 'N/A')}MB max "
                             f"/ {sys_usage.get('vram_total_mb', 'N/A')}MB total")
                lines.append(f"- **Source**: {gpu_source}" if gpu_source else "")
            else:
                gpu_note = "N/A — set SKG_VPS_HOST+SKG_VPS_USER to enable GPU metrics"
                lines.append("")
                lines.append("### GPU (LLM Server)")
                lines.append("")
                lines.append(f"- **Status**: {gpu_note}")
        else:
            lines.append("")
            lines.append("## Operational")
            lines.append("")
            lines.append("- Summary data not available (run performance report separately).")

        # ── Gate thresholds ──────────────────────────────────────────────
        gate_thresholds: dict[str, dict[str, float]] = {
            "affiliation-extraction": {"schema_compliance_rate": 0.90},
            "citation-extraction": {"schema_compliance_rate": 0.85},
            "ontology-extraction": {"schema_compliance_rate": 0.80},
        }
        task_gates = gate_thresholds.get(task, {})

        # ── Metrics with gates ────────────────────────────────────────────
        lines.append("")
        lines.append("## Metrics")
        lines.append("")
        for item in metrics:
            name: str = item.get("name", "unknown")
            value: float = item.get("value", 0.0)
            threshold = task_gates.get(name)
            if threshold is not None:
                status = "✅ PASS" if value >= threshold else "❌ FAIL"
                lines.append(f"- **{name}**: {value:.6f} (threshold: {threshold}) — {status}")
            else:
                lines.append(f"- **{name}**: {value:.6f}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"report_path": str(output_path)}


class ExperimentTuner:
    """CLI-facing tuning orchestration."""

    def tune(
        self,
        *,
        task: str,
        model: str,
        dataset_path: Path,
        trials: int,
        limit: int | None,
        sampler_seed: int,
        search_space_path: Path | None,
        study_name: str | None,
        resume: bool,
    ) -> dict[str, Any]:
        adapter = build_tuning_adapter(task)
        if not adapter.supports_tuning:
            raise NotImplementedError(
                f"Tuning for task '{task}' is not implemented yet. Currently supported: ontology-extraction."
            )
        # Generic tuning callbacks — no per-task if/elif
        # After T-06, ExperimentRunner.run() and ExperimentEvaluator.evaluate()
        # are task-agnostic and use task config dispatch internally.
        current_task = task

        logger.info(
            "Benchmark tuning started.",
            extra=build_event_extra(
                event="benchmark_tune_started",
                status="started",
                task=task,
                model=model,
                trials=trials,
                study_name=study_name or "auto",
            ),
        )

        def _run_trial(
            params: dict[str, Any],
            model: str,
            dataset_path: Path,
            limit: int | None,
        ) -> dict[str, Any]:
            dataset = ExperimentDataset.load(task=current_task, dataset_path=dataset_path)
            if limit is not None:
                dataset = replace(dataset, samples=dataset.samples[:limit])
            concurrency = max(1, int(params.get("concurrency", 1)))
            tuning_overrides = {
                "temperature": float(params.get("temperature", 0.0)),
                "max_tokens": int(params.get("max_tokens", 2048)),
                "top_p": float(params.get("top_p", 1.0)),
            }
            return ExperimentRunner().run(
                task=current_task,
                model=model,
                dataset=dataset,
                concurrency=concurrency,
                tuning_overrides=tuning_overrides,
            )

        def _evaluate_predictions(
            predictions_path: Path,
            ground_truths_path: Path,
        ) -> dict[str, Any]:
            return ExperimentEvaluator().evaluate(
                task=current_task,
                predictions_path=predictions_path,
                ground_truths_path=ground_truths_path,
            )

        adapter = replace(
            adapter,
            objective=OntologyTrialObjective(
                run_trial=_run_trial,
                evaluate_predictions=_evaluate_predictions,
            ),
        )
        search_space_overrides = parse_search_space(search_space_path)
        output_root = dataset_path / "output" if (dataset_path / "output").exists() else dataset_path / "output"
        tuning = OptunaTuner(adapter=adapter).tune(
            model=model,
            dataset_path=dataset_path,
            output_dir=output_root,
            trials=trials,
            sampler_seed=sampler_seed,
            limit=limit,
            search_space_overrides=search_space_overrides,
            study_name=study_name,
            resume=resume,
        )

        logger.info(
            "Benchmark tuning completed.",
            extra=build_event_extra(
                event="benchmark_tune_completed",
                status="completed",
                task=task,
                best_trial_number=tuning.best_trial_number,
                best_score=tuning.best_score,
                completed_trials=tuning.completed_trials,
            ),
        )
        return {
            "task": task,
            "profile": adapter.profile_name,
            "output_dir": str(tuning.output_dir),
            "leaderboard_path": str(tuning.leaderboard_path),
            "best_config_path": str(tuning.best_config_path),
            "summary_path": str(tuning.summary_path),
            "trials_dir": str(tuning.trials_dir),
            "best_trial_number": tuning.best_trial_number,
            "best_score": tuning.best_score,
            "completed_trials": tuning.completed_trials,
        }





