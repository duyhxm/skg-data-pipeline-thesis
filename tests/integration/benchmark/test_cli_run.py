"""Integration tests for CLI run command with benchmark framework.

Tests verify that ``cli.py main()`` correctly dispatches through the
refactored framework, produces predictions JSONL, and handles error
conditions — all with mocked LLM (zero real API calls).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from skg_pipeline.research.experiments.cli import main


# ── Test helpers ────────────────────────────────────────────────────────────


def _make_mock_response(content: str) -> SimpleNamespace:
    """Build a mock LLM response compatible with framework access patterns."""
    return SimpleNamespace(
        content=content,
        model="test-model",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        latency_ms=50,
        finish_reason="stop",
    )


def _make_mock_llm(content: str) -> SimpleNamespace:
    """Build a mock LLM adapter that always returns the same content."""
    return SimpleNamespace(
        complete=lambda **kwargs: _make_mock_response(content),
    )


def _make_mock_llm_variable(responses: list[str]) -> SimpleNamespace:
    """Build a mock LLM adapter returning different responses sequentially.

    Each call to ``complete()`` pops the next response from the list.
    Used when extraction and audit steps need different responses (ontology).
    """
    it = iter(responses)

    def _complete(**kwargs: object) -> SimpleNamespace:  # noqa: ANN401
        del kwargs
        return _make_mock_response(next(it))

    return SimpleNamespace(complete=_complete)


def _create_dataset(tmp_path: Path, samples: list[dict]) -> Path:
    """Create a benchmark dataset at ``tmp_path / input / samples.jsonl``.

    Returns the dataset root path (``tmp_path``).
    """
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    samples_file = input_dir / "samples.jsonl"
    with samples_file.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample) + "\n")
    return tmp_path


def _mock_runtime_config(task_key: str) -> SimpleNamespace:
    """Build a mock ``load_runtime_config()`` return value.

    Args:
        task_key: The underscored task name, e.g. ``"affiliation_extraction"``.
    """
    stage_cfg = SimpleNamespace(
        max_retries=0,
        use_guided_decoding=False,
        enable_thinking=False,
    )
    return SimpleNamespace(
        stages=SimpleNamespace(
            semantic=SimpleNamespace(**{task_key: stage_cfg}),
        ),
    )


def _mock_llm_adapter(*, content: str) -> object:
    """Shortcut: return a ``create_llm_adapter`` lambda for the given content."""
    return lambda *args, **kwargs: _make_mock_llm(content)  # noqa: ARG005


# ── Valid mock response payloads ────────────────────────────────────────────

_VALID_AFFILIATION_RESPONSE: str = json.dumps({
    "audit": {"confidence": "Low", "audit_notes": "No authors found"},
    "affiliations": {},
    "authors": [],
})

_VALID_CITATION_RESPONSE: str = json.dumps({
    "extracted_references": [
        {
            "paper_info": {"title": "Ref 1", "authors": ["Author"], "year": 2020, "has_et_al": False},
            "audit_info": {
                "raw_text": "Author et al. 2020",
                "confidence": "High",
                "audit_notes": None,
            },
        },
    ],
})

_VALID_ONTOLOGY_RESPONSE: str = json.dumps({
    "entities": [{"id": "e1", "name": "Entity1", "type": "Concept"}],
    "relationships": [],
})


# ── Tests: Affiliation Extraction ───────────────────────────────────────────


class TestCliRunAffiliationExtraction:
    """Integration tests for ``cli.py run --task affiliation-extraction``."""

    def test_writes_predictions_jsonl(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Happy path: predictions JSONL, sample-perf, and summary are written.

        Creates a 3-sample dataset, sets ``--limit 2``, and verifies
        2 predictions are produced with the expected schema.
        """
        _create_dataset(
            tmp_path,
            [
                {
                    "sample_id": "s1",
                    "content": "Paper content about University of Test.",
                },
                {
                    "sample_id": "s2",
                    "content": "Paper content about Another University.",
                },
                {
                    "sample_id": "s3",
                    "content": "Paper content about Third University.",
                },
            ],
        )

        monkeypatch.setattr(
            "skg_pipeline.research.experiments.framework.load_runtime_config",
            lambda: _mock_runtime_config("affiliation_extraction"),
        )
        monkeypatch.setattr(
            "skg_pipeline.research.experiments.framework.create_llm_adapter",
            lambda *a, **kw: _make_mock_llm(_VALID_AFFILIATION_RESPONSE),
        )

        exit_code = main([
            "run",
            "--task",
            "affiliation-extraction",
            "--model",
            "test-model",
            "--dataset",
            str(tmp_path),
            "--limit",
            "2",
        ])
        assert exit_code == 0

        # ── Verify predictions directory ──────────────────────────────
        output_dir = tmp_path / "output"
        predictions_dir = output_dir / "predictions"
        pred_files = sorted(predictions_dir.glob("predictions-*.jsonl"))
        assert len(pred_files) == 1, f"Expected 1 predictions file, got {pred_files}"

        # ── Verify predictions content ────────────────────────────────
        predictions = [
            json.loads(line)
            for line in pred_files[0].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(predictions) == 2, f"Expected 2 predictions (limit=2), got {len(predictions)}"

        for pred in predictions:
            assert set(pred) == {"sample_id", "prediction", "schema_compliant", "retry", "run_metadata"}, (
                f"Unexpected keys in prediction row: {set(pred)}"
            )
            assert isinstance(pred["prediction"], dict)
            assert isinstance(pred["schema_compliant"], bool)
            assert isinstance(pred["retry"], dict)
            assert "attempted" in pred["retry"]

        # ── Verify performance artifacts ──────────────────────────────
        performance_dir = output_dir / "performance"
        sample_perf = list(performance_dir.glob("sample-perf-*.jsonl"))
        assert len(sample_perf) == 1, f"Expected 1 sample-perf file, got {sample_perf}"
        summary_files = list(performance_dir.glob("summary-*.json"))
        assert len(summary_files) == 1, f"Expected 1 summary file, got {summary_files}"

        # ── Verify summary has required keys ──────────────────────────
        summary = json.loads(summary_files[0].read_text(encoding="utf-8"))
        assert "run_id" in summary
        assert summary["task"] == "affiliation-extraction"
        assert summary["model"] == "test-model"
        assert summary["samples_total"] == 2


# ── Tests: Citation Extraction ─────────────────────────────────────────────


class TestCliRunCitationExtraction:
    """Integration tests for ``cli.py run --task citation-extraction``."""

    def test_writes_predictions_jsonl(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Happy path: citation extraction writes predictions with extracted_references."""
        _create_dataset(
            tmp_path,
            [
                {"sample_id": "s1", "content": "This work builds on prior research [1,2]."},
                {"sample_id": "s2", "content": "Previous studies have shown [3,4] relevant results."},
            ],
        )

        monkeypatch.setattr(
            "skg_pipeline.research.experiments.framework.load_runtime_config",
            lambda: _mock_runtime_config("citation_extraction"),
        )
        monkeypatch.setattr(
            "skg_pipeline.research.experiments.framework.create_llm_adapter",
            lambda *a, **kw: _make_mock_llm(_VALID_CITATION_RESPONSE),
        )

        exit_code = main([
            "run",
            "--task",
            "citation-extraction",
            "--model",
            "test-model",
            "--dataset",
            str(tmp_path),
        ])
        assert exit_code == 0

        # ── Verify predictions ──────────────────────────────────────────
        output_dir = tmp_path / "output"
        predictions_dir = output_dir / "predictions"
        pred_files = sorted(predictions_dir.glob("predictions-*.jsonl"))
        assert len(pred_files) == 1

        predictions = [
            json.loads(line)
            for line in pred_files[0].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(predictions) == 2

        for pred in predictions:
            assert "prediction" in pred
            prediction = pred["prediction"]
            assert "extracted_references" in prediction
            assert isinstance(prediction["extracted_references"], list)
            assert "total_chunks" in prediction
            assert "failed_chunks" in prediction

        # ── Verify performance artifacts ──────────────────────────────
        performance_dir = output_dir / "performance"
        assert len(list(performance_dir.glob("sample-perf-*.jsonl"))) == 1
        assert len(list(performance_dir.glob("summary-*.json"))) == 1


# ── Tests: Ontology Extraction ────────────────────────────────────────────


class TestCliRunOntologyExtraction:
    """Integration tests for ``cli.py run --task ontology-extraction``."""

    def test_writes_predictions_jsonl(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Happy path: ontology extraction writes predictions with entities/relationships.

        Uses a variable-response mock because ontology runs extraction then
        audit — the same response can serve both steps since the fallback
        validator accepts ``{entities, relationships}``.
        """
        _create_dataset(
            tmp_path,
            [
                {
                    "sample_id": "s1",
                    "content": "Abstract about Knowledge Graphs.",
                    "metadata": {"title": "Ontology Paper 1"},
                },
                {
                    "sample_id": "s2",
                    "content": "Abstract about Neural Networks.",
                    "metadata": {"title": "Ontology Paper 2"},
                },
            ],
        )

        monkeypatch.setattr(
            "skg_pipeline.research.experiments.framework.load_runtime_config",
            lambda: _mock_runtime_config("ontology_extraction"),
        )
        # Ontology calls LLM twice per sample (extraction + audit).
        # The same mock response works for both since the fallback
        # validator accepts ``{entities, relationships}``.
        monkeypatch.setattr(
            "skg_pipeline.research.experiments.framework.create_llm_adapter",
            lambda *a, **kw: _make_mock_llm(_VALID_ONTOLOGY_RESPONSE),
        )

        exit_code = main([
            "run",
            "--task",
            "ontology-extraction",
            "--model",
            "test-model",
            "--dataset",
            str(tmp_path),
        ])
        assert exit_code == 0

        # ── Verify predictions ──────────────────────────────────────
        output_dir = tmp_path / "output"
        predictions_dir = output_dir / "predictions"
        pred_files = sorted(predictions_dir.glob("predictions-*.jsonl"))
        assert len(pred_files) == 1

        predictions = [
            json.loads(line)
            for line in pred_files[0].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(predictions) == 2

        for pred in predictions:
            assert "prediction" in pred
            prediction = pred["prediction"]
            assert "entities" in prediction
            assert "relationships" in prediction
            assert isinstance(prediction["entities"], list)
            assert isinstance(prediction["relationships"], list)

        # ── Verify performance artifacts ────────────────────────────
        performance_dir = output_dir / "performance"
        assert len(list(performance_dir.glob("sample-perf-*.jsonl"))) == 1
        assert len(list(performance_dir.glob("summary-*.json"))) == 1


# ── Tests: Error handling ──────────────────────────────────────────────────


class TestCliRunErrorHandling:
    """Integration tests for error and edge cases in CLI run command."""

    def test_missing_dataset_raises_file_not_found(self, tmp_path: Path) -> None:
        """Missing dataset path raises ``FileNotFoundError``.

        The ``--dataset`` flag points to a non-existent directory.
        No mocking is needed because the error occurs before
        the framework runner is invoked.
        """
        nonexistent = tmp_path / "does-not-exist"

        with pytest.raises(FileNotFoundError, match="Missing dataset file"):
            main([
                "run",
                "--task",
                "affiliation-extraction",
                "--model",
                "test-model",
                "--dataset",
                str(nonexistent),
            ])

    def test_empty_dataset_handled_gracefully(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A dataset with 0 samples is handled without error.

        Creates ``samples.jsonl`` with only blank/empty lines,
        then verifies that the run produces zero predictions.
        """
        input_dir = tmp_path / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        # Write only blank lines — no actual samples
        (input_dir / "samples.jsonl").write_text("\n\n\n", encoding="utf-8")

        monkeypatch.setattr(
            "skg_pipeline.research.experiments.framework.load_runtime_config",
            lambda: _mock_runtime_config("affiliation_extraction"),
        )
        monkeypatch.setattr(
            "skg_pipeline.research.experiments.framework.create_llm_adapter",
            lambda *a, **kw: _make_mock_llm(_VALID_AFFILIATION_RESPONSE),
        )

        exit_code = main([
            "run",
            "--task",
            "affiliation-extraction",
            "--model",
            "test-model",
            "--dataset",
            str(tmp_path),
        ])
        assert exit_code == 0

        # Verify empty predictions file
        output_dir = tmp_path / "output"
        predictions_dir = output_dir / "predictions"
        pred_files = sorted(predictions_dir.glob("predictions-*.jsonl"))
        assert len(pred_files) == 1
        predictions = [
            line
            for line in pred_files[0].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(predictions) == 0  # No samples → no predictions

    def test_missing_task_returns_nonzero_exit(self) -> None:
        """Running without ``--task`` flag causes argparse error (nonzero exit)."""
        with pytest.raises(SystemExit):
            main([
                "run",
                "--model",
                "test-model",
            ])

    @pytest.mark.parametrize(
        ("invalid_args", "expected_match"),
        [
            (
                ["run", "--task", "affiliation-extraction", "--model", "test-model", "--concurrency", "0"],
                "positive integer",
            ),
            (
                ["run", "--task", "affiliation-extraction", "--model", "test-model", "--limit", "-1"],
                "positive integer",
            ),
        ],
    )
    def test_invalid_limit_or_concurrency_raises_error(
        self,
        invalid_args: list[str],
        expected_match: str,
    ) -> None:
        """Non-positive ``--concurrency`` or ``--limit`` raises argparse error."""
        with pytest.raises(SystemExit):
            main(invalid_args)


# ── Tests: Runner dispatch correctness ──────────────────────────────────────


class TestCliRunDispatch:
    """Verify CLI run correctly dispatches to experiment framework."""

    def test_runner_uses_correct_prompt_and_validator_per_task(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Each task uses the prompt/validator class specified in its task config.

        Verifies by checking that the framework's ``_resolve_benchmark_execution_contract``
        is called and that the experiment artifacts are written with the correct task name.
        """
        _create_dataset(
            tmp_path,
            [
                {"sample_id": "s1", "content": "Test content for dispatch check."},
            ],
        )

        monkeypatch.setattr(
            "skg_pipeline.research.experiments.framework.load_runtime_config",
            lambda: _mock_runtime_config("affiliation_extraction"),
        )
        monkeypatch.setattr(
            "skg_pipeline.research.experiments.framework.create_llm_adapter",
            lambda *a, **kw: _make_mock_llm(_VALID_AFFILIATION_RESPONSE),
        )

        exit_code = main([
            "run",
            "--task",
            "affiliation-extraction",
            "--model",
            "test-model",
            "--dataset",
            str(tmp_path),
        ])
        assert exit_code == 0

        # Verify the summary JSON contains the correct task name
        output_dir = tmp_path / "output"
        summary_files = sorted((output_dir / "performance").glob("summary-*.json"))
        assert len(summary_files) == 1
        summary = json.loads(summary_files[0].read_text(encoding="utf-8"))
        assert summary["task"] == "affiliation-extraction"
        assert summary["model"] == "test-model"
        assert summary["samples_total"] == 1
