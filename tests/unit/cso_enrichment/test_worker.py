from concurrent.futures.process import BrokenProcessPool
from hashlib import sha256
from unittest.mock import patch

import pytest

from skg_pipeline.modules.stage2_secondary.cso_enrichment.worker import process_batch


class _ImmediateFuture:
    def __init__(self, value=None, error=None):
        self._value = value
        self._error = error

    def result(self):
        if self._error is not None:
            raise self._error
        return self._value


class _FakeExecutor:
    def __init__(self, *, max_workers, initializer):
        self.max_workers = max_workers
        self.initializer = initializer
        self.submitted_payloads = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, payload):
        del fn
        self.submitted_payloads.append(payload)
        if payload["title"] == "raise":
            return _ImmediateFuture(error=RuntimeError("simulated classifier failure"))
        return _ImmediateFuture(
            value={
                "enhanced": [],
                "semantic": [payload["title"]],
                "syntactic": [],
                "semantic_weights": {payload["title"]: 0.75},
                "syntactic_weights": {},
            }
        )


class _BrokenPoolExecutor:
    """Simulates a pool that breaks on the second paper."""

    def __init__(self, *, max_workers, initializer):
        self.max_workers = max_workers
        self.initializer = initializer
        self.submitted_payloads = []
        self._submit_count = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, payload):
        self._submit_count += 1
        self.submitted_payloads.append(payload)
        if self._submit_count == 2:
            return _ImmediateFuture(error=BrokenProcessPool("worker process died"))
        return _ImmediateFuture(
            value={
                "enhanced": [],
                "semantic": [payload["title"]],
                "syntactic": [],
                "semantic_weights": {payload["title"]: 0.75},
                "syntactic_weights": {},
            }
        )


@patch("skg_pipeline.modules.stage2_secondary.cso_enrichment.worker.ProcessPoolExecutor")
def test_process_batch_initializes_pool_and_batches(mock_executor_cls):
    created_executors = []

    def _executor_factory(*, max_workers, initializer):
        executor = _FakeExecutor(max_workers=max_workers, initializer=initializer)
        created_executors.append(executor)
        return executor

    mock_executor_cls.side_effect = _executor_factory

    projected_papers = [
        {
            "paper_id": f"paper_{idx}",
            "core_title": f"title_{idx}",
            "core_abstract": "abstract",
            "core_keywords": ["k1"],
            "audit_job_id": "job_from_audit",
        }
        for idx in range(5)
    ]

    batches = list(
        process_batch(
            projected_papers=projected_papers,
            job_id="job_1",
            run_id="run_1",
            config={"workers": 3},
            batch_size=2,
        )
    )

    assert len(created_executors) == 1
    assert created_executors[0].max_workers == 3
    assert created_executors[0].initializer.__name__ == "init_worker_model"

    assert len(batches) == 3
    assert [len(batch["domain_data"]) for batch in batches] == [2, 2, 1]
    assert [len(batch["raw_responses"]) for batch in batches] == [2, 2, 1]
    # Each batch includes an errors[] key per the worker output contract
    assert all("errors" in batch for batch in batches)
    assert all(len(batch["errors"]) == 0 for batch in batches)
    assert len(created_executors[0].submitted_payloads) == 5


@patch("skg_pipeline.modules.stage2_secondary.cso_enrichment.worker.ProcessPoolExecutor")
def test_process_batch_handles_per_paper_exception_without_crashing(mock_executor_cls):
    created_executors = []

    def _executor_factory(*, max_workers, initializer):
        executor = _FakeExecutor(max_workers=max_workers, initializer=initializer)
        created_executors.append(executor)
        return executor

    mock_executor_cls.side_effect = _executor_factory

    projected_papers = [
        {
            "paper_id": "paper_ok",
            "core_title": "ok_topic",
            "core_abstract": "a",
            "core_keywords": ["k"],
            "audit_job_id": "job_x",
        },
        {
            "paper_id": "paper_fail",
            "core_title": "raise",
            "core_abstract": "b",
            "core_keywords": ["k"],
            "audit_job_id": "job_x",
        },
    ]

    batches = list(
        process_batch(
            projected_papers=projected_papers,
            job_id="job_x",
            run_id="run_1",
            batch_size=10,
            workers=2,
        )
    )

    assert len(batches) == 1
    batch = batches[0]

    assert len(batch["domain_data"]) == 1
    assert batch["domain_data"][0]["paper_id"] == "paper_ok"
    blocks = batch["domain_data"][0]["blocks"]
    assert "semantics" in blocks
    assert "audit" in blocks
    expected_suffix = sha256("paper_ok".encode("utf-8")).hexdigest()[:8]
    assert (
        blocks["semantics"]["raw_references"]["cso_enrichment"]
        == f"local_model_cso_enrichment_job_x_{expected_suffix}"
    )
    assert len(batch["raw_responses"]) == 2
    success_flags = [response.is_success for response in batch["raw_responses"]]
    assert success_flags == [True, False]
    assert batch["raw_responses"][1].error_details == "simulated classifier failure"
    # Failed paper appears in errors[] with error_code
    assert len(batch["errors"]) == 1
    assert batch["errors"][0]["paper_id"] == "paper_fail"
    assert batch["errors"][0]["error_code"] == "CSO_CLASSIFIER_ERROR"
    assert isinstance(batch["errors"][0]["error"], RuntimeError)
    assert str(batch["errors"][0]["error"]) == "simulated classifier failure"
    assert len(created_executors[0].submitted_payloads) == 2


@patch("skg_pipeline.modules.stage2_secondary.cso_enrichment.worker.ProcessPoolExecutor")
def test_process_batch_emits_failure_and_progress_events(mock_executor_cls, caplog):
    created_executors = []

    def _executor_factory(*, max_workers, initializer):
        executor = _FakeExecutor(max_workers=max_workers, initializer=initializer)
        created_executors.append(executor)
        return executor

    mock_executor_cls.side_effect = _executor_factory

    projected_papers = [
        {
            "paper_id": "paper_ok",
            "core_title": "ok_topic",
            "core_abstract": "a",
            "core_keywords": ["k"],
            "audit_job_id": "job_x",
        },
        {
            "paper_id": "paper_fail",
            "core_title": "raise",
            "core_abstract": "b",
            "core_keywords": ["k"],
            "audit_job_id": "job_x",
        },
    ]

    with caplog.at_level(
        "INFO", logger="skg_pipeline.modules.stage2_secondary.cso_enrichment.worker"
    ):
        list(
            process_batch(
                projected_papers=projected_papers,
                job_id="job_x",
                run_id="run_1",
                batch_size=10,
                workers=2,
                limit=2,
            )
        )

    events = [getattr(record, "event", None) for record in caplog.records]
    assert "stage2_cso_enrichment_worker_started" in events
    assert "stage2_cso_enrichment_record_failed" in events
    assert "stage2_cso_enrichment_batch_yielded" in events
    assert "stage2_cso_enrichment_worker_completed" in events
    # Verify error_code is present on failure event
    failed_records = [
        r for r in caplog.records if getattr(r, "event", None) == "stage2_cso_enrichment_record_failed"
    ]
    assert len(failed_records) == 1
    assert getattr(failed_records[0], "error_code", None) == "CSO_CLASSIFIER_ERROR"


@patch("skg_pipeline.modules.stage2_secondary.cso_enrichment.worker.ProcessPoolExecutor")
def test_process_batch_broken_pool_fails_fast(mock_executor_cls):
    """BrokenProcessPool on first failure flushes partial batch and raises."""
    created_executors = []

    def _executor_factory(*, max_workers, initializer):
        executor = _BrokenPoolExecutor(max_workers=max_workers, initializer=initializer)
        created_executors.append(executor)
        return executor

    mock_executor_cls.side_effect = _executor_factory

    projected_papers = [
        {
            "paper_id": f"paper_{idx}",
            "core_title": f"title_{idx}",
            "core_abstract": f"abstract_{idx}",
            "core_keywords": ["k"],
            "audit_job_id": "job_1",
        }
        for idx in range(4)
    ]

    batches = []
    with pytest.raises(BrokenProcessPool, match="worker process died"):
        for batch in process_batch(
            projected_papers=projected_papers,
            job_id="job_1",
            run_id="run_1",
            batch_size=10,
            workers=2,
        ):
            batches.append(batch)

    # Partial batch yielded before the raise — one success paper before the crash
    assert len(batches) == 1
    assert len(batches[0]["domain_data"]) == 1
    assert batches[0]["domain_data"][0]["paper_id"] == "paper_0"
    assert len(batches[0]["raw_responses"]) == 1
    assert len(batches[0]["errors"]) == 0
    assert batches[0]["raw_responses"][0].is_success is True


@patch("skg_pipeline.modules.stage2_secondary.cso_enrichment.worker.ProcessPoolExecutor")
def test_process_batch_broken_pool_no_partial_data(mock_executor_cls):
    """BrokenProcessPool on the very first paper -> no partial batch yielded."""

    class _FirstPaperBrokenExecutor:
        def __init__(self, *, max_workers, initializer):
            self.max_workers = max_workers
            self.initializer = initializer

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, payload):
            return _ImmediateFuture(error=BrokenProcessPool("worker died on first"))

    mock_executor_cls.side_effect = lambda **kw: _FirstPaperBrokenExecutor(**kw)

    projected_papers = [
        {"paper_id": "p1", "core_title": "t1", "core_abstract": "a1", "core_keywords": [], "audit_job_id": "j1"},
    ]

    batches = []
    with pytest.raises(BrokenProcessPool):
        for batch in process_batch(
            projected_papers=projected_papers,
            job_id="j1",
            run_id="r1",
            batch_size=10,
            workers=1,
        ):
            batches.append(batch)

    # No batches yielded when pool dies on first paper with no prior successes
    # (The except handler yields only if domain_data/raw_responses/errors is non-empty)
    assert len(batches) == 0


class _MemoryErrorExecutor:
    """All papers raise MemoryError during classification."""

    def __init__(self, *, max_workers, initializer):
        self.max_workers = max_workers
        self.initializer = initializer

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, payload):
        del fn
        return _ImmediateFuture(error=MemoryError("not enough memory for classifier"))


class _FailingTopicsList:
    """Simulates a topic list that fails during serialization (iteration raises).

    Used to trigger the CSO_RAW_RESPONSE_ERROR path in data assembly without
    patching RawResponseDocument itself.
    """

    def __iter__(self):
        raise RuntimeError("topic serialization crashed")

    def __bool__(self):
        return True  # appears non-empty


class _BrokenPoolWithErrorsExecutor:
    """Paper 1 raises MemoryError (error collected); Paper 2 raises BrokenProcessPool.

    Simulates a scenario where some papers accumulate errors before the
    process pool dies. Tests partial-batch yield with *both* errors and
    raw_responses populated.
    """

    def __init__(self, *, max_workers, initializer):
        self.max_workers = max_workers
        self.initializer = initializer
        self._submit_count = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, payload):
        del fn
        self._submit_count += 1
        if self._submit_count == 1:
            # First paper raises MemoryError → error collected
            return _ImmediateFuture(error=MemoryError("OOM on first paper"))
        # Second paper kills the pool
        return _ImmediateFuture(error=BrokenProcessPool("pool broken on second paper"))


@patch("skg_pipeline.modules.stage2_secondary.cso_enrichment.worker.ProcessPoolExecutor")
def test_process_batch_collects_mapper_error(mock_executor_cls):
    """Mapper failure (map_cso_output raises) → errors[] contains CSO_MAPPER_ERROR."""
    created_executors: list[_FakeExecutor] = []

    def _executor_factory(*, max_workers, initializer):
        executor = _FakeExecutor(max_workers=max_workers, initializer=initializer)
        created_executors.append(executor)
        return executor

    mock_executor_cls.side_effect = _executor_factory

    projected_papers = [
        {
            "paper_id": "paper_1",
            "core_title": "ml_topic",
            "core_abstract": "some abstract",
            "core_keywords": ["ml"],
            "audit_job_id": "job_x",
        },
        {
            "paper_id": "paper_2",
            "core_title": "nlp_topic",
            "core_abstract": "another abstract",
            "core_keywords": ["nlp"],
            "audit_job_id": "job_x",
        },
    ]

    with patch(
        "skg_pipeline.modules.stage2_secondary.cso_enrichment.worker.map_cso_output",
    ) as mock_map:
        mock_map.side_effect = ValueError("CSO mapper failed to parse topics")

        batches = list(
            process_batch(
                projected_papers=projected_papers,
                job_id="job_x",
                run_id="run_1",
                batch_size=10,
                workers=2,
            ),
        )

    assert len(batches) == 1
    batch = batches[0]

    # Both papers failed at the mapper stage → no domain_data
    assert len(batch["domain_data"]) == 0
    # Each failed paper gets a raw_response with is_success=False
    assert len(batch["raw_responses"]) == 2
    for response in batch["raw_responses"]:
        assert response.is_success is False
    # Both errors are collected with CSO_MAPPER_ERROR
    assert len(batch["errors"]) == 2
    assert batch["errors"][0]["paper_id"] == "paper_1"
    assert batch["errors"][0]["error_code"] == "CSO_MAPPER_ERROR"
    assert isinstance(batch["errors"][0]["error"], ValueError)
    assert batch["errors"][1]["paper_id"] == "paper_2"
    assert batch["errors"][1]["error_code"] == "CSO_MAPPER_ERROR"
    assert isinstance(batch["errors"][1]["error"], ValueError)
    assert len(created_executors[0].submitted_payloads) == 2


@patch("skg_pipeline.modules.stage2_secondary.cso_enrichment.worker.ProcessPoolExecutor")
def test_process_batch_collects_raw_response_error(mock_executor_cls):
    """Data assembly failure (topic serialisation crashes) → errors[] contains CSO_RAW_RESPONSE_ERROR."""
    created_executors: list[_FakeExecutor] = []

    def _executor_factory(*, max_workers, initializer):
        executor = _FakeExecutor(max_workers=max_workers, initializer=initializer)
        created_executors.append(executor)
        return executor

    mock_executor_cls.side_effect = _executor_factory

    projected_papers = [
        {
            "paper_id": "paper_a",
            "core_title": "deep_learning",
            "core_abstract": "abstract a",
            "core_keywords": ["dl"],
            "audit_job_id": "job_x",
        },
    ]

    with patch(
        "skg_pipeline.modules.stage2_secondary.cso_enrichment.worker.map_cso_output",
    ) as mock_map:
        # map_cso_output succeeds but returns a broken iterable → data assembly crashes
        mock_map.return_value = _FailingTopicsList()

        batches = list(
            process_batch(
                projected_papers=projected_papers,
                job_id="job_x",
                run_id="run_1",
                batch_size=10,
                workers=2,
            ),
        )

    assert len(batches) == 1
    batch = batches[0]

    assert len(batch["domain_data"]) == 0
    assert len(batch["errors"]) == 1
    assert batch["errors"][0]["paper_id"] == "paper_a"
    assert batch["errors"][0]["error_code"] == "CSO_RAW_RESPONSE_ERROR"
    assert isinstance(batch["errors"][0]["error"], RuntimeError)
    # The RawResponseDocument for the (successful) classifier output was logged
    # *before* the topic serialisation crash; the error handler does not
    # create a second RawResponseDocument (classifier output is already captured).
    assert len(batch["raw_responses"]) == 1
    assert batch["raw_responses"][0].is_success is True


@patch("skg_pipeline.modules.stage2_secondary.cso_enrichment.worker.ProcessPoolExecutor")
def test_process_batch_collects_memory_error(mock_executor_cls):
    """MemoryError during classification → errors[] contains CSO_MEMORY_ERROR."""
    mock_executor_cls.side_effect = lambda **kw: _MemoryErrorExecutor(**kw)

    projected_papers = [
        {
            "paper_id": "paper_mem_1",
            "core_title": "title_1",
            "core_abstract": "abstract_1",
            "core_keywords": ["k"],
            "audit_job_id": "job_x",
        },
        {
            "paper_id": "paper_mem_2",
            "core_title": "title_2",
            "core_abstract": "abstract_2",
            "core_keywords": ["k"],
            "audit_job_id": "job_x",
        },
    ]

    batches = list(
        process_batch(
            projected_papers=projected_papers,
            job_id="job_x",
            run_id="run_1",
            batch_size=10,
            workers=2,
        ),
    )

    assert len(batches) == 1
    batch = batches[0]

    # No papers made it through to domain_data
    assert len(batch["domain_data"]) == 0
    # Both papers failed → 2 errors
    assert len(batch["errors"]) == 2
    assert batch["errors"][0]["paper_id"] == "paper_mem_1"
    assert batch["errors"][0]["error_code"] == "CSO_MEMORY_ERROR"
    assert isinstance(batch["errors"][0]["error"], MemoryError)
    assert batch["errors"][1]["paper_id"] == "paper_mem_2"
    assert batch["errors"][1]["error_code"] == "CSO_MEMORY_ERROR"
    # Tracking raw_responses logged for failed papers
    assert len(batch["raw_responses"]) == 2
    for response in batch["raw_responses"]:
        assert response.is_success is False
        assert "not enough memory" in response.error_details


@patch("skg_pipeline.modules.stage2_secondary.cso_enrichment.worker.ProcessPoolExecutor")
def test_process_batch_broken_pool_with_existing_errors(mock_executor_cls):
    """BrokenProcessPool flushes partial batch with *existing errors* before raising."""
    mock_executor_cls.side_effect = lambda **kw: _BrokenPoolWithErrorsExecutor(**kw)

    projected_papers = [
        {
            "paper_id": "paper_oom",
            "core_title": "oom_paper",
            "core_abstract": "causes OOM",
            "core_keywords": ["k"],
            "audit_job_id": "job_x",
        },
        {
            "paper_id": "paper_kill",
            "core_title": "kill_paper",
            "core_abstract": "breaks pool",
            "core_keywords": ["k"],
            "audit_job_id": "job_x",
        },
    ]

    batches: list[dict] = []
    with pytest.raises(BrokenProcessPool, match="pool broken on second paper"):
        for batch in process_batch(
            projected_papers=projected_papers,
            job_id="job_x",
            run_id="run_1",
            batch_size=10,
            workers=2,
        ):
            batches.append(batch)

    # Partial batch yielded before raise — contains the MemoryError from paper 1
    assert len(batches) == 1
    batch = batches[0]

    # Paper 1 failed with MemoryError → no domain_data
    assert len(batch["domain_data"]) == 0
    # Paper 1's error collected
    assert len(batch["errors"]) == 1
    assert batch["errors"][0]["paper_id"] == "paper_oom"
    assert batch["errors"][0]["error_code"] == "CSO_MEMORY_ERROR"
    # Raw response for paper 1 logged
    assert len(batch["raw_responses"]) == 1
    assert batch["raw_responses"][0].is_success is False
    assert "OOM on first paper" in batch["raw_responses"][0].error_details
