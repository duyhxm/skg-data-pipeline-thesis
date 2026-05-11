"""
Purpose: Evaluator namespace for benchmark scoring adapters.
Lifecycle: PERMANENT
"""

from scripts.quality.experiments.pdf_benchmark.evaluators.olmocr_harness import (
    run_olmocr_evaluation,
)

__all__ = ["run_olmocr_evaluation"]
