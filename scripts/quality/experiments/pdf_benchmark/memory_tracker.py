"""
Memory tracking utility for benchmark monitoring.

Tracks peak RAM and VRAM usage during PDF processing.
Lifecycle: PERMANENT
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import psutil


@dataclass
class MemorySnapshot:
    """Single point-in-time memory measurement."""

    ram_mb: float
    vram_mb: Optional[float] = None


class MemoryTracker:
    """
    Context manager for tracking peak memory usage (RAM + VRAM).

    Usage:
        with MemoryTracker() as tracker:
            do_expensive_work()
        peak_ram = tracker.peak_ram_mb
        peak_vram = tracker.peak_vram_mb
    """

    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.peak_ram_mb: float = 0.0
        self.peak_vram_mb: Optional[float] = None
        self._vram_available = self._check_vram_availability()

    def __enter__(self) -> MemoryTracker:
        """Enter context manager and initialize tracking."""
        self.peak_ram_mb = self._get_ram_mb()
        if self._vram_available:
            self.peak_vram_mb = self._get_vram_mb()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit context - peak values already tracked."""
        pass

    def sample(self) -> MemorySnapshot:
        """Take a snapshot of current memory usage."""
        ram = self._get_ram_mb()
        vram = self._get_vram_mb() if self._vram_available else None

        # Update peaks
        if ram > self.peak_ram_mb:
            self.peak_ram_mb = ram

        if vram is not None and (
            self.peak_vram_mb is None or vram > self.peak_vram_mb
        ):
            self.peak_vram_mb = vram

        return MemorySnapshot(ram_mb=ram, vram_mb=vram)

    def _get_ram_mb(self) -> float:
        """Get current process RAM usage in MB."""
        try:
            # RSS: Resident Set Size (physical memory in use)
            return self.process.memory_info().rss / 1024 / 1024
        except Exception:
            return 0.0

    def _get_vram_mb(self) -> Optional[float]:
        """Get current GPU memory (VRAM) usage in MB."""
        if not self._vram_available:
            return None

        try:
            import torch

            if not torch.cuda.is_available():
                return None

            # Get allocated memory for all GPUs
            return torch.cuda.memory_allocated() / 1024 / 1024
        except Exception:
            return None

    def _check_vram_availability(self) -> bool:
        """Check if VRAM tracking is possible."""
        try:
            import torch

            return torch.cuda.is_available()
        except ImportError:
            return False


def get_memory_stats() -> dict[str, Optional[float]]:
    """Get current memory statistics as dict."""
    tracker = MemoryTracker()
    snapshot = tracker.sample()

    return {
        "peak_ram_mb": round(tracker.peak_ram_mb, 2),
        "peak_vram_mb": round(tracker.peak_vram_mb, 2)
        if tracker.peak_vram_mb is not None
        else None,
    }
