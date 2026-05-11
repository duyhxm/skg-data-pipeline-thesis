"""Process-global cooperative shutdown flag (POSIX SIGINT/SIGTERM)."""

from __future__ import annotations

import logging
import signal
import threading
from typing import ClassVar


class ShutdownCoordinator:
    """Thread-safe idempotent shutdown request for the orchestrator CLI process."""

    EXIT_SIGINT_DEFAULT = 130
    EXIT_SIGTERM_DEFAULT = 143

    _installed: ClassVar[bool] = False

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason = ""
        self._logger = logging.getLogger(__name__)

    def request_shutdown(self, reason: str) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._reason = reason.strip() or "shutdown_requested"
            self._event.set()
            self._logger.warning(
                "Pipeline shutdown requested",
                extra={
                    "event": "pipeline_shutdown_requested",
                    "shutdown_reason": self._reason,
                },
            )

    def is_shutdown_requested(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        return self._reason

    def preferred_exit_code(self) -> int:
        r = self._reason.upper()
        if "SIGTERM" in r:
            return self.EXIT_SIGTERM_DEFAULT
        return self.EXIT_SIGINT_DEFAULT

    def install_signal_handlers(self) -> None:
        """Register SIGINT / SIGTERM. Safe to call once; repeats are no-op."""
        if ShutdownCoordinator._installed:
            return

        coordinator = self

        def _handler(signum: int, _frame: object | None) -> None:
            if signum == signal.SIGINT:
                coordinator.request_shutdown("SIGINT")
            elif signum == signal.SIGTERM:
                coordinator.request_shutdown("SIGTERM")
            else:
                coordinator.request_shutdown(f"SIGNAL_{signum}")

        try:
            signal.signal(signal.SIGINT, _handler)
        except ValueError:
            # Not main thread or signals unavailable
            coordinator._logger.debug("SIGINT handler not installed")
        try:
            signal.signal(signal.SIGTERM, _handler)
        except ValueError:
            coordinator._logger.debug("SIGTERM handler not installed")
        ShutdownCoordinator._installed = True
