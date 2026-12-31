# Copyright (c) 2026 Jaroslav Tóth
"""Ctrl+C as a request to stop in an orderly way."""

from __future__ import annotations

import os
import signal
import time
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FrameType, TracebackType

_STDERR = 2
_SIGNALS = (signal.SIGINT, signal.SIGTERM)
_NOTICE = b"\nStopping after the current steps; press Ctrl+C again to stop at once and lose what is not saved\n"


class StopSignal:
    """Notes the first Ctrl+C or SIGTERM inside its ``with`` block, and lets a second one end the process at once.

    ``uv run`` may deliver one key press twice, so signals shortly after the first one are ignored. Use it in the main
    thread, which is the only one that Python lets handle signals.
    """

    def __init__(self, repeated_signal_seconds: float) -> None:
        """Prepare to listen.

        Args:
            repeated_signal_seconds: how long after the first signal another one counts as the same.

        """
        self._repeated_signal_seconds = repeated_signal_seconds
        self._first: float | None = None
        self._previous: dict[signal.Signals, Callable[[int, FrameType | None], Any] | int | None] = {}

    @property
    def requested(self) -> bool:
        """Whether the run should stop."""
        return self._first is not None

    def __enter__(self) -> Self:
        """Listen from now on.

        Returns:
            This object.

        """
        self._previous = {number: signal.signal(number, self._handle) for number in _SIGNALS}
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Leave the signals to whoever handled them before, or ignore them if the process is about to end.

        The repetition of a key press can arrive after a quick stop, and would make an orderly end look like a crash.
        """
        for number, handler in self._previous.items():
            signal.signal(number, signal.SIG_IGN if self.requested else handler)

    def _handle(self, number: int, _: FrameType | None) -> None:
        now = time.monotonic()
        if self._first is None:
            self._first = now
            # Not through sys.stderr, which the interrupted code may be writing to.
            os.write(_STDERR, _NOTICE)
        elif now - self._first >= self._repeated_signal_seconds:
            signal.signal(number, signal.SIG_DFL)
            signal.raise_signal(number)
