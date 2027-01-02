# Copyright (c) 2026 Jaroslav Tóth
"""How fast a run goes, and what it waits for."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from time import monotonic
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Generator


class Speed(NamedTuple):
    """Averages over the latest time.

    Attributes:
        steps_per_second: actions carried out in the simulator, in all sessions together.
        updates_per_second: updates of the network.
        waiting_share: how much of the time the trainer had nothing to do until the simulator answered.

    """

    steps_per_second: float
    updates_per_second: float
    waiting_share: float


class _Mark(NamedTuple):
    time: float
    steps: int
    updates: int
    waited: float


class SpeedMeter:
    """Compares the counters with those of a while ago."""

    def __init__(self, seconds: float, steps: int, updates: int) -> None:
        """Start now.

        Args:
            seconds: the time to average over.
            steps: the actions so far, which do not count as done by this process.
            updates: the updates so far, likewise.

        """
        self._seconds = seconds
        self._waited = 0.0
        self._left_out = 0.0
        self._marks = deque([_Mark(monotonic(), steps, updates, 0.0)])

    @contextmanager
    def waiting(self) -> Generator[None]:
        """Count the time of a ``with`` block as waiting for the simulator.

        Yields:
            Nothing.

        """
        started = monotonic()
        try:
            yield
        finally:
            self._waited += monotonic() - started

    @contextmanager
    def leaving_out(self) -> Generator[None]:
        """Do not count the time of a ``with`` block at all, because something else than training is done in it.

        Yields:
            Nothing.

        """
        started = monotonic()
        try:
            yield
        finally:
            self._left_out += monotonic() - started

    def measure(self, steps: int, updates: int) -> Speed:
        """Average from the start, or from the latest measurement that is old enough.

        Returns:
            The speed, all 0 if no time has passed.

        """
        now = _Mark(monotonic() - self._left_out, steps, updates, self._waited)
        self._marks.append(now)
        while self._marks[1].time <= now.time - self._seconds:
            self._marks.popleft()
        first = self._marks[0]
        elapsed = now.time - first.time
        if not elapsed:
            return Speed(0.0, 0.0, 0.0)
        return Speed(
            (steps - first.steps) / elapsed, (updates - first.updates) / elapsed, (now.waited - first.waited) / elapsed
        )
