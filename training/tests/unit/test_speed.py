# Copyright (c) 2026 Jaroslav Tóth
"""Tests of measuring how fast a run goes."""

from __future__ import annotations

import pytest

from mnetcast_training.run.speed import SpeedMeter


class _Clock:
    """Stands still until a test moves it."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """Replace the time.

    Returns:
        The clock to move.

    """
    clock = _Clock()
    monkeypatch.setattr("mnetcast_training.run.speed.monotonic", clock)
    return clock


def test_speed_counts_from_the_start_of_the_process(clock: _Clock) -> None:
    """Leave out what a resumed run did before, and survive a measurement without time."""
    meter = SpeedMeter(60, steps=1000, updates=500)
    assert meter.measure(1000, 500) == (0, 0, 0)

    with meter.waiting():
        clock.now += 4
    clock.now += 6

    assert meter.measure(1020, 505) == pytest.approx((2, 0.5, 0.4))


def test_old_measurements_are_forgotten(clock: _Clock) -> None:
    """Show the speed of the last while, not of the whole run."""
    meter = SpeedMeter(10, steps=0, updates=0)
    with meter.waiting():
        clock.now += 20
    meter.measure(20, 0)
    clock.now += 10

    assert meter.measure(70, 50) == pytest.approx((5, 5, 0))


def test_other_work_does_not_count(clock: _Clock) -> None:
    """Leave out the time, as if the clock had stood still."""
    meter = SpeedMeter(60, steps=0, updates=0)
    clock.now += 5
    with meter.leaving_out():
        clock.now += 100
    clock.now += 5

    assert meter.measure(20, 10) == pytest.approx((2, 1, 0))
