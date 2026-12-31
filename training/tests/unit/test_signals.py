# Copyright (c) 2026 Jaroslav Tóth
"""Tests of stopping with Ctrl+C."""

from __future__ import annotations

import os
import signal
from threading import Event
from typing import TYPE_CHECKING

import pytest

from mnetcast_training.utils.signals import StopSignal

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.usefixtures("restored_signals")


@pytest.fixture
def restored_signals() -> Iterator[None]:
    """Keep the signals of the test run as they were.

    Yields:
        Nothing.

    """
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    yield
    for number, handler in handlers.items():
        signal.signal(number, handler)


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_one_key_press_that_arrives_twice_only_asks_to_stop(number: signal.Signals) -> None:
    """Note the signal, and survive its repetition, also when it comes after the end."""
    with StopSignal(60) as stop:
        assert not stop.requested
        signal.raise_signal(number)
        signal.raise_signal(number)
        assert stop.requested

    signal.raise_signal(number)


def test_signals_are_given_back() -> None:
    """Leave no trace if nobody asked to stop."""
    before = signal.getsignal(signal.SIGINT)
    with StopSignal(60):
        assert signal.getsignal(signal.SIGINT) is not before

    assert signal.getsignal(signal.SIGINT) is before


def test_a_second_key_press_ends_the_process() -> None:
    """Die from the signal in a child process, as without a handler."""
    child = os.fork()
    if not child:
        with StopSignal(0):
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGINT)
            Event().wait(10)
        os._exit(0)

    _, status = os.waitpid(child, 0)

    assert os.WIFSIGNALED(status)
    assert os.WTERMSIG(status) == signal.SIGINT
