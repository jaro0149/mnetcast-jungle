# Copyright (c) 2026 Jaroslav Tóth
"""Tests that no run leaves sessions in the real simulator."""

from __future__ import annotations

import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mnetcast_training.simulator.client import SimulatorClient
from mnetcast_training.simulator.errors import SimulatorTimeoutError
from mnetcast_training.simulator.session import SimulatorSessions
from tests.component.requests import STREAMS, small_request

if TYPE_CHECKING:
    from collections.abc import Generator

pytestmark = pytest.mark.component

SLOW_CLUSTERS = 20  # takes a second or more to create
CREATE_LIMIT_SECONDS = 30


@contextmanager
def _run_to_kill(client: SimulatorClient, runs: Path, *, clusters: int, until: str) -> Generator[None]:
    """Start another run, wait for its message, and kill it at the end of the block."""
    process = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-m", "tests.component.crashing_run", str(client.settings.url), str(runs), str(clusters)],
        cwd=Path(__file__).parents[2],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    with process.stdout as output:
        try:
            while (line := output.readline().strip()) != until:
                assert line, "The other run ended early"
            yield
        finally:
            process.kill()
            process.wait()


def _wait_for_session(client: SimulatorClient) -> None:
    deadline = time.monotonic() + CREATE_LIMIT_SECONDS
    while not client.sessions():
        assert time.monotonic() < deadline, "The simulator did not finish creating the session"
        time.sleep(0.05)


def test_an_episode_runs_and_nothing_is_left(client: SimulatorClient, tmp_path: Path) -> None:
    """Read the network, run two equal episodes, and end normally."""
    with SimulatorSessions(client, tmp_path) as sessions, sessions.open(small_request()) as session:
        assert len(client.sessions()) == 1
        assert len(session.receivers) == STREAMS
        routers = {router.id for router in session.topology.routers}
        assert all(receiver.router in routers and receiver.viewers > 0 for row in session.receivers for receiver in row)
        viewers = [sum(receiver.viewers for receiver in row) for row in session.receivers]
        assert viewers == [stream.viewers for stream in client.streams(session.id)]

        episodes: list[list[float]] = []
        for _ in range(2):
            rewards = [session.reward().total]
            for _ in range(3):
                allowed = session.mask().mask
                last = next(index for index in reversed(range(len(allowed))) if allowed[index])
                rewards.append(session.step(last).reward.total)
            assert session.version == len(rewards) - 1
            episodes.append(rewards)
            session.reset()
        assert episodes[0] == episodes[1]

    assert client.sessions() == ()


def test_a_failed_run_leaves_nothing(client: SimulatorClient, tmp_path: Path) -> None:
    """End with an error while a session is open.

    Raises:
        ZeroDivisionError: caught by the test itself.

    """
    with (
        pytest.raises(ZeroDivisionError),
        SimulatorSessions(client, tmp_path) as sessions,
        sessions.open(small_request()),
    ):
        raise ZeroDivisionError

    assert client.sessions() == ()


def test_a_killed_run_is_cleaned_up_by_the_next(client: SimulatorClient, tmp_path: Path) -> None:
    """Leave a working run and other programs alone, and delete the run's session once it was killed."""
    other = client.create_session(small_request())
    try:
        with _run_to_kill(client, tmp_path, clusters=1, until="open"), SimulatorSessions(client, tmp_path):
            assert len(client.sessions()) == 2  # ruff: ignore[magic-value-comparison]
        assert len(client.sessions()) == 2, "the killed run could not delete its session"  # ruff: ignore[magic-value-comparison]

        with SimulatorSessions(client, tmp_path):
            assert [session.id for session in client.sessions()] == [other.id]
    finally:
        client.delete_session(other.id)


def test_a_run_killed_during_a_create_is_cleaned_up(client: SimulatorClient, tmp_path: Path) -> None:
    """Delete a session whose id no run ever learned."""
    with _run_to_kill(client, tmp_path, clusters=SLOW_CLUSTERS, until="creating"):
        time.sleep(0.3)
        assert client.sessions() == (), "the simulator must still be creating the session"

    with SimulatorSessions(client, tmp_path):
        pass  # Too early: the session does not exist yet, but it is not forgotten.
    _wait_for_session(client)

    with SimulatorSessions(client, tmp_path):
        assert client.sessions() == ()


def test_a_create_that_timed_out_is_cleaned_up(client: SimulatorClient, tmp_path: Path) -> None:
    """Delete the session that the simulator created after the client had given up."""
    impatient = client.settings.model_copy(update={"create_timeout_seconds": 0.2})
    with (
        SimulatorClient(impatient) as impatient_client,
        SimulatorSessions(impatient_client, tmp_path) as sessions,
        pytest.raises(SimulatorTimeoutError),
        sessions.open(small_request(cluster_count=SLOW_CLUSTERS)),
    ):
        pytest.fail("There is no session")
    _wait_for_session(client)

    with SimulatorSessions(client, tmp_path):
        assert client.sessions() == ()
