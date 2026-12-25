# Copyright (c) 2026 Jaroslav Tóth
"""Tests of the simulator client against the real simulator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import pytest

from mnetcast_training.simulator.errors import SimulatorOutOfMemoryError, SimulatorResponseError
from mnetcast_training.simulator.models import (
    CalibrateRequest,
    CreateSessionRequest,
    FailureScenario,
    StateRequest,
    TopologyRequest,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from contextlib import AbstractContextManager

    from mnetcast_training.simulator.client import SimulatorClient
    from mnetcast_training.simulator.models import Session

pytestmark = pytest.mark.component

STREAMS = 10
NOT_FOUND = 404
BAD_REQUEST = 400


def _request(cluster_count: int = 1, failure_scenarios: tuple[FailureScenario, ...] = ()) -> CreateSessionRequest:
    return CreateSessionRequest(
        topology=TopologyRequest(cluster_count=cluster_count, mean_galaxy_size=12, mean_cluster_size=1, seed=11),
        state=StateRequest(
            mean_interface_load=0.4,
            stream_count=STREAMS,
            mean_stream_bandwidth=20_000_000,
            mean_subscribers_per_stream=6,
            mean_replication_points_per_stream=2,
            seed=12,
        ),
        failure_scenarios=failure_scenarios,
        settings={"environment": {"actionSpace": {"rpfOverrides": False}}},
    )


@pytest.fixture
def session(client: SimulatorClient) -> Iterator[Session]:
    """Create a small session, and delete it after the test.

    Yields:
        The session.

    """
    created = client.create_session(_request())
    yield created
    client.delete_session(created.id)


def _allowed(client: SimulatorClient, session_id: str, action_type: str) -> int:
    mask = client.mask(session_id).mask
    return next(
        action.index
        for action in client.actions(session_id).actions
        if action.type == action_type and mask[action.index]
    )


def test_every_description_of_a_session_agrees(client: SimulatorClient, session: Session) -> None:
    """Read each resource, and compare the sizes."""
    client.check_health()
    topology = client.topology(session.id)
    actions = client.actions(session.id)
    streams = client.streams(session.id)
    detail = client.stream(session.id, streams[0].id)
    observation = client.observe(session.id)
    mask = client.mask(session.id)
    state = client.state(session.id)

    assert client.session(session.id) == session.info
    assert len(topology.routers) == session.info.routers == observation.routers.rows
    assert 2 * len(topology.links) == 2 * session.info.links == observation.links.rows
    assert len(streams) == STREAMS == observation.streams.rows == state.streams
    assert len(observation.routers.values) == observation.routers.rows * len(observation.routers.names)
    assert observation.global_.rows == 1
    assert actions.size == len(actions.actions) == mask.size == len(mask.mask)
    assert detail.intent is not None
    assert len(detail.intent.receivers) == streams[0].receivers == len(detail.quality)
    assert state.summary.viewers == state.viewers > 0


def test_settings_of_the_request_apply(client: SimulatorClient, session: Session) -> None:
    """Override a simulator setting for one session."""
    environment = client.session_settings(session.id)["environment"]

    assert isinstance(environment, dict)
    assert isinstance(environment["actionSpace"], dict)
    assert environment["actionSpace"]["rpfOverrides"] is False
    assert "SetRpfOverride" not in {action.type for action in client.actions(session.id).actions}


def test_an_episode_can_be_repeated_after_a_reset(client: SimulatorClient, session: Session) -> None:
    """Try an action, carry it out, go back to the start, and get the same result again."""
    move = _allowed(client, session.id, "MoveRendezvousPoint")
    start = client.observe(session.id)
    start_reward = client.reward(session.id)

    trial = client.try_action(session.id, move)
    assert not trial.committed
    assert trial.version == client.session(session.id).version == 0

    step = client.step(session.id, move, version=0)
    assert step.committed
    assert step.version == client.session(session.id).version == 1
    assert step.action.index == move
    assert step.reconfiguration.changed_streams == (step.action.stream_id,)
    assert (step.reward, step.metrics) == (trial.reward, trial.metrics)
    assert client.observe(session.id) != start

    assert client.reset(session.id) == session.info
    assert client.observe(session.id) == start
    assert client.reward(session.id) == start_reward
    assert client.step(session.id, move, version=0) == step


def test_calibration_changes_the_session(client: SimulatorClient, session: Session) -> None:
    """Calibrate with a few short walks; settings that are not given keep the session's value."""
    calibration = client.calibrate(session.id, CalibrateRequest(walks=1, walk_length=2, actions_per_state=2, seed=5))

    assert calibration.transitions > 0
    assert calibration.weights.loss > 0
    assert client.session(session.id).calibrated


def test_a_failure_scenario_is_accepted(client: SimulatorClient, session: Session) -> None:
    """Weigh the failure of a link of the same seeded network."""
    link = client.topology(session.id).links[0].id
    scenario = FailureScenario(failed_links=(link,), weight=0.5)

    created = client.create_session(_request(failure_scenarios=(scenario,)))
    try:
        assert client.reward(created.id).total <= client.reward(session.id).total
    finally:
        client.delete_session(created.id)


def test_sessions_are_listed_until_deleted(client: SimulatorClient) -> None:
    """Use two sessions from two threads, and delete them."""

    def run(_: int) -> str:
        created = client.create_session(_request())
        client.step(created.id, _allowed(client, created.id, "SetMofrr"), version=0)
        return created.id

    with ThreadPoolExecutor(2) as pool:
        ids = set(pool.map(run, range(2)))

    assert ids <= {listed.id for listed in client.sessions()}
    for session_id in ids:
        client.delete_session(session_id)
    assert not ids & {listed.id for listed in client.sessions()}


def test_refusals_carry_the_simulators_status(client: SimulatorClient, session: Session) -> None:
    """Report an unknown session, an action out of range and a request the simulator does not accept."""
    with pytest.raises(SimulatorResponseError, match="No session 'gone'") as unknown:
        client.observe("gone")
    with pytest.raises(SimulatorResponseError, match="out of range") as out_of_range:
        client.step(session.id, 1_000_000, version=0)
    with pytest.raises(SimulatorResponseError) as invalid:
        client.create_session(_request(cluster_count=0))

    assert unknown.value.status == NOT_FOUND
    assert out_of_range.value.status == invalid.value.status == BAD_REQUEST


def test_running_out_of_memory_is_recognised(
    start_simulator: Callable[[str], AbstractContextManager[SimulatorClient]],
) -> None:
    """Ask a simulator with a tiny heap for a network that does not fit."""
    with start_simulator("48m") as small, pytest.raises(SimulatorOutOfMemoryError, match="out of memory"):
        small.create_session(_request(cluster_count=40))
