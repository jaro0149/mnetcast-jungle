# Copyright (c) 2026 Jaroslav Tóth
"""Tests of the stored scenarios and episodes."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import pytest

from mnetcast_training.simulator.scenarios import scenario_id_of
from mnetcast_training.store.episode import REWARD_TERMS, Episode, EpisodeRecorder
from mnetcast_training.store.files import MissingColumnError, StoreError
from mnetcast_training.store.store import EPISODES_DIRECTORY, INCOMPLETE_DIRECTORY, DataStore
from tests.unit.fake_session import ACTIONS, WEIGHTS, FakeSession, penalties, request_with

if TYPE_CHECKING:
    from pathlib import Path

REQUEST = request_with(WEIGHTS)
OTHER_WEIGHTS = {term: 7.5 * weight for term, weight in WEIGHTS.items()}
CHOSEN = (2, 1, 4)


def _episode(session: FakeSession | None = None) -> Episode:
    recorder = EpisodeRecorder((session or FakeSession()).network_session)
    for action in CHOSEN:
        recorder.step(action)
    return recorder.episode(policy="random", seed=5, truncated=True)


def test_episode_round_trip(tmp_path: Path) -> None:
    """Read everything back as it was seen, state by state."""
    store = DataStore(tmp_path)
    scenario_id = store.add_scenario(REQUEST, FakeSession().network_session)
    written = _episode()
    episode_id = store.add_episode(scenario_id, written)

    assert store.scenario_ids == (scenario_id,)
    assert store.episode_ids(scenario_id) == (episode_id,)
    read = DataStore(tmp_path).episode(scenario_id, episode_id)

    assert read.info == written.info
    assert (read.info.policy, read.info.seed, read.info.length, read.info.truncated) == ("random", 5, 3, True)
    stored = read.arrays()
    for name, array in written.arrays().items():
        np.testing.assert_array_equal(stored[name], array, err_msg=name)
        assert stored[name].dtype == array.dtype, name

    assert read.actions.tolist() == list(CHOSEN)
    reference = FakeSession()
    for state in range(len(CHOSEN) + 1):
        reference.version = state
        observation = reference.observe()
        assert read.routers.values[state].ravel().tolist() == list(observation.routers.values)
        assert read.global_.values[state].tolist() == list(observation.global_.values)
        assert read.mask(state).tolist() == list(reference.mask().mask)
        entries, fan_out = read.tree(state)
        assert entries.ravel().tolist() == list(observation.tree_entries)
        assert fan_out.tolist() == list(observation.tree_fan_out)
        assert read.stream_rendezvous_points[state].tolist() == [1, -1]
        assert read.metrics.select(["lost_viewers"])[state].item() == state


def test_scenario_round_trip(tmp_path: Path) -> None:
    """Name routers and streams by row, both directions of a link and the arguments of every action."""
    store = DataStore(tmp_path)
    scenario = store.scenario(store.add_scenario(REQUEST, FakeSession().network_session))
    network = scenario.network

    assert (scenario.info.routers, scenario.info.links, scenario.info.streams) == (3, 2, 2)
    assert scenario.info.request.topology == REQUEST.topology
    assert network.router_names.tolist() == ["r1", "r2", "r3"]
    assert network.router_subscribers.tolist() == [8, 8, 8]
    assert network.router_is_candidate.tolist() == [False, True, True]
    assert tuple(network.link_ends.ravel().tolist()) == FakeSession().observe().link_ends
    assert network.link_metric.tolist() == [10, 20, 10, 20]
    assert network.receivers.tolist() == [[0, 2], [0, 1], [1, 0]]
    assert network.receiver_viewers.tolist() == [5, 1, 2]
    assert [network.action_type_names[row] for row in network.action_type] == [action.type for action in ACTIONS]
    assert network.action_stream.tolist() == [-1, 1, 0, 0, -1, -1, -1, -1, -1]
    assert network.action_router.tolist() == [-1, -1, -1, -1, 1, 1, 2, 0, -1]
    assert network.action_rendezvous_point.tolist() == [-1, -1, 2, -1, -1, -1, -1, -1, -1]
    assert network.action_enabled.tolist() == [-1, -1, -1, 0, 1, -1, -1, -1, -1]
    assert network.action_threshold_bps.tolist() == [-1, -1, -1, -1, -1, -1, 500, -1, -1]
    assert (network.action_upstream[7], network.action_neighbor[7]) == (2, 1)


def test_reward_weights_change_neither_the_scenario_nor_the_stored_terms(tmp_path: Path) -> None:
    """Store the penalties themselves, whatever they were weighed with."""
    store = DataStore(tmp_path)
    first = store.add_scenario(REQUEST, FakeSession().network_session)
    second = store.add_scenario(request_with(OTHER_WEIGHTS), FakeSession(OTHER_WEIGHTS).network_session)
    expected = [[penalties(state)[term] for term in REWARD_TERMS] for state in range(len(CHOSEN) + 1)]

    assert first == second
    assert store.scenario_ids == (first,)
    np.testing.assert_allclose(_episode().rewards.values, expected, rtol=1e-12)
    np.testing.assert_allclose(_episode(FakeSession(OTHER_WEIGHTS)).rewards.values, expected, rtol=1e-12)
    text = (tmp_path / "scenarios" / first / "scenario.json").read_text()
    assert "headroomThreshold" in text, "it changes the term itself"
    assert "efficiency" not in text


def test_scenario_id_depends_on_what_is_generated() -> None:
    """Tell other networks and other terms apart."""
    settings = {"environment": {"rewardWeights": {**WEIGHTS, "perViewer": False}}}

    assert scenario_id_of(REQUEST) != scenario_id_of(request_with(WEIGHTS, seed=99))
    assert scenario_id_of(REQUEST) != scenario_id_of(REQUEST.model_copy(update={"settings": settings}))


def test_added_feature_does_not_break_old_data() -> None:
    """Find columns by name, although a newer simulator put another one first."""
    old = _episode()
    new = _episode(FakeSession(extra_feature=True))

    assert new.routers.names == ("new", "load", "viewers")
    for names in (["load", "viewers"], ["viewers", "load"], ["viewers"]):
        np.testing.assert_array_equal(new.routers.select(names), old.routers.select(names))


def test_missing_feature_is_named() -> None:
    """Refuse data that lacks what a network needs."""
    with pytest.raises(MissingColumnError, match="no new; it has load, viewers"):
        _episode().routers.select(["load", "new"])


def test_interrupted_write_leaves_no_episode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Show an episode only when both of its files are complete, and write it again without trouble."""
    store = DataStore(tmp_path)
    scenario_id = store.add_scenario(REQUEST, FakeSession().network_session)
    seen: list[list[str]] = []

    def fail(*_: object, **__: object) -> None:
        seen.extend([path.name for path in entry.iterdir()] for entry in (tmp_path / INCOMPLETE_DIRECTORY).iterdir())
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("numpy.savez_compressed", fail)
        with pytest.raises(KeyboardInterrupt):
            store.add_episode(scenario_id, _episode())

    assert [sorted(names) for names in seen] == [["episode.json", "steps.npz"]]
    assert store.episode_ids(scenario_id) == ()
    assert list((tmp_path / INCOMPLETE_DIRECTORY).iterdir()) == []

    # A killed process cannot clean up; what it leaves is not read.
    (tmp_path / INCOMPLETE_DIRECTORY / "left-over").mkdir()
    episode_id = store.add_episode(scenario_id, _episode())
    assert store.episode_ids(scenario_id) == (episode_id,)


def test_known_scenario_must_still_be_the_same(tmp_path: Path) -> None:
    """Notice when other settings of the server turn the same request into something else."""
    store = DataStore(tmp_path)
    store.add_scenario(REQUEST, FakeSession().network_session)

    newer = FakeSession()
    newer.environment = {**newer.environment, "addedLater": 1}
    store.add_scenario(REQUEST, newer.network_session)

    other_network = FakeSession()
    other_network.capacity = 999
    other_settings = FakeSession()
    other_settings.environment = {"actionMaskLookahead": True}
    for session in (other_network, other_settings):
        with pytest.raises(StoreError, match="another network or other simulator settings"):
            store.add_scenario(REQUEST, session.network_session)


def test_parallel_writers_share_a_scenario(tmp_path: Path) -> None:
    """Store a scenario once, and every episode."""
    store = DataStore(tmp_path)
    writers = 8

    def write(_: int) -> str:
        return store.add_episode(store.add_scenario(REQUEST, FakeSession().network_session), _episode())

    with ThreadPoolExecutor(writers) as workers:
        episodes = list(workers.map(write, range(writers)))

    (scenario_id,) = store.scenario_ids
    assert store.episode_ids(scenario_id) == tuple(sorted(episodes))
    assert len(set(episodes)) == writers


def test_unreadable_data_is_reported(tmp_path: Path) -> None:
    """Name the file for unknown ids and for data of another version."""
    store = DataStore(tmp_path)
    assert store.scenario_ids == ()
    with pytest.raises(StoreError, match="before its episodes"):
        store.add_episode("unknown", _episode())
    with pytest.raises(StoreError, match=r"scenario\.json"):
        store.scenario("unknown")

    scenario_id = store.add_scenario(REQUEST, FakeSession().network_session)
    episode_id = store.add_episode(scenario_id, _episode())
    path = tmp_path / EPISODES_DIRECTORY / scenario_id / episode_id / "episode.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"schema_version": 99}))
    with pytest.raises(StoreError, match="schema version 99"):
        store.episode(scenario_id, episode_id)


def test_recorder_refuses_what_cannot_be_stored() -> None:
    """Start in the initial state, with weights that can be divided out, and store at least one step."""
    stepped = FakeSession()
    stepped.version = 1
    calibrated = FakeSession()
    calibrated.calibrated = True
    unweighted = FakeSession({**WEIGHTS, "efficiency": 0})
    for session, reason in ((stepped, "reset it"), (calibrated, "calibrated"), (unweighted, "efficiency")):
        with pytest.raises(ValueError, match=reason):
            EpisodeRecorder(session.network_session)

    with pytest.raises(ValueError, match="at least one step"):
        EpisodeRecorder(FakeSession().network_session).episode(policy="random", seed=1, truncated=True)
