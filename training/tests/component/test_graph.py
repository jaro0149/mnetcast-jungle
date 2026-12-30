# Copyright (c) 2026 Jaroslav Tóth
"""Build graphs and action tables from the real simulator's answers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from mnetcast_training.graph import ACTION_TYPES, GraphBuilder
from mnetcast_training.settings import load_settings
from mnetcast_training.simulator.session import SimulatorSessions
from mnetcast_training.store import EpisodeRecorder, StaticNetwork, open_store
from tests.component.requests import small_request
from tests.tensors import assert_same_graph, values

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue
    from torch import Tensor

    from mnetcast_training.simulator.client import SimulatorClient

pytestmark = pytest.mark.component

STEPS = 3


def test_live_and_stored_states_give_the_same_graphs(client: SimulatorClient, tmp_path: Path) -> None:
    """Build every graph twice: from the simulator's answers, and from what the store kept of them."""
    store = open_store(tmp_path / "data")
    weights: dict[str, JsonValue] = load_settings().reward.model_dump()  # the store refuses weights of 0
    environment: dict[str, JsonValue] = {"rewardWeights": weights, "actionSpace": {"rpfOverrides": True}}
    request = small_request().model_copy(update={"settings": {"environment": environment}})
    with SimulatorSessions(client, tmp_path / "runs") as sessions, sessions.open(request) as session:
        scenario_id = store.add_scenario(request, session)
        builder = GraphBuilder(StaticNetwork.of(session))
        recorder = EpisodeRecorder(session)
        live = [builder.from_observation(recorder.observation)]
        for _ in range(STEPS):
            recorder.step(int(np.flatnonzero(recorder.mask.mask)[-1]))  # the last actions set RPF overrides
            live.append(builder.from_observation(recorder.observation))
        episode_id = store.add_episode(scenario_id, recorder.episode(policy="test", seed=0, truncated=True))

    assert live[0]["router", "override_neighbor", "router"].edge_index.shape[1] == 0
    assert live[-1]["router", "override_neighbor", "router"].edge_index.shape[1] > 0
    stored_builder = GraphBuilder(store.scenario(scenario_id).network)
    episode = store.episode(scenario_id, episode_id)
    for state, expected in enumerate(live):
        graph = stored_builder.from_episode(episode, state)
        assert graph.validate()
        assert_same_graph(graph, expected)
        assert all(bool(tensor.isfinite().all()) for tensor in (*graph.x_dict.values(), *graph.edge_attr_dict.values()))


def test_action_rows_follow_the_simulators_indices(client: SimulatorClient, tmp_path: Path) -> None:
    """Compare every row with the action that the simulator has at that index, with all types of actions offered."""
    request = small_request().model_copy(
        update={"settings": {"environment": {"actionSpace": {"rpfOverrides": True, "sptThresholds": [None, 0, 1000]}}}}
    )
    with SimulatorSessions(client, tmp_path / "runs") as sessions, sessions.open(request) as session:
        builder = GraphBuilder(StaticNetwork.of(session))
        graph = builder.from_observation(session.observe())
        actions = session.actions.actions
        routers = [router.id for router in session.topology.routers]
        streams = [stream.id for stream in session.streams]

    table = builder.actions_in(graph, torch.arange(len(actions)))

    def names(rows: Tensor, ids: list[str]) -> list[str | None]:
        return [None if row < 0 else ids[row] for row in values(rows)]

    assert [action.index for action in actions] == list(range(len(table)))
    assert {action.type for action in actions} == set(ACTION_TYPES)
    assert [ACTION_TYPES[number] for number in values(table.type)] == [action.type for action in actions]
    assert names(table.stream, streams) == [action.stream_id for action in actions]
    assert names(table.router, routers) == [action.router for action in actions]
    assert names(table.rendezvous_point, routers) == [action.rendezvous_point for action in actions]
    assert names(table.upstream, routers) == [action.upstream for action in actions]
    assert names(table.neighbor, routers) == [action.neighbor for action in actions]
    on = [bool(action.enabled) or action.threshold is not None for action in actions]
    assert values(table.argument[:, 0].bool()) == on
