# Copyright (c) 2026 Jaroslav Tóth
"""Tests of choosing actions for several sessions at once."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
import torch

from mnetcast_training.graph import ACTION_TYPES, GraphBuilder, ModelInput
from mnetcast_training.model import ActionValueNetwork
from mnetcast_training.rl import ExploringAgent
from mnetcast_training.settings import ModelSettings
from tests.tensors import values
from tests.unit.random_network import random_network

pytestmark = pytest.mark.usefixtures("one_thread")


def _state(routers: int, which: list[int] | None = None) -> ModelInput:
    """Take a state in which some actions are allowed, or every other one.

    Returns:
        The state.

    """
    sample = random_network(routers)
    builder = GraphBuilder(sample.network)
    graph = builder.from_observation(sample.observation)
    allowed = which or list(range(1, len(sample.network.action_type), 2))
    return ModelInput(graph, builder.actions_in(graph, torch.tensor(allowed)))


@pytest.mark.parametrize("max_batch_elements", [10**9, 1])
def test_without_exploration_every_state_gets_its_best_action(max_batch_elements: int) -> None:
    """Answer in the order of the states, with the simulator's indices."""
    network = ActionValueNetwork(ModelSettings(hidden_size=16, layers=1, attention_heads=2, score_unit=1.0))
    states = [_state(routers) for routers in (12, 20, 15)]
    agent = ExploringAgent(network, np.random.default_rng(1), max_batch_elements)

    chosen = agent.choose(states, 0.0)

    for state, action in zip(states, chosen, strict=True):
        with torch.no_grad():
            scores = values(network(*state))
        assert action == values(state.actions.index)[int(np.argmax(scores))]


def test_exploration_draws_the_type_first() -> None:
    """Choose each allowed type equally often, no matter how many actions it has, and only allowed actions."""
    network = ActionValueNetwork(ModelSettings(hidden_size=16, layers=1, attention_heads=2, score_unit=1.0))
    state = _state(12)
    allowed: dict[int, int] = dict(zip(values(state.actions.index), values(state.actions.type), strict=True))
    agent = ExploringAgent(network, np.random.default_rng(1), 1)

    chosen = agent.choose([state] * 2000, 1.0)

    counts = Counter(ACTION_TYPES[allowed[action]] for action in chosen)
    assert len(counts) == len(set(allowed.values()))
    assert max(counts.values()) < 1.4 * min(counts.values())


def test_the_rate_is_the_share_of_random_actions() -> None:
    """Mix both kinds without mixing up the states."""
    network = ActionValueNetwork(ModelSettings(hidden_size=16, layers=1, attention_heads=2, score_unit=1.0))
    states = [_state(12, [0, 5, 6, 7, 8]), _state(12, [1])]
    agent = ExploringAgent(network, np.random.default_rng(1), 10**9)
    best, _ = agent.choose(states, 0.0)

    chosen = agent.choose(states * 300, 0.5)

    assert set(chosen[1::2]) == {1}
    # Half of the actions are the best one, and so are a few of the random ones.
    assert chosen[::2].count(best) / 300 == pytest.approx(0.65, abs=0.15)


def test_nobody_asks() -> None:
    """Return nothing for no states."""
    network = ActionValueNetwork(ModelSettings(hidden_size=16, layers=1, attention_heads=2, score_unit=1.0))

    assert ExploringAgent(network, np.random.default_rng(1), 1).choose([], 0.0) == []
