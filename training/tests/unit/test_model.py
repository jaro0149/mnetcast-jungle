# Copyright (c) 2026 Jaroslav Tóth
"""Tests of the network that scores actions, on random networks and with random weights."""

from __future__ import annotations

import math
from itertools import starmap
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from mnetcast_training.graph import ACTION_TYPES, EDGE_FEATURES, GraphBuilder, ModelInput, batches
from mnetcast_training.model import ActionValueNetwork
from mnetcast_training.settings import ModelSettings
from mnetcast_training.utils.device import choose_device
from tests.tensors import values
from tests.unit.random_network import RandomNetwork, random_network

if TYPE_CHECKING:
    from torch import Tensor

    from mnetcast_training.graph import EdgeType

SETTINGS = ModelSettings(hidden_size=16, layers=2, attention_heads=2, score_unit=1.0)
TOLERANCE = 1e-4


@pytest.fixture
def model() -> ActionValueNetwork:
    """Give a network with repeatable weights.

    Returns:
        The network.

    """
    torch.default_generator.manual_seed(1)
    return ActionValueNetwork(SETTINGS)


def _inputs(sample: RandomNetwork, which: Tensor | None = None) -> ModelInput:
    """Build the graph and the table of the given actions, by default all.

    Returns:
        What the network reads.

    """
    builder = GraphBuilder(sample.network)
    graph = builder.from_observation(sample.observation)
    everything = torch.arange(len(sample.network.action_type))
    return ModelInput(graph, builder.actions_in(graph, everything if which is None else which))


@pytest.mark.parametrize("routers", [12, 500])
def test_one_network_serves_every_size(model: ActionValueNetwork, routers: int) -> None:
    """Score every action of a small and of a large topology with the same weights."""
    graph, actions = _inputs(random_network(routers))

    scores = model(graph, actions)

    assert scores.shape == (len(actions),)
    assert scores.isfinite().all()
    assert len(scores.unique()) > len(ACTION_TYPES)


def test_only_allowed_actions_are_chosen(model: ActionValueNetwork) -> None:
    """Choose the best of what is left, even if every better action is not allowed."""
    sample = random_network(12)
    graph, actions = _inputs(sample)
    ranking: list[int] = values(model(graph, actions).argsort(descending=True))

    for forbidden in range(0, len(ranking), 7):
        mask = torch.ones(len(ranking), dtype=torch.bool)
        mask[ranking[:forbidden]] = False
        inputs = _inputs(sample, mask)
        chosen: int = values(inputs.actions.index[model.best_rows(*inputs)])[0]
        assert mask[chosen]
        assert chosen == ranking[forbidden]


def test_the_score_of_an_action_does_not_depend_on_the_others(model: ActionValueNetwork) -> None:
    """Score a single action, as training does, as high as among all."""
    sample = random_network(12)
    scores = model(*_inputs(sample))

    for index in range(0, len(scores), 9):
        alone = model(*_inputs(sample, torch.tensor([index])))
        assert values(alone) == pytest.approx([values(scores)[index]], abs=TOLERANCE)


def test_renumbering_the_routers_keeps_the_scores(model: ActionValueNetwork) -> None:
    """Score what an action does, not the numbers of the routers it names."""
    sample = random_network(40)
    order = np.random.default_rng(2).permutation(40)

    scores = model(*_inputs(sample))
    renumbered = model(*_inputs(sample.renumbered(order)))

    torch.testing.assert_close(renumbered, scores, atol=TOLERANCE, rtol=TOLERANCE)


def test_reordering_the_actions_reorders_the_scores(model: ActionValueNetwork) -> None:
    """Keep each score with its action."""
    sample = random_network(12)
    scores = model(*_inputs(sample))
    order = torch.randperm(len(scores))

    torch.testing.assert_close(model(*_inputs(sample, order)), scores[order], atol=TOLERANCE, rtol=TOLERANCE)


def test_gradients_reach_every_parameter(model: ActionValueNetwork) -> None:
    """Let training change every weight; a part that is never used would keep its random ones."""
    scores = model(*_inputs(random_network(60)))
    torch.autograd.backward(scores.square().sum())

    unused = [
        name for name, parameter in model.named_parameters() if parameter.grad is None or not parameter.grad.any()
    ]
    assert not unused


@pytest.mark.parametrize("edge_type", [edge_type for edge_type, names in EDGE_FEATURES.items() if names])
def test_the_features_of_an_only_edge_matter(model: ActionValueNetwork, edge_type: EdgeType) -> None:
    """Pass on what an edge is like, and not just compare it with the other edges of the node."""
    graph, actions = _inputs(random_network(12))
    edges = graph[edge_type]
    edges.edge_index, edges.edge_attr = edges.edge_index[:, :1], edges.edge_attr[:1]
    before = model(graph, actions)

    edges.edge_attr = torch.add(edges.edge_attr, 1)

    assert not torch.allclose(model(graph, actions), before, atol=TOLERANCE)


def test_every_type_of_action_can_be_told_apart(model: ActionValueNetwork) -> None:
    """Score two actions that differ in one thing differently: the argument, the rendezvous point or the neighbor."""
    graph, actions = _inputs(random_network(12))
    scores = model(graph, actions).detach()

    for name in ("SetBidirectional", "MoveRendezvousPoint", "SetMofrr", "RemoveRpfOverride", "SetRpfOverride"):
        of_type = scores[actions.type == ACTION_TYPES.index(name)]
        assert abs(float(of_type[0] - of_type[1])) > 0, name


def test_doing_nothing_is_worth_the_value_of_the_state(model: ActionValueNetwork) -> None:
    """Give all actions that do nothing the same score, however many types are scored with them."""
    sample = random_network(12)
    nothing, again, something = model(*_inputs(sample, torch.tensor([0, 0, 1])))

    assert torch.equal(nothing, again)
    assert not torch.equal(nothing, something)


def _different_networks() -> list[ModelInput]:
    """Give states of several networks, with different numbers of routers, streams and actions.

    Returns:
        The states.

    """
    return [_inputs(random_network(routers, seed=routers)) for routers in (12, 40, 13, 25)]


def test_batched_and_single_scores_agree(model: ActionValueNetwork) -> None:
    """Score states of different networks together as each of them alone."""
    states = _different_networks()

    together = model(*ModelInput.joined(states))

    alone = torch.cat([*starmap(model, states)])
    torch.testing.assert_close(together, alone, atol=TOLERANCE, rtol=TOLERANCE)


def test_states_of_a_batch_do_not_influence_each_other(model: ActionValueNetwork) -> None:
    """Give a state the same scores, whatever else is in the batch."""
    first, second, third, _ = _different_networks()

    beside_second = model(*ModelInput.joined([first, second]))[: len(first.actions)]
    beside_third = model(*ModelInput.joined([first, third]))[: len(first.actions)]

    torch.testing.assert_close(beside_second, beside_third, atol=TOLERANCE, rtol=TOLERANCE)


def test_batched_and_single_gradients_agree(model: ActionValueNetwork) -> None:
    """Learn the same from a batch as from its states one after the other, so that a batch can be split."""
    gradients: list[dict[str, Tensor]] = []
    for max_size in (1, 10**9):
        model.zero_grad()
        for batch in batches(_different_networks(), max_size):
            torch.autograd.backward(model(*batch).square().sum())
        gradients.append({name: values.grad for name, values in model.named_parameters() if values.grad is not None})

    split, whole = gradients
    assert whole.keys() == dict(model.named_parameters()).keys()
    for name, gradient in whole.items():
        torch.testing.assert_close(split[name], gradient, atol=TOLERANCE, rtol=1e-3, msg=name)


def test_every_state_of_a_batch_gets_its_best_action(model: ActionValueNetwork) -> None:
    """Choose per state, and give rows of the joined table."""
    states = _different_networks()
    batch = ModelInput.joined(states)

    rows = model.best_rows(*batch)

    assert values(batch.actions.state[rows]) == list(range(len(states)))
    alone = [values(state.actions.index[model.best_rows(*state)])[0] for state in states]
    assert values(batch.actions.index[rows]) == alone


def test_the_first_of_equal_actions_is_chosen(model: ActionValueNetwork) -> None:
    """Choose the same action every time."""
    state = _inputs(random_network(12), torch.tensor([0, 0, 0]))

    assert values(model.best_rows(*ModelInput.joined([state, state]))) == [0, 3]


@pytest.mark.parametrize("unit", [1.0, 0.01])
def test_scores_stand_for_rewards(unit: float) -> None:
    """Convert both ways, and spread the small rewards more if the unit is small."""
    network = ActionValueNetwork(SETTINGS.model_copy(update={"score_unit": unit}))
    rewards = torch.tensor([-300.0, -0.02, 0.0, unit, 0.03, 5.0], dtype=torch.float64)

    scores = network.compress(rewards)

    torch.testing.assert_close(network.expand(scores), rewards)
    assert values(scores)[3] == pytest.approx(math.log(2))


def test_doing_nothing_wins_if_too_little_is_expected(model: ActionValueNetwork) -> None:
    """Decide for every state on its own, in units of the reward."""
    batch = ModelInput.joined(_different_networks())
    best = model.best_rows(*batch)
    idle = model.best_rows(*batch, min_advantage=1e9)
    assert {ACTION_TYPES[number] for number in values(batch.actions.type[idle])} == {"NoOp"}
    assert values(batch.actions.state[idle]) == values(batch.actions.state[best])

    worth = model.expand(model(*batch))
    advantages: list[float] = values(worth[best] - worth[idle])
    between = sum(sorted(advantages)[:2]) / 2
    chosen: list[int] = values(model.best_rows(*batch, min_advantage=between))

    expected = zip(advantages, values(best), values(idle), strict=True)
    assert chosen == [acting if advantage > between else waiting for advantage, acting, waiting in expected]
    assert set(chosen) & set(values(best)) - set(values(idle))


def test_a_state_without_actions_is_refused(model: ActionValueNetwork) -> None:
    """Name the problem, instead of choosing an action of another state."""
    sample = random_network(12)
    batch = ModelInput.joined([_inputs(sample), _inputs(sample, torch.tensor([], dtype=torch.int64))])

    with pytest.raises(ValueError, match="no action to choose from"):
        model.best_rows(*batch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_gpu_gives_the_scores_of_the_cpu(model: ActionValueNetwork) -> None:
    """Move a network and a batch to the GPU, and choose the same actions there."""
    device = choose_device("cuda")
    batch = ModelInput.joined(_different_networks())
    scores, rows = model(*batch), model.best_rows(*batch)

    model.to(device)
    moved = batch.to(device)

    assert moved.graph.global_x.device.type == moved.actions.index.device.type == "cuda"
    assert batch.graph.global_x.device.type == "cpu"
    torch.testing.assert_close(model(*moved).cpu(), scores, atol=TOLERANCE, rtol=TOLERANCE)
    assert torch.equal(model.best_rows(*moved).cpu(), rows)
