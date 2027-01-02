# Copyright (c) 2026 Jaroslav Tóth
"""Tests of the updates of the network."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, override

import numpy as np
import pytest
import torch

from mnetcast_training.graph import ActionTable, GraphBuilder, ModelInput
from mnetcast_training.model import ActionValueNetwork
from mnetcast_training.rl import DqnLearner, Experience, ReplayBuffer, UpdateSchedule
from mnetcast_training.rl.learner import expected_scores
from mnetcast_training.settings import LearningSettings, ModelSettings, load_settings
from tests.tensors import values
from tests.unit.memory_store import EQUAL_WEIGHTS, MemoryStore, random_episode
from tests.unit.random_network import random_network

if TYPE_CHECKING:
    from torch import Tensor
    from torch_geometric.data import HeteroData

SETTINGS = ModelSettings(hidden_size=16, layers=1, attention_heads=2, score_unit=1.0)
NO_LIMIT = 10**9

pytestmark = pytest.mark.usefixtures("one_thread")


class _KnownScores(ActionValueNetwork):
    """Gives each action a fixed score, by the simulator's index."""

    def __init__(self, *scores: float) -> None:
        super().__init__(SETTINGS)
        self._scores = torch.tensor(scores, dtype=torch.float32)

    @override
    def forward(self, graph: HeteroData, actions: ActionTable) -> Tensor:
        return self._scores[actions.index]


def _network(seed: int = 1) -> ActionValueNetwork:
    torch.default_generator.manual_seed(seed)
    return ActionValueNetwork(SETTINGS)


def _compressed(value: float) -> float:
    """Calculate the score that stands for an improvement.

    Returns:
        The score.

    """
    return math.copysign(math.log1p(abs(value)), value)


def _expanded(score: float) -> float:
    """Calculate the improvement that a score stands for.

    Returns:
        The improvement.

    """
    return math.copysign(math.expm1(abs(score)), score)


def _learning(**changes: float) -> LearningSettings:
    return load_settings().learning.model_copy(update=changes)


def _experience(
    gain: float, discount: float, allowed: list[int], *, routers: int = 12, limit: float = math.inf
) -> Experience:
    sample = random_network(routers)
    builder = GraphBuilder(sample.network)
    graph = builder.from_observation(sample.observation)
    before = ModelInput(graph, builder.actions_in(graph, torch.tensor([1])))
    after = ModelInput(graph, builder.actions_in(graph, torch.tensor(allowed)))
    return Experience(before, gain, after, discount, limit)


def _samples() -> list[Experience]:
    """Take every step of two episodes that ended, so that their rewards are all there is to learn.

    Returns:
        The samples.

    """
    store = MemoryStore()
    buffer = ReplayBuffer(store, _learning(discount=0.5, return_steps=3), EQUAL_WEIGHTS)
    for routers, first in ((12, 1.0), (15, 2.0)):
        network = random_network(routers)
        episode = random_episode(
            network, [3, 20, 40], [first, -2.0 * first, 3.0 * first], truncated=False, seed=routers
        )
        buffer.add(*store.put(network, episode)[0])
    different = {sample.gain: sample for sample in buffer.sample(100, np.random.default_rng(1))}
    return list(different.values())


@pytest.mark.parametrize("max_batch_elements", [NO_LIMIT, 1])
def test_one_network_chooses_and_the_other_one_rates(max_batch_elements: int) -> None:
    """Calculate double-DQN targets by hand, all at once and in parts."""
    trained = _KnownScores(0, 3, 2, 9)
    target = _KnownScores(*map(_compressed, (1, 5, 8, 7)))
    samples = [
        _experience(1.0, 0.25, [0, 1, 2]),  # the trained one prefers 1, which the target rates 5, though 2 has 8
        _experience(-2.0, 0.5, [0, 2]),  # only 0 and 2 are allowed: 2, rated 8
        _experience(4.0, 0.0, [3]),  # nothing follows
    ]

    scores = expected_scores(trained, target, samples, max_batch_elements)

    assert values(scores) == pytest.approx([_compressed(value) for value in (1 + 0.25 * 5, -2 + 0.5 * 8, 4)])


def test_a_later_state_is_worth_at_most_what_is_left_to_gain() -> None:
    """Ignore the part of an estimate that no action could earn, even if it is too large for a number."""
    network = _KnownScores(_compressed(10), 1000.0, _compressed(-10))
    samples = [_experience(1.0, 0.5, [action], limit=30.0) for action in range(3)]

    scores = expected_scores(network, network, samples, NO_LIMIT)

    assert values(scores) == pytest.approx([_compressed(value) for value in (1 + 0.5 * 10, 1 + 0.5 * 30, 1 - 0.5 * 10)])


def test_the_learner_overfits_a_few_episodes() -> None:
    """Learn the rewards of every step by heart, those that come later included."""
    samples = _samples()
    network = _network()
    learner = DqnLearner(network, _learning(learning_rate=0.005))

    first = learner.update(samples)
    last = [learner.update(samples) for _ in range(150)][-1]

    assert last.loss < first.loss / 1000
    assert last.mean_score == pytest.approx(last.mean_target, abs=0.05)
    with torch.no_grad():
        scores = [_expanded(values(network(*sample.before))[0]) for sample in samples]
    assert scores == pytest.approx([sample.gain for sample in samples], abs=0.1)


def test_later_rewards_reach_earlier_actions_through_the_estimate() -> None:
    """Learn from one step at a time that the first action leads to the reward of a later one."""
    store, network = MemoryStore(), random_network(12)
    settings = _learning(discount=0.5, return_steps=1, learning_rate=0.005, target_rate=0.1)
    episode = random_episode(network, [0, 0], [0.0, 4.0], truncated=False)
    episode.packed_masks[:] = 0
    episode.packed_masks[:, 0] = 128  # only the first action is allowed
    buffer = ReplayBuffer(store, settings, EQUAL_WEIGHTS)
    buffer.add(*store.put(network, episode)[0])
    model = _network()
    learner = DqnLearner(model, settings)
    samples = list({sample.gain: sample for sample in buffer.sample(20, np.random.default_rng(1))}.values())
    assert {sample.gain for sample in samples} == {0, 4}

    for _ in range(200):
        learner.update(samples)

    with torch.no_grad():
        scores = {sample.gain: _expanded(values(model(*sample.before))[0]) for sample in samples}
    assert scores == pytest.approx({0: 2, 4: 4}, abs=0.2)


def test_an_update_in_parts_is_the_same() -> None:
    """Read the samples one by one if memory is short, and learn the same."""
    samples = _samples()
    networks = [_network(), _network()]

    whole, parts = (
        DqnLearner(network, _learning(max_batch_elements=size)).update(samples)
        for network, size in zip(networks, (NO_LIMIT, 1), strict=True)
    )

    assert parts == pytest.approx(whole, rel=1e-3)
    for ours, theirs in zip(*(network.parameters() for network in networks), strict=True):
        torch.testing.assert_close(ours, theirs, atol=1e-4, rtol=1e-3)


def test_the_target_network_follows_slowly() -> None:
    """Rate the later state with weights between the first ones and the current ones."""
    sample = _experience(0.0, 1.0, [1])
    network = _network()
    before = values(network(*sample.after))[0]
    learner = DqnLearner(network, _learning(learning_rate=0.01, target_rate=1e-6))

    learner.update([sample._replace(gain=10.0)])
    unmoved = learner.update([sample]).mean_target
    assert unmoved == pytest.approx(_expanded(before), abs=1e-3)
    assert values(network(*sample.after))[0] != pytest.approx(before, abs=1e-2)

    copying = DqnLearner(network, _learning(learning_rate=0.01, target_rate=1.0))
    copying.update([sample._replace(gain=10.0)])
    current = values(network(*sample.after))[0]
    assert copying.update([sample]).mean_target == pytest.approx(_expanded(current), abs=1e-4)


def test_rare_large_rewards_do_not_take_over() -> None:
    """Compress the target, and let the loss grow linearly above the delta."""
    network = _network()
    score = values(network(*_experience(0, 0, [0]).before))[0]

    result = DqnLearner(network, _learning(huber_delta=1.0)).update([_experience(1000.0, 0.0, [0])])

    assert result.loss == pytest.approx(math.log1p(1000) - score - 0.5, abs=1e-3)
    assert result.gradient_norm > 0


def test_a_broken_reward_does_not_break_the_network() -> None:
    """Stop before a value that is not a number reaches the weights."""
    network = _network()

    with pytest.raises(RuntimeError, match="non-finite"):
        DqnLearner(network, _learning()).update([_experience(float("nan"), 0.0, [0])])

    assert all(bool(parameter.isfinite().all()) for parameter in network.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_gpu_learns_too() -> None:
    """Keep everything of an update on the device of the network."""
    network = _network().to(torch.device("cuda"))
    learner = DqnLearner(network, _learning(learning_rate=0.005))
    samples = _samples()

    first = learner.update(samples)
    last = [learner.update(samples) for _ in range(30)][-1]

    assert last.loss < first.loss / 2


@pytest.mark.parametrize(
    ("ratio", "steps", "updates"),
    [
        (0.25, [1] * 8, [0, 0, 0, 1, 0, 0, 0, 1]),
        (0.25, [3, 3, 3, 3], [0, 1, 1, 1]),
        (2.0, [1, 8], [2, 16]),
        (1.5, [1, 1, 1, 1], [1, 2, 1, 2]),
        (0.1, [1] * 10, [0] * 9 + [1]),
    ],
)
def test_updates_keep_their_ratio_to_the_steps(ratio: float, steps: list[int], updates: list[int]) -> None:
    """Carry fractions over, without rounding them away."""
    schedule = UpdateSchedule(ratio)

    assert [schedule.updates_after(count) for count in steps] == updates
    assert schedule.steps == sum(steps)


def test_a_resumed_schedule_goes_on_where_it_was() -> None:
    """Carry the fraction over a restart too."""
    assert UpdateSchedule(0.25, steps=3).updates_after(1) == 1
