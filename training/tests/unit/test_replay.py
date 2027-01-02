# Copyright (c) 2026 Jaroslav Tóth
"""Tests of the samples drawn from stored episodes."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise, starmap

import numpy as np
import pytest

from mnetcast_training.rl import Experience, ReplayBuffer, improvement
from mnetcast_training.rl.reward import improvements
from mnetcast_training.settings import LearningSettings, RewardSettings, load_settings
from mnetcast_training.store import EpisodeRecorder
from tests.tensors import assert_same_graph, values
from tests.unit.fake_session import WEIGHTS, FakeSession
from tests.unit.memory_store import EQUAL_WEIGHTS, MemoryStore, random_episode
from tests.unit.random_network import random_network

ACTIONS = (3, 1, 4, 5)
EARNED = (1.0, 2.0, 4.0, 8.0)


def _settings(*, capacity: int = 1000, steps: int = 2) -> LearningSettings:
    changes = {"replay_capacity": capacity, "discount": 0.5, "return_steps": steps}
    return load_settings().learning.model_copy(update=changes)


def _by_action(buffer: ReplayBuffer, count: int = 200) -> dict[int, Experience]:
    """Draw until every step was drawn; each step here has another action.

    Returns:
        A sample per action.

    """
    return {values(sample.before.actions.index)[0]: sample for sample in buffer.sample(count, np.random.default_rng(1))}


@pytest.mark.parametrize("truncated", [True, False])
def test_the_rewards_of_the_next_steps_are_added_up(*, truncated: bool) -> None:
    """Discount by half per step: each gain is an own reward plus half of the next one."""
    store, sample = MemoryStore(), random_network(12)
    buffer = ReplayBuffer(store, _settings(), EQUAL_WEIGHTS)
    for ids in store.put(sample, random_episode(sample, ACTIONS, EARNED, truncated=truncated)):
        buffer.add(*ids)

    drawn = _by_action(buffer)

    assert {action: drawn[action].gain for action in ACTIONS} == pytest.approx({
        3: 1 + 0.5 * 2,
        1: 2 + 0.5 * 4,
        4: 4 + 0.5 * 8,
        5: 8,
    })
    # The last state counts only if the episode could have gone on; one step before it is only one step away.
    at_the_end = {4: 0.25, 5: 0.5} if truncated else {4: 0, 5: 0}
    assert {action: drawn[action].discount for action in ACTIONS} == {3: 0.25, 1: 0.25} | at_the_end
    # The penalty starts at 100 and falls by what is earned; the later state is two steps on, or the last one.
    assert {action: drawn[action].limit for action in ACTIONS} == pytest.approx({3: 97, 1: 93, 4: 85, 5: 85})


def test_a_sample_has_the_states_of_its_step() -> None:
    """Pair the state before the action with the one after the added steps."""
    store, sample = MemoryStore(), random_network(12)
    episode = random_episode(sample, ACTIONS, EARNED)
    buffer = ReplayBuffer(store, _settings(), EQUAL_WEIGHTS)
    buffer.add(*store.put(sample, episode)[0])

    drawn = _by_action(buffer)

    for action, before, after in ((3, 0, 2), (1, 1, 3), (4, 2, 4), (5, 3, 4)):
        experience = drawn[action]
        assert values(experience.before.graph["stream"].x[:, 0]) == episode.streams.values[before][:, 0].tolist()
        assert values(experience.after.graph["stream"].x[:, 0]) == episode.streams.values[after][:, 0].tolist()
        assert len(experience.before.actions) == 1
        assert len(experience.after.actions) == len(sample.network.action_type)


def test_every_network_counts_the_same() -> None:
    """Draw a network with one step as often as one with nine."""
    store, small, large = MemoryStore(), random_network(12), random_network(20)
    buffer = ReplayBuffer(store, _settings(), EQUAL_WEIGHTS)
    ids = store.put(small, random_episode(small, [0], [0]))
    ids += store.put(large, *(random_episode(large, [0, 1, 2], [0, 0, 0]) for _ in range(3)))
    for pair in ids:
        buffer.add(*pair)

    drawn = buffer.sample(1000, np.random.default_rng(1))

    routers = Counter(len(sample.before.graph["router"].x) for sample in drawn)
    assert routers[12] == pytest.approx(500, abs=60)
    actions = Counter(values(sample.before.actions.index)[0] for sample in drawn)
    # Only the large network has the actions 1 and 2, each in a third of its steps.
    assert [actions[action] for action in (1, 2)] == pytest.approx([routers[20] / 3] * 2, abs=50)


def test_the_oldest_episodes_are_dropped() -> None:
    """Keep to the capacity, and forget a network with its last episode."""
    store, first, second = MemoryStore(), random_network(12), random_network(20)
    buffer = ReplayBuffer(store, _settings(capacity=5), EQUAL_WEIGHTS)
    ids = store.put(first, random_episode(first, [0, 1], [0, 0]))
    ids += store.put(second, random_episode(second, [0, 1, 2], [0, 0, 0]), random_episode(second, [3], [0]))
    buffer.add(*ids[0])
    buffer.add(*ids[1])
    assert (len(buffer), buffer.episodes) == (5, tuple(ids[:2]))

    buffer.add(*ids[2])

    assert (len(buffer), buffer.episodes) == (4, tuple(ids[1:]))
    assert {len(sample.before.graph["router"].x) for sample in buffer.sample(50, np.random.default_rng(1))} == {20}


def test_an_episode_above_the_capacity_is_kept() -> None:
    """Always have something to learn from."""
    store, sample = MemoryStore(), random_network(12)
    buffer = ReplayBuffer(store, _settings(capacity=1), EQUAL_WEIGHTS)

    buffer.add(*store.put(sample, random_episode(sample, ACTIONS, EARNED))[0])

    assert len(buffer) == len(ACTIONS)


def test_the_same_seed_draws_the_same_samples() -> None:
    """Repeat a run."""
    store, sample = MemoryStore(), random_network(12)
    buffer = ReplayBuffer(store, _settings(), EQUAL_WEIGHTS)
    buffer.add(*store.put(sample, random_episode(sample, ACTIONS, EARNED))[0])

    first, again = ([drawn.gain for drawn in buffer.sample(20, np.random.default_rng(3))] for _ in range(2))

    assert first == again
    assert len(set(first)) > 1


def test_misuse_is_reported() -> None:
    """Refuse to draw from nothing, and to count an episode twice."""
    store, sample = MemoryStore(), random_network(12)
    buffer = ReplayBuffer(store, _settings(), EQUAL_WEIGHTS)
    with pytest.raises(ValueError, match="empty"):
        buffer.sample(1, np.random.default_rng(1))

    ids = store.put(sample, random_episode(sample, ACTIONS, EARNED))[0]
    buffer.add(*ids)
    with pytest.raises(ValueError, match="already"):
        buffer.add(*ids)


def test_stored_actions_earn_what_live_ones_do() -> None:
    """Get the same rewards from the stored penalties as from the simulator's answers."""
    session = FakeSession()
    recorder = EpisodeRecorder(session.network_session)
    rewards = [session.reward()]
    rewards.extend(recorder.step(action).reward for action in (2, 1, 4))
    episode = recorder.episode(policy="test", seed=0, truncated=True)

    earned = improvements(episode.rewards, RewardSettings.model_validate(WEIGHTS))

    live = [*starmap(improvement, pairwise(rewards))]
    assert earned.tolist() == pytest.approx(live)


def test_a_restored_buffer_draws_the_same_samples() -> None:
    """Add the remaining episodes again after the first network lost its oldest one."""
    store, first, second = MemoryStore(), random_network(12), random_network(15)
    settings = _settings(capacity=3 * len(ACTIONS))
    a, later_a = store.put(first, *(random_episode(first, ACTIONS, EARNED, seed=seed) for seed in (1, 2)))
    b, later_b = store.put(second, *(random_episode(second, ACTIONS, EARNED, seed=seed) for seed in (3, 4)))
    buffer, restored = (ReplayBuffer(store, settings, EQUAL_WEIGHTS) for _ in range(2))
    for ids in (a, b, later_a, later_b):
        buffer.add(*ids)
    assert buffer.episodes == (b, later_a, later_b)

    for ids in buffer.episodes:
        restored.add(*ids)

    drawn, again = (part.sample(20, np.random.default_rng(1)) for part in (buffer, restored))
    for ours, theirs in zip(drawn, again, strict=True):
        assert_same_graph(ours.before.graph, theirs.before.graph)
