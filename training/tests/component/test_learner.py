# Copyright (c) 2026 Jaroslav Tóth
"""Learn from episodes of the real simulator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from mnetcast_training.model import ActionValueNetwork
from mnetcast_training.rl import DqnLearner, ReplayBuffer, baseline_policies
from mnetcast_training.settings import load_settings
from mnetcast_training.simulator.session import SimulatorSessions
from mnetcast_training.store import EpisodeRecorder, open_store
from tests.component.requests import small_request

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from pydantic import JsonValue

    from mnetcast_training.simulator.client import SimulatorClient

pytestmark = pytest.mark.component

STEPS = 5


@pytest.fixture
def one_thread() -> Iterator[None]:
    """Calculate in one thread, because sharing out such a small network takes longer than calculating it.

    Yields:
        Nothing.

    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.usefixtures("one_thread")
def test_the_loss_falls_on_collected_episodes(client: SimulatorClient, tmp_path: Path) -> None:
    """Record, store, draw samples and update, all with the default settings except for the speed of learning."""
    settings = load_settings()
    learning = settings.learning.model_copy(update={"learning_rate": 0.003})
    store = open_store(tmp_path / "data")
    buffer = ReplayBuffer(store, learning, settings.reward)
    weights: dict[str, JsonValue] = settings.reward.model_dump()
    request = small_request().model_copy(update={"settings": {"environment": {"rewardWeights": weights}}})
    with SimulatorSessions(client, tmp_path / "runs") as sessions, sessions.open(request) as session:
        scenario_id = store.add_scenario(request, session)
        for policy in baseline_policies(1, greedy_tries=2):
            session.reset()
            recorder = EpisodeRecorder(session)
            for _ in range(STEPS):
                recorder.step(policy.choose(session, recorder.observation, recorder.mask))
            episode = recorder.episode(policy=policy.name, seed=1, truncated=True)
            buffer.add(scenario_id, store.add_episode(scenario_id, episode))
    torch.default_generator.manual_seed(1)
    learner = DqnLearner(ActionValueNetwork(settings.model), learning)
    samples = buffer.sample(8, np.random.default_rng(1))

    losses = [learner.update(samples).loss for _ in range(30)]

    assert losses[-1] < losses[0] / 2
