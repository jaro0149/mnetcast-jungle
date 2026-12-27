# Copyright (c) 2026 Jaroslav Tóth
"""Store episodes of the real simulator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from mnetcast_training.settings import RewardSettings, load_settings
from mnetcast_training.simulator.session import SimulatorSessions
from mnetcast_training.store.episode import REWARD_TERMS, EpisodeRecorder
from mnetcast_training.store.store import DataStore
from tests.component.requests import small_request

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

    from mnetcast_training.simulator.client import SimulatorClient

pytestmark = pytest.mark.component

STEPS = 4


def test_same_actions_with_other_weights_store_the_same(client: SimulatorClient, tmp_path: Path) -> None:
    """Fill one scenario with two equal episodes, although their rewards were weighed differently."""
    store = DataStore(tmp_path / "data")
    defaults: dict[str, float] = load_settings().reward.model_dump()
    with SimulatorSessions(client, tmp_path / "runs") as sessions:
        for factor in (1.0, 3.0):
            weights = RewardSettings(**{term: factor * weight for term, weight in defaults.items()}).model_dump()
            environment: dict[str, JsonValue] = {"actionSpace": {"rpfOverrides": False}, "rewardWeights": weights}
            request = small_request().model_copy(update={"settings": {"environment": environment}})
            with sessions.open(request) as session:
                scenario_id = store.add_scenario(request, session)
                recorder = EpisodeRecorder(session)
                link_ends = recorder.observation.link_ends
                for step in range(STEPS):
                    allowed = np.flatnonzero(recorder.mask.mask)
                    recorder.step(int(allowed[(step + 1) * len(allowed) // (STEPS + 1)]))
                store.add_episode(scenario_id, recorder.episode(policy="test", seed=0, truncated=True))

    assert store.scenario_ids == (scenario_id,)
    first, second = (store.episode(scenario_id, episode_id) for episode_id in store.episode_ids(scenario_id))
    network = store.scenario(scenario_id).network
    assert tuple(network.link_ends.ravel().tolist()) == link_ends
    assert first.info.length == STEPS
    np.testing.assert_allclose(first.rewards.values, second.rewards.values, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(first.routers.values, second.routers.values, rtol=1e-6)
    # At weight 1, these terms are figures that the simulator also reports by themselves.
    bandwidth = first.metrics.select(["multicast_link_bandwidth_bps"])[:, 0]
    np.testing.assert_allclose(first.rewards.values[:, REWARD_TERMS.index("efficiency")], bandwidth / 1e9, rtol=1e-6)
    loss = first.metrics.select(["viewer_loss_rate"])[:, 0]
    np.testing.assert_allclose(first.rewards.values[:, REWARD_TERMS.index("loss")], loss, rtol=1e-6, atol=1e-12)
