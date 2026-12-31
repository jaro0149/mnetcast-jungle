# Copyright (c) 2026 Jaroslav Tóth
"""Fill a data store from the real simulator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mnetcast_training.engine import TrainingEngine
from mnetcast_training.preparation import CollectedNetwork, collect_episodes
from mnetcast_training.settings import load_settings
from mnetcast_training.simulator import next_seed
from mnetcast_training.store import open_store

if TYPE_CHECKING:
    from pathlib import Path

    from mnetcast_training.simulator.client import SimulatorClient

pytestmark = pytest.mark.component

NETWORKS = 2
STEPS = 4


def test_two_runs_add_different_networks(client: SimulatorClient, tmp_path: Path) -> None:
    """Collect twice, and find that doing nothing earns nothing and greedy search never loses."""
    defaults = load_settings()
    settings = defaults.model_copy(
        update={
            "simulator": client.settings,
            "paths": defaults.paths.model_copy(update={"data": tmp_path / "data", "runs": tmp_path / "runs"}),
            "scenarios": defaults.scenarios.model_copy(update={"max_routers": 60}),
            "collection": defaults.collection.model_copy(update={"networks": NETWORKS, "steps_per_episode": STEPS}),
        }
    )
    store = open_store(settings.paths.data)
    collected: list[CollectedNetwork] = []
    for _ in range(2):
        with TrainingEngine(settings) as engine:
            first_seed = next_seed(engine.catalogue.entries)
            collected.extend(collect_episodes(engine.sampler, store, settings, first_seed=first_seed))

    assert [network.seed for network in collected] == [0, 1, 2, 3]
    assert len(store.scenario_ids) == 2 * NETWORKS
    for network in collected:
        assert network.improvements["noop"] == pytest.approx(0, abs=1e-9)
        assert network.improvements["greedy"] >= 0
        for episode_id in store.episode_ids(network.scenario_id):
            assert store.episode(network.scenario_id, episode_id).info.length == STEPS
    assert not client.sessions()
