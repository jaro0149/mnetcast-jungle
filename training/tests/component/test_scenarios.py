# Copyright (c) 2026 Jaroslav Tóth
"""Exercise the scenario sampler against the real simulator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mnetcast_training.settings import load_settings
from mnetcast_training.simulator.scenarios import ScenarioCatalogue, ScenarioSampler, ScenarioSplit
from mnetcast_training.simulator.session import SimulatorSessions
from tests.scenario_groups import size_group

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from pathlib import Path

    from mnetcast_training.simulator.client import SimulatorClient

pytestmark = pytest.mark.component


def test_scenarios_cover_the_range_with_background_and_repeatability(
    start_simulator: Callable[[str], AbstractContextManager[SimulatorClient]], tmp_path: Path
) -> None:
    """Measure all size groups, verify background load, and repeat one seed in a fresh catalogue."""
    settings = load_settings().scenarios
    groups: set[str] = set()
    expected_groups = {"12-31", "32-63", "64-127", "128-255", "256+"}
    with start_simulator("2g") as client, SimulatorSessions(client, tmp_path / "runs") as sessions:
        sampler = ScenarioSampler(settings, sessions, ScenarioCatalogue(tmp_path / "catalogue.jsonl"))
        for seed in (6, 2, 3, 13, 19, 8, 0, 7, 21, 26):
            with sampler.open(seed, ScenarioSplit.VALIDATION) as sampled:
                assert sampled.entry.actual_routers is not None
                assert settings.min_routers <= sampled.entry.actual_routers <= settings.max_routers
                groups.add(size_group(sampled.session.info.routers))
                links = sampled.session.observe().links
                total = links.names.index("utilization")
                multicast = links.names.index("multicast_utilization")
                assert any(
                    links.values[row * links.columns + total] > links.values[row * links.columns + multicast]
                    for row in range(links.rows)
                )
            if groups == expected_groups:
                break

        assert groups == expected_groups
        first = ScenarioSampler(settings, sessions, ScenarioCatalogue(tmp_path / "first.jsonl"))
        second = ScenarioSampler(settings, sessions, ScenarioCatalogue(tmp_path / "second.jsonl"))
        with first.open(42) as sampled:
            entry = sampled.entry
            observation = sampled.session.observe()
        with second.open(42) as repeated:
            assert repeated.entry == entry
            assert repeated.session.observe() == observation
