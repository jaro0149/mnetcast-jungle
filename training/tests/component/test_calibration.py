# Copyright (c) 2026 Jaroslav Tóth
"""Derive reward weights with the real simulator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mnetcast_training.calibration import calibrate_rewards
from mnetcast_training.settings import load_settings

if TYPE_CHECKING:
    from pathlib import Path

    from mnetcast_training.simulator.client import SimulatorClient

pytestmark = pytest.mark.component


def test_calibration_measures_every_group_and_leaves_no_session(client: SimulatorClient, tmp_path: Path) -> None:
    """Calibrate two small size groups."""
    defaults = load_settings()
    settings = defaults.model_copy(
        update={
            "simulator": client.settings,
            "paths": defaults.paths.model_copy(update={"runs": tmp_path / "runs"}),
            "scenarios": defaults.scenarios.model_copy(update={"max_routers": 60}),
            "calibration": defaults.calibration.model_copy(update={"networks_per_group": 2, "walks": 1}),
        }
    )

    result = calibrate_rewards(settings)

    for group in result.groups:
        measured = [network for network in result.measurements if network.routers in group]
        assert len(measured) == settings.calibration.networks_per_group
    assert {"efficiency", "reconfiguration"}.isdisjoint(result.uncalibrated)
    assert result.weights.efficiency > 0
    assert not client.sessions()
