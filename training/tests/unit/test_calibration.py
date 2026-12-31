# Copyright (c) 2026 Jaroslav Tóth
"""Tests for deriving reward weights from many networks."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

import mnetcast_training.preparation.calibration as calibration_module
from mnetcast_training.preparation.calibration import (
    TERMS,
    CalibrationError,
    Measurement,
    SizeGroup,
    calibrate_rewards,
    derive_weights,
    pooled_change,
    size_groups,
)
from mnetcast_training.settings import load_settings

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from mnetcast_training.settings import Settings
    from mnetcast_training.simulator import CalibrateRequest

SIZES = (20, 300, 21, 22, 301, 23, 302, 24)


def _measurement(transitions: int = 1, **change: float) -> Measurement:
    return Measurement(0, 20, dict.fromkeys(TERMS, 0.1) | change, transitions)


@dataclass(frozen=True)
class _Session:
    seed: int

    @property
    def info(self) -> SimpleNamespace:
        return SimpleNamespace(routers=SIZES[self.seed])

    def calibrate(self, request: CalibrateRequest) -> SimpleNamespace:
        assert request.seed == self.seed
        time.sleep(0.02 if self.seed == 0 else 0)  # The first network is the last to be ready.
        return SimpleNamespace(change={term.upper(): 0.1 for term in TERMS}, transitions=5)


class _Sampler:
    def __init__(self, *_: object) -> None:
        pass

    @staticmethod
    @contextmanager
    def open(seed: int) -> Generator[SimpleNamespace]:
        yield SimpleNamespace(session=_Session(seed))


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Settings:
    """Replace the sampled networks by those of `SIZES`.

    Returns:
        Settings for two size groups with two networks each.

    """
    monkeypatch.setattr(calibration_module, "ScenarioSampler", _Sampler)
    defaults = load_settings()
    calibration = defaults.calibration.model_copy(
        update={"networks_per_group": 2, "group_boundaries": (256,), "max_networks": len(SIZES)}
    )
    paths = defaults.paths.model_copy(update={"runs": tmp_path})
    return defaults.model_copy(update={"calibration": calibration, "paths": paths})


def test_groups_split_the_accepted_sizes() -> None:
    """Ignore boundaries outside the accepted sizes, so that no group stays empty."""
    assert size_groups((8, 32, 64, 128), 12, 64) == (SizeGroup(12, 31), SizeGroup(32, 63), SizeGroup(64, 64))
    assert size_groups((), 12, 500) == (SizeGroup(12, 500),)


def test_pooling_counts_networks_without_a_change() -> None:
    """Weigh each network by its actions: sqrt((1 * 4^2 + 3 * 0^2) / 4) = 2."""
    networks = (_measurement(1, loss=4.0), _measurement(3, loss=0.0))

    assert pooled_change(networks, "loss") == pytest.approx(2.0)


def test_weights_are_shares_of_the_change_and_delay_follows_loss() -> None:
    """Do not let the measured delay set its weight, and keep the weight of what did not change."""
    defaults = load_settings()
    current = defaults.reward.model_copy(update={"headroom": 7.0, "switchover": 3.0})
    measurements = [_measurement(loss=0.001, delay=1e-9, efficiency=0.3, headroom=1e-9)]

    weights, uncalibrated = derive_weights(measurements, defaults.calibration, current)

    shares = defaults.calibration.shares
    assert weights.loss == pytest.approx(shares.loss / 0.001)
    assert weights.delay == pytest.approx(weights.loss * shares.delay / shares.loss)
    assert weights.efficiency == pytest.approx(shares.efficiency / 0.3, rel=0.005)
    assert (weights.headroom, weights.switchover) == (current.headroom, current.switchover)
    assert uncalibrated == ("headroom", "switchover")


def test_default_delay_weight_follows_the_default_loss_weight() -> None:
    """Notice when one of the two committed weights is changed without the other."""
    defaults = load_settings()
    shares = defaults.calibration.shares

    assert defaults.reward.delay == pytest.approx(defaults.reward.loss * shares.delay / shares.loss, rel=0.005)


def test_same_networks_whichever_is_ready_first(settings: Settings) -> None:
    """Take the first seeds of each size group, although later ones are measured sooner."""
    reported: list[Measurement] = []

    result = calibrate_rewards(settings, reported.append)

    assert [measured.seed for measured in result.measurements] == [0, 1, 2, 4]
    assert tuple(reported) == result.measurements
    assert result.groups == (SizeGroup(12, 255), SizeGroup(256, 500))


def test_unfilled_group_is_named(settings: Settings) -> None:
    """Stop at the limit instead of sampling for ever."""
    calibration = settings.calibration.model_copy(update={"max_networks": 3})

    with pytest.raises(CalibrationError, match="256-500"):
        calibrate_rewards(settings.model_copy(update={"calibration": calibration}))
