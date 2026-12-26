# Copyright (c) 2026 Jaroslav Tóth
"""Tests for the training package entry point."""

from __future__ import annotations

import tomllib

import pytest

import mnetcast_training.cli as cli_module
from mnetcast_training.calibration import CalibratedRewards, CalibrationError, Measurement, SizeGroup
from mnetcast_training.cli import main
from mnetcast_training.settings import RewardShareSettings, load_settings
from mnetcast_training.simulator.errors import SimulatorError, SimulatorUnavailableError


def test_prints_placeholder_message(capsys: pytest.CaptureFixture[str]) -> None:
    """Ensure the placeholder message is printed."""
    main([])

    assert capsys.readouterr().out == "Hello from training!\n"


def test_calibrate_prints_weights_for_the_defaults_file(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Print a section that can be pasted as it is."""
    weights = load_settings().reward
    measured = Measurement(3, 20, dict.fromkeys(RewardShareSettings.model_fields, 0.5), 10)
    result = CalibratedRewards(weights, ("switchover",), (SizeGroup(12, 500),), (measured,))

    def calibrate(*_: object) -> CalibratedRewards:
        return result

    monkeypatch.setattr(cli_module, "calibrate_rewards", calibrate)

    main(["calibrate"])

    output = capsys.readouterr().out
    section = output[output.index("[reward]\n") : output.index("\nNot calibrated")]
    assert tomllib.loads(section) == {"reward": weights.model_dump()}
    assert "12-500" in output
    assert "reconfiguration" in output[: output.index("[reward]")]
    assert "…" not in output


@pytest.mark.parametrize("error", [SimulatorUnavailableError("is it running?"), CalibrationError("not filled")])
def test_calibrate_reports_failures_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, error: SimulatorError | CalibrationError
) -> None:
    """Exit with the reason."""

    def fail(*_: object) -> None:
        raise error

    monkeypatch.setattr(cli_module, "calibrate_rewards", fail)

    with pytest.raises(SystemExit, match=str(error).replace("?", r"\?")):
        main(["calibrate"])
