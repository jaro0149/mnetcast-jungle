# Copyright (c) 2026 Jaroslav Tóth
"""Tests for the training package entry point."""

from __future__ import annotations

import tomllib
from typing import TYPE_CHECKING

import pytest

from mnetcast_training.cli import main
from mnetcast_training.preparation import CalibratedRewards, CalibrationError, CollectedNetwork, Measurement, SizeGroup
from mnetcast_training.run import EpisodeReport, RunOutcome
from mnetcast_training.settings import RewardShareSettings, load_settings
from mnetcast_training.simulator.errors import SimulatorError, SimulatorUnavailableError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mnetcast_training.settings import Settings
    from mnetcast_training.simulator.client import SimulatorClient

_USAGE_ERROR = 2


def test_a_missing_command_is_an_error_with_help(capsys: pytest.CaptureFixture[str]) -> None:
    """List the commands on stderr, and exit as for other wrong arguments."""
    with pytest.raises(SystemExit) as stopped:
        main([])

    output = capsys.readouterr()
    assert stopped.value.code == _USAGE_ERROR
    assert not output.out
    assert "start a training run" in output.err
    assert output.err.endswith("training: error: a command is required\n")


def test_calibrate_prints_weights_for_the_defaults_file(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Print a section that can be pasted as it is."""
    weights = load_settings().reward
    measured = Measurement(3, 20, dict.fromkeys(RewardShareSettings.model_fields, 0.5), 10)
    result = CalibratedRewards(weights, ("switchover",), (SizeGroup(12, 500),), (measured,))

    def calibrate(*_: object) -> CalibratedRewards:
        return result

    monkeypatch.setattr("mnetcast_training.cli.calibrate.calibrate_rewards", calibrate)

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

    monkeypatch.setattr("mnetcast_training.cli.calibrate.calibrate_rewards", fail)

    with pytest.raises(SystemExit, match=str(error).replace("?", r"\?")):
        main(["calibrate"])


def test_collect_compares_the_policies_by_size(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Average within the size groups, and leave a group without networks empty."""
    _use_directories(monkeypatch, tmp_path)
    _skip_health_check(monkeypatch)
    networks = tuple(
        CollectedNetwork(seed, "id", routers, {"noop": 0.0, "greedy": gain})
        for seed, routers, gain in ((0, 20, 1.0), (1, 25, 2.0), (2, 300, 6.0))
    )

    def collect(*_: object, **__: object) -> tuple[CollectedNetwork, ...]:
        return networks

    monkeypatch.setattr("mnetcast_training.cli.collect.collect_episodes", collect)

    main(["collect"])

    rows = {cells[0]: cells[1:] for line in capsys.readouterr().out.splitlines() if (cells := _cells(line))}
    assert rows["12-31"] == ["2", "+0.00", "+1.50"]
    assert rows["32-63"] == ["0", "-", "-"]
    assert rows["256-500"] == ["1", "+0.00", "+6.00"]
    assert rows["All"] == ["3", "+0.00", "+3.00"]


@pytest.mark.parametrize(
    ("error", "message"), [(SimulatorUnavailableError("not there"), "not there"), (KeyboardInterrupt(), "stopped")]
)
def test_collect_ends_early_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: BaseException, message: str
) -> None:
    """Exit with the reason, and say what happens to the data."""
    _use_directories(monkeypatch, tmp_path)
    _skip_health_check(monkeypatch)

    def fail(*_: object, **__: object) -> None:
        raise error

    monkeypatch.setattr("mnetcast_training.cli.collect.collect_episodes", fail)

    with pytest.raises(SystemExit, match=f"(?s)(?=.*{message}).*complete episodes are kept"):
        main(["collect"])


def test_train_tells_how_to_resume(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Print a line per episode, and the command that continues a suspended run."""
    episode = EpisodeReport(
        steps=20, episodes=1, updates=3, routers=34, length=20, improvement=1.5, exploration_rate=0.9, loss=None
    )

    def start(_: Settings, *, begin: Callable[[str], None], report: Callable[[EpisodeReport], None]) -> RunOutcome:
        begin("today")
        report(episode)
        return RunOutcome("today", finished=False, steps=20, episodes=1, updates=3)

    monkeypatch.setattr("mnetcast_training.cli.train.start_run", start)

    main(["train"])

    output = capsys.readouterr()
    assert "step 20, episode 1, update 3: 34 routers, improvement +1.50, exploration 0.90, loss -" in output.err
    assert output.out.splitlines()[-1] == "Resume it: uv run training resume today"


@pytest.mark.parametrize("arguments", [["resume"], ["resume", "today"]])
def test_resume_names_ignored_settings_and_failures(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], arguments: list[str]
) -> None:
    """Say that the run keeps its own values, and how to go on after the simulator failed."""

    def resume(
        _: Settings, run: str | None, *, begin: Callable[[str, tuple[str, ...]], None], report: object
    ) -> RunOutcome:
        assert run == (arguments[1] if len(arguments) > 1 else None)
        assert report
        begin("today", ("model.layers",))
        message = "gone"
        raise SimulatorUnavailableError(message)

    monkeypatch.setattr("mnetcast_training.cli.train.resume_run", resume)

    with pytest.raises(SystemExit, match=r"(?s)gone.*training resume today"):
        main(arguments)

    assert "keeps its own values of: model.layers" in capsys.readouterr().err


def test_a_run_that_did_not_begin_cannot_be_resumed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give only the reason if there is nothing to go on with."""

    def start(*_: object, **__: object) -> RunOutcome:
        message = "is it running?"
        raise SimulatorUnavailableError(message)

    monkeypatch.setattr("mnetcast_training.cli.train.start_run", start)

    with pytest.raises(SystemExit) as stopped:
        main(["train"])

    assert stopped.value.code == "Training stopped: is it running?"


def _use_directories(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    monkeypatch.setenv("MNETCAST_TRAINING_PATHS__DATA", str(path / "data"))
    monkeypatch.setenv("MNETCAST_TRAINING_PATHS__RUNS", str(path / "runs"))


def _skip_health_check(monkeypatch: pytest.MonkeyPatch) -> None:
    def skip(_: SimulatorClient) -> None:
        pass

    monkeypatch.setattr("mnetcast_training.simulator.client.SimulatorClient.check_health", skip)


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip("│").split("│")] if line.startswith("│") else []
