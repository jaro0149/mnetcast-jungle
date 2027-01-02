# Copyright (c) 2026 Jaroslav Tóth
"""Tests for the training package entry point."""

from __future__ import annotations

import re
import tomllib
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from mnetcast_training.cli import main
from mnetcast_training.preparation import CalibratedRewards, CalibrationError, CollectedNetwork, Measurement, SizeGroup
from mnetcast_training.rl import UpdateResult
from mnetcast_training.run import (
    BestModel,
    EpisodeReport,
    EvaluatedNetwork,
    Evaluation,
    RunEvaluation,
    RunOutcome,
    RunStart,
    Speed,
)
from mnetcast_training.settings import RewardShareSettings, load_settings
from mnetcast_training.simulator.errors import SimulatorError, SimulatorUnavailableError
from mnetcast_training.utils.device import DeviceError
from tests.unit.fake_simulator import FakeSimulator

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mnetcast_training.settings import Settings
    from mnetcast_training.simulator.client import SimulatorClient

_USAGE_ERROR = 2
_ESCAPE_SEQUENCE = re.compile(r"\x1b\[[?\d;]*[A-Za-z]")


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


def _start(path: Path) -> RunStart:
    return RunStart("today", load_settings(), "cpu", path / "train.log", resumed=False, steps=0)


def _episode(latest: UpdateResult | None) -> EpisodeReport:
    return EpisodeReport(
        steps=20,
        episodes=1,
        updates=3,
        routers=34,
        length=20,
        reward=-2.5,
        improvement=1.5,
        actions={"NoOp": 20},
        exploration_rate=0.9,
        latest=latest,
        learned=latest,
        speed=Speed(10.0, 2.5, 0.25),
        seconds_to_checkpoint=90,
    )


@pytest.mark.parametrize("terminal", [False, True])
def test_train_shows_the_run_and_how_to_resume(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, *, terminal: bool
) -> None:
    """Print a line per episode and the command that continues the run; the speed is in the line or in the bar."""
    for variable, value in (("TTY_COMPATIBLE", str(int(terminal))), ("NO_COLOR", "1"), ("COLUMNS", "200")):
        monkeypatch.setenv(variable, value)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("FORCE_COLOR", raising=False)

    best = BestModel(tmp_path / "best.pt", 10, 0.4)
    networks = tuple(
        EvaluatedNetwork(seed=seed, routers=20, improvements={"noop": 0, "random": -1, "greedy": 2, "model": earned})
        for seed, earned in enumerate((-8.0, 0.25, 1.0))
    )
    evaluation = Evaluation(time=datetime.now(tz=UTC), run="today", steps=20, updates=3, networks=networks)

    def start(
        _: Settings,
        *,
        begin: Callable[[RunStart], None],
        report: Callable[[EpisodeReport], None],
        evaluated: Callable[[RunEvaluation], None],
    ) -> RunOutcome:
        begin(_start(tmp_path))
        report(_episode(None))
        report(_episode(UpdateResult(loss=0.01234, mean_score=0.5, mean_target=0.0, gradient_norm=1.0)))
        evaluated(RunEvaluation(evaluation, best))
        evaluated(RunEvaluation(evaluation, best._replace(steps=20)))
        return RunOutcome("today", finished=False, steps=20, episodes=1, updates=3, best=best)

    monkeypatch.setattr("mnetcast_training.cli.train.start_run", start)

    main(["train"])

    output = capsys.readouterr()
    shown = _ESCAPE_SEQUENCE.sub("", output.err)
    results = (
        "step 20, episode 1, update 3: 34 routers, reward -2.50, improvement +1.50, exploration 0.90, "
        "loss 0.0123, mean score +0.50"
    )
    speed = "10.0 steps/s, 2.5 updates/s, 25% waiting for the simulator, checkpoint in 0:01:30, about 5:33:18 left"
    log = (tmp_path / "train.log").read_text(encoding="utf-8")
    assert f"{results}; {speed}\n" in log
    assert "no update yet" in log
    assert "Run today suspended: 20 steps" in log
    assert (
        "Evaluation at step 20: median improvement +0.25 (random -1.00, greedy +2.00), mean -2.25, worst -8.00, "
        "better than noop on 67%; the best was +0.40 at step 10\n"
    ) in shown
    assert "better than noop on 67%; the best so far\n" in log
    assert f"Best model: {best.path}, after 10 steps, with a median improvement of +0.40" in output.out
    assert "device:    cpu" in shown
    assert results in shown
    assert (f"{results}; {speed}" in shown) is not terminal
    assert (f"20/200000 steps, {speed}" in shown) is terminal
    assert output.out.splitlines()[-1] == "Resume it: uv run training resume today"


@pytest.mark.parametrize("arguments", [["resume"], ["resume", "today"]])
def test_resume_names_ignored_settings_and_failures(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, arguments: list[str]
) -> None:
    """Say that the run keeps its own values, and how to go on after the simulator failed."""

    def resume(
        _: Settings, run: str | None, *, begin: Callable[[RunStart], None], report: object, evaluated: object
    ) -> RunOutcome:
        assert evaluated
        assert run == (arguments[1] if len(arguments) > 1 else None)
        assert report
        begin(_start(tmp_path)._replace(resumed=True, ignored=("model.layers",)))
        message = "gone"
        raise SimulatorUnavailableError(message)

    monkeypatch.setattr("mnetcast_training.cli.train.resume_run", resume)

    with pytest.raises(SystemExit, match=r"(?s)gone.*docker run.*training resume today"):
        main(arguments)

    shown = capsys.readouterr().err
    assert "Run today resumed" in shown
    assert "keeps its own values of: model.layers" in shown
    assert "Training stopped: gone" in (tmp_path / "train.log").read_text(encoding="utf-8")


def test_a_run_that_did_not_begin_cannot_be_resumed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give only the reason if there is nothing to go on with."""

    def start(*_: object, **__: object) -> RunOutcome:
        message = "no GPU"
        raise DeviceError(message)

    monkeypatch.setattr("mnetcast_training.cli.train.start_run", start)

    with pytest.raises(SystemExit) as stopped:
        main(["train"])

    assert stopped.value.code == "Training stopped: no GPU"


@pytest.mark.parametrize("command", ["calibrate", "collect", "train", "resume"])
def test_wrong_settings_are_named_without_a_traceback(monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    """Exit with the name of the setting."""
    monkeypatch.setenv("MNETCAST_TRAINING_RUN__STEPS", "many")

    with pytest.raises(SystemExit, match=r"run\.steps"):
        main([command])


@pytest.mark.parametrize("command", ["calibrate", "collect", "train"])
def test_a_missing_simulator_is_explained(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str) -> None:
    """Say where it was expected and how to start it, and leave no run behind."""
    with FakeSimulator() as server:
        monkeypatch.setenv("MNETCAST_TRAINING_SIMULATOR__URL", server.url)
    _use_directories(monkeypatch, tmp_path)

    with pytest.raises(SystemExit, match=r"(?s)127\.0\.0\.1:\d+.*docker run"):
        main([command])

    assert not list(tmp_path.glob("runs/2*"))


def test_resume_without_a_run_tells_how_to_start_one(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Need no simulator to say so."""
    _use_directories(monkeypatch, tmp_path)

    with pytest.raises(SystemExit, match=r"no run with a checkpoint.*uv run training train"):
        main(["resume"])


def _use_directories(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    monkeypatch.setenv("MNETCAST_TRAINING_PATHS__DATA", str(path / "data"))
    monkeypatch.setenv("MNETCAST_TRAINING_PATHS__RUNS", str(path / "runs"))


def _skip_health_check(monkeypatch: pytest.MonkeyPatch) -> None:
    def skip(_: SimulatorClient) -> None:
        pass

    monkeypatch.setattr("mnetcast_training.simulator.client.SimulatorClient.check_health", skip)


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip("│").split("│")] if line.startswith("│") else []
