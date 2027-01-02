# Copyright (c) 2026 Jaroslav Tóth
"""Train with the real simulator, stop with Ctrl+C, and go on."""

from __future__ import annotations

import os
import re
import signal
import time
from typing import TYPE_CHECKING

import pytest

from mnetcast_training.run import load_metrics
from mnetcast_training.store import open_store
from tests.component.conftest import training_command

if TYPE_CHECKING:
    from pathlib import Path
    from subprocess import Popen

    from mnetcast_training.simulator.client import SimulatorClient

pytestmark = pytest.mark.component

STEPS = 160
COUNTS = re.compile(r"(\d+) steps, (\d+) episodes, (\d+) updates")
PROGRESS = re.compile(r"step (\d+), episode (\d+), update (\d+)")


@pytest.fixture
def environment(client: SimulatorClient, tmp_path: Path) -> dict[str, str]:
    """Choose a short run on small networks, in directories of its own.

    Returns:
        The variables.

    """
    values = {
        "DEVICE": "cpu",
        "PATHS__DATA": tmp_path / "data",
        "PATHS__RUNS": tmp_path / "runs",
        "SIMULATOR__URL": client.settings.url,
        "SIMULATOR__PARALLEL_SESSIONS": 2,
        "SCENARIOS__MAX_ROUTERS": 40,
        "MODEL__HIDDEN_SIZE": 16,
        "LEARNING__BATCH_SIZE": 4,
        "EVALUATION__NETWORKS": 2,
        "EVALUATION__STEPS_PER_EPISODE": 3,
        "EVALUATION__EVERY_STEPS": STEPS // 2,
        "RUN__STEPS": STEPS,
        "RUN__STEPS_PER_EPISODE": 5,
        "RUN__WARMUP_STEPS": 10,
        "RUN__CPU_THREADS": 1,
        "RUN__REPEATED_SIGNAL_SECONDS": 0.5,
    }
    return {f"MNETCAST_TRAINING_{name}": str(value) for name, value in values.items()}


def test_a_run_goes_on_after_ctrl_c(client: SimulatorClient, tmp_path: Path, environment: dict[str, str]) -> None:
    """Continue the counters, keep every action that was carried out, and leave no session behind."""
    with training_command("train", environment=environment) as process:
        _wait_for_updates(process)
        os.killpg(process.pid, signal.SIGINT)
        output = _rest(process)
    assert process.returncode == 0, output
    assert "suspended" in output
    assert client.sessions() == ()
    steps, episodes, updates = _numbers(COUNTS, output)
    assert _stored(tmp_path) == (steps, episodes)
    assert 0 < updates < steps < STEPS

    # The run keeps its settings: another length changes nothing.
    changed = environment | {"MNETCAST_TRAINING_RUN__STEPS": "1"}
    with training_command("resume", environment=changed) as process:
        output = _rest(process)
    assert process.returncode == 0, output
    assert "keeps its own values of: run.steps" in output
    assert "device:    cpu" in output
    assert "waiting for the simulator" in output
    first = _numbers(PROGRESS, output)
    assert first[0] > steps
    assert first[1] == episodes + 1
    assert first[2] >= updates
    total = _numbers(COUNTS, output)
    assert "finished" in output
    assert total[0] >= STEPS
    assert _stored(tmp_path) == total[:2]
    _check_metrics(tmp_path, total)
    assert client.sessions() == ()
    assert output.count("Evaluation at step") >= 1
    assert "Best model" in output
    evaluations = load_metrics(tmp_path / "runs", None).evaluations
    assert [evaluation.steps // (STEPS // 2) for evaluation in evaluations] == [1, 2]
    assert len(list(tmp_path.glob("runs/*/best.pt"))) == 1

    with training_command("resume", environment=environment) as process:
        output = _rest(process)
    assert process.returncode == 1
    assert "is finished" in output


def test_a_second_ctrl_c_stops_at_once(client: SimulatorClient, tmp_path: Path, environment: dict[str, str]) -> None:
    """Go on from the last checkpoint, after deleting the sessions that were left."""
    impatient = environment | {"MNETCAST_TRAINING_RUN__REPEATED_SIGNAL_SECONDS": "0"}
    with training_command("train", environment=impatient) as process:
        _wait_for_updates(process)
        os.killpg(process.pid, signal.SIGINT)
        time.sleep(0.005)  # Signals that arrive together would be one.
        os.killpg(process.pid, signal.SIGINT)
        output = _rest(process)
    assert process.returncode != 0
    assert "suspended" not in output

    with training_command("resume", environment=environment) as process:
        output = _rest(process)
    assert process.returncode == 0, output
    total = _numbers(COUNTS, output)
    assert total[0] >= STEPS
    assert client.sessions() == ()
    _check_metrics(tmp_path, total)


def test_a_run_is_compared_on_the_same_networks_every_time(
    client: SimulatorClient, tmp_path: Path, environment: dict[str, str]
) -> None:
    """Get the same results again, and keep the validation networks out of the training data."""
    changed = environment | {"MNETCAST_TRAINING_RUN__STEPS": "40", "MNETCAST_TRAINING_EVALUATION__NETWORKS": "3"}
    with training_command("train", environment=changed) as process:
        output = _rest(process)
    assert process.returncode == 0, output
    stored = _stored(tmp_path)

    for options in ((), (), ("--best",)):
        with training_command("evaluate", *options, environment=changed) as process:
            output = _rest(process)
        assert process.returncode == 0, output

    own, first, second, best = load_metrics(tmp_path / "runs", None).evaluations
    assert best.networks == own.networks  # The run evaluated itself once, so that was the best.
    assert [network.seed for network in first.networks] == [0, 1, 2]
    assert first.networks == second.networks
    for network in first.networks:
        assert network.improvements["noop"] == pytest.approx(0, abs=1e-9)
        assert network.improvements["greedy"] >= 0
    assert first.steps >= int(changed["MNETCAST_TRAINING_RUN__STEPS"])
    assert _stored(tmp_path) == stored
    assert client.sessions() == ()


def _check_metrics(path: Path, total: tuple[int, ...]) -> None:
    """Expect every episode once, in order, whatever interrupted the run."""
    episodes = load_metrics(path / "runs", None).episodes
    assert [episode.episodes for episode in episodes] == list(range(1, total[1] + 1))
    assert sum(episode.length for episode in episodes) == episodes[-1].steps == total[0]
    assert any(episode.loss is not None for episode in episodes)


def _wait_for_updates(process: Popen[str]) -> None:
    assert process.stdout is not None
    printed: list[str] = []
    for line in process.stdout:
        printed.append(line)
        progress = PROGRESS.search(line)
        if progress and int(progress[3]):
            return
    pytest.fail("".join(printed))


def _rest(process: Popen[str]) -> str:
    assert process.stdout is not None
    return process.stdout.read()


def _numbers(pattern: re.Pattern[str], output: str) -> tuple[int, ...]:
    found = pattern.search(output)
    assert found, output
    return tuple(map(int, found.groups()))


def _stored(path: Path) -> tuple[int, int]:
    """Count what is in the data store.

    Returns:
        The actions and the episodes.

    """
    store = open_store(path / "data")
    lengths = [
        store.episode(scenario_id, episode_id).info.length
        for scenario_id in store.scenario_ids
        for episode_id in store.episode_ids(scenario_id)
    ]
    return sum(lengths), len(lengths)
