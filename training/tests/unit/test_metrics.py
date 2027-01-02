# Copyright (c) 2026 Jaroslav Tóth
"""Tests of the numbers that a run writes down, and of drawing them."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from mnetcast_training.plot import main
from mnetcast_training.rl import UpdateResult
from mnetcast_training.run import EpisodeReport, EvaluatedNetwork, Evaluation, RunError, Speed, load_metrics
from mnetcast_training.run.metrics import MetricsLog, read_metrics

if TYPE_CHECKING:
    from pathlib import Path

_PNG = b"\x89PNG"
_LEARNED = UpdateResult(loss=0.5, mean_score=1.5, mean_target=1.25, gradient_norm=2.0)


def _image_height(path: Path) -> int:
    """Read the height from the header of a PNG.

    Returns:
        The pixels.

    """
    return int.from_bytes(path.read_bytes()[20:24], "big")


def _report(episode: int, learned: UpdateResult | None = None) -> EpisodeReport:
    return EpisodeReport(
        steps=20 * episode,
        episodes=episode,
        updates=3,
        routers=10 + 30 * episode,
        length=20,
        reward=-2.5,
        improvement=1.5,
        actions={"NoOp": 15, "SetMofrr": 5},
        exploration_rate=0.9,
        latest=None,
        learned=learned,
        speed=Speed(10.0, 2.5, 0.25),
        seconds_to_checkpoint=90,
    )


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Make a run with a checkpoint the one that the command finds.

    Returns:
        Its directory.

    """
    monkeypatch.setenv("MNETCAST_TRAINING_PATHS__RUNS", str(tmp_path))
    checkpoints = tmp_path / "today" / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "step-1.pt").touch()
    return tmp_path / "today"


def test_every_episode_is_written_at_once(tmp_path: Path) -> None:
    """Read what was added while the log goes on."""
    path = tmp_path / "metrics.jsonl"
    log = MetricsLog(path, 0)
    assert read_metrics(path) == ()

    log.add(_report(1))
    log.add(_report(2, _LEARNED))

    first, second = read_metrics(path)
    assert (first.steps, first.episodes, first.actions) == (20, 1, {"NoOp": 15, "SetMofrr": 5})
    assert first.loss is None
    assert (second.loss, second.mean_score, second.mean_target, second.gradient_norm) == _LEARNED
    assert (second.steps_per_second, second.updates_per_second, second.waiting_share) == (10.0, 2.5, 0.25)
    assert first.time <= second.time


def test_a_resumed_run_drops_what_came_after_its_checkpoint(tmp_path: Path) -> None:
    """Do not count episodes twice after a crash, which can also cut the last line off."""
    path = tmp_path / "metrics.jsonl"
    log = MetricsLog(path, 0)
    for episode in (1, 2, 3):
        log.add(_report(episode))
    with path.open("a", encoding="utf-8") as file:
        file.write('{"steps": 8')
    assert [metrics.episodes for metrics in read_metrics(path)] == [1, 2, 3]

    MetricsLog(path, 1).add(_report(2, _LEARNED))

    assert [(metrics.episodes, metrics.loss) for metrics in read_metrics(path)] == [(1, None), (2, 0.5)]


@pytest.mark.parametrize("episodes", [1, 7, 200])
def test_plot_draws_a_run_of_any_length(run: Path, capsys: pytest.CaptureFixture[str], episodes: int) -> None:
    """Print where the image is; also before the first update, and when it replaces an older image."""
    log = MetricsLog(run / "metrics.jsonl", 0)
    for episode in range(1, episodes + 1):
        log.add(_report(episode, _LEARNED if episode > 1 else None))

    main([])
    main(["today"])

    path = run / "plots" / "metrics.png"
    assert capsys.readouterr().out == f"{path}\n" * 2
    assert path.read_bytes().startswith(_PNG)
    assert list(path.parent.iterdir()) == [path]


def test_plot_adds_the_latest_evaluation(run: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Draw more panels when the run was compared with the baselines."""
    MetricsLog(run / "metrics.jsonl", 0).add(_report(1))
    main([])
    path = run / "plots" / "metrics.png"
    without = _image_height(path)
    networks = tuple(
        EvaluatedNetwork(
            seed=seed, routers=20 * seed, improvements={"noop": 0, "random": -1, "greedy": 2, "model": seed}
        )
        for seed in (1, 2, 3)
    )
    evaluation = Evaluation(time=datetime.now(tz=UTC), run="today", steps=20, updates=3, networks=networks)
    (run / "evaluations.jsonl").write_text(f"{evaluation.model_dump_json()}\n" * 2, encoding="utf-8")

    main([])

    assert _image_height(path) > without
    assert capsys.readouterr().out == f"{path}\n" * 2


def test_plot_tells_what_is_missing(run: Path) -> None:
    """Exit without a traceback if there is no such run, or nothing to draw yet."""
    with pytest.raises(SystemExit, match="Run today has no metrics yet"):
        main([])
    with pytest.raises(SystemExit, match="no run tomorrow"):
        main(["tomorrow"])
    assert not (run / "plots").exists()


def test_a_broken_file_is_named(run: Path) -> None:
    """Say which run it belongs to."""
    (run / "metrics.jsonl").write_text("{}\n", encoding="utf-8")

    with pytest.raises(RunError, match="metrics of run today cannot be read"):
        load_metrics(run.parent, None)
