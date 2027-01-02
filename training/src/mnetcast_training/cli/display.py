# Copyright (c) 2026 Jaroslav Tóth
"""What a training run shows while it works."""

from __future__ import annotations

from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from statistics import fmean
from typing import TYPE_CHECKING, Self, TextIO

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn

from mnetcast_training.run import compare, typical_improvement

if TYPE_CHECKING:
    from types import TracebackType

    from mnetcast_training.run import EpisodeReport, RunEvaluation, RunStart

_BAR_WIDTH = 16


class RunDisplay:
    """Prints a line per episode on stderr, and writes the same to the log of the run.

    In a terminal, the speed is in a bar below the lines instead of in each of them.
    """

    def __init__(self) -> None:
        """Prepare the console; `begin` shows the first lines."""
        self._console = Console(stderr=True)
        self._stack = ExitStack()
        self._log: TextIO | None = None
        self._progress = Progress(
            SpinnerColumn(),
            BarColumn(_BAR_WIDTH),
            TextColumn("{task.completed:.0f}/{task.total:.0f} steps, {task.description}", markup=False),
            console=self._console,
            transient=True,
            disable=not self._console.is_terminal,
        )
        self._task = self._progress.add_task("", visible=False)
        self._run: str | None = None
        self._steps = 0

    @property
    def run(self) -> str | None:
        """The name of the run, once it can be resumed."""
        return self._run

    def __enter__(self) -> Self:
        """Begin to show.

        Returns:
            This object.

        """
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Remove the bar and close the log."""
        self._stack.__exit__(exc_type, exc, traceback)

    def begin(self, start: RunStart) -> None:
        """Say what begins, and where its files are."""
        settings = start.settings
        self._run, self._steps = start.name, settings.run.steps
        self._log = self._stack.enter_context(start.log.open("a", encoding="utf-8"))
        scenarios = settings.scenarios
        self._print(f"Run {start.name} {'resumed' if start.resumed else 'started'}")
        self._print(f"  device:    {start.device}")
        self._print(f"  simulator: {settings.simulator.url}, {settings.simulator.parallel_sessions} sessions")
        self._print(f"  networks:  {scenarios.min_routers} to {scenarios.max_routers} routers, small ones first")
        self._print(f"  steps:     {start.steps} of {self._steps}, updates begin after {settings.run.warmup_steps}")
        evaluation = settings.evaluation
        if evaluation.every_steps:
            text = f"every {evaluation.every_steps} steps on {evaluation.networks} validation networks"
            patience = f", ends after {evaluation.patience} without a gain" if evaluation.patience else ""
            self._print(f"  evaluated: {text}{patience}")
        self._print(f"  files:     {start.log.parent}")
        if start.ignored:
            self._print(f"The run keeps its own values of: {', '.join(start.ignored)}")
        self._progress.update(
            self._task, total=self._steps, completed=start.steps, description="creating networks", visible=True
        )
        self._stack.enter_context(self._progress)
        if self._console.is_terminal:
            self._console.show_cursor()  # A second Ctrl+C ends the process before the bar could bring it back.

    def report(self, episode: EpisodeReport) -> None:
        """Show an episode."""
        line, speed = _results(episode), _speed(episode, self._steps)
        self._write(f"{line}; {speed}")
        self._show(line if self._console.is_terminal else f"{line}; {speed}")
        self._progress.update(self._task, completed=episode.steps, description=speed)

    def evaluated(self, result: RunEvaluation) -> None:
        """Show an evaluation."""
        self._print(_evaluation(result))

    def end(self, text: str) -> None:
        """Write to the log how the run ended; the command prints it when the bar is gone."""
        self._write(text)

    def _print(self, line: str) -> None:
        self._write(line)
        self._show(line)

    def _show(self, line: str) -> None:
        self._console.print(line, soft_wrap=True, markup=False)  # One line each, also in a file.

    def _write(self, text: str) -> None:
        if self._log is None:
            return
        now = datetime.now(tz=UTC).isoformat(timespec="seconds")
        self._log.writelines(f"{now} {line}\n" for line in text.splitlines())
        self._log.flush()


def _results(episode: EpisodeReport) -> str:
    latest = episode.latest
    learned = "no update yet" if latest is None else f"loss {latest.loss:.3g}, mean score {latest.mean_score:+.2f}"
    return (
        f"step {episode.steps}, episode {episode.episodes}, update {episode.updates}: {episode.routers} routers, "
        f"reward {episode.reward:+.2f}, improvement {episode.improvement:+.2f}, "
        f"exploration {episode.exploration_rate:.2f}, {learned}"
    )


def _evaluation(result: RunEvaluation) -> str:
    evaluation, best = result
    networks = evaluation.networks
    earned = [network.improvements["model"] for network in networks]
    others = ", ".join(f"{name} {typical_improvement(networks, name):+.2f}" for name in ("random", "greedy"))
    text = (
        f"Evaluation at step {evaluation.steps}: median improvement {typical_improvement(networks):+.2f} ({others}), "
        f"mean {fmean(earned):+.2f}, worst {min(earned):+.2f}, better than noop on {compare(networks, 'noop')[0]:.0%}"
    )
    if best.steps == evaluation.steps:
        return f"{text}; the best so far"
    return f"{text}; the best was {best.improvement:+.2f} at step {best.steps}"


def _speed(episode: EpisodeReport, steps: int) -> str:
    speed = episode.speed
    text = (
        f"{speed.steps_per_second:.1f} steps/s, {speed.updates_per_second:.1f} updates/s, "
        f"{speed.waiting_share:.0%} waiting for the simulator, checkpoint in {_time(episode.seconds_to_checkpoint)}"
    )
    left = max(0, steps - episode.steps)
    return f"{text}, about {_time(left / speed.steps_per_second)} left" if speed.steps_per_second else text


def _time(seconds: float) -> str:
    return str(timedelta(seconds=round(seconds)))
