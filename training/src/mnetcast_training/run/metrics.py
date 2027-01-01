# Copyright (c) 2026 Jaroslav Tóth
"""The numbers of a run over time, one JSON object per episode and line.

Lines are only added, so that the file can be read while the run works.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from pydantic import AwareDatetime, BaseModel, ConfigDict

from mnetcast_training.utils.files import write_atomically

if TYPE_CHECKING:
    from pathlib import Path

    from mnetcast_training.run.trainer import EpisodeReport


class EpisodeMetrics(BaseModel):
    """How the run stood when an episode was stored; a field added later needs a default, or older runs cannot be read.

    Attributes:
        time: when that was.
        steps: the actions so far, in all sessions together.
        episodes: the episodes so far, with this one.
        updates: the updates of the network so far.
        routers: the size of the episode's network.
        length: the actions of the episode.
        reward: of the state at its end.
        improvement: what its actions earned together.
        actions: how many of its actions were of each type, random ones included.
        exploration_rate: the share of random actions at that time.
        loss: like the next three, the mean over the updates since the episode before; None if there were none.
        mean_score: how much the network expected from the sampled actions.
        mean_target: what it should have expected.
        gradient_norm: the length of the gradient before it was cut.
        steps_per_second: the speed of the last while.
        updates_per_second: likewise.
        waiting_share: how much of that time training waited for the simulator.

    """

    model_config = ConfigDict(frozen=True)

    time: AwareDatetime
    steps: int
    episodes: int
    updates: int
    routers: int
    length: int
    reward: float
    improvement: float
    actions: dict[str, int]
    exploration_rate: float
    loss: float | None
    mean_score: float | None
    mean_target: float | None
    gradient_norm: float | None
    steps_per_second: float
    updates_per_second: float
    waiting_share: float


class MetricsLog:
    """Writes the metrics of the process that works on the run."""

    def __init__(self, path: Path, episodes: int) -> None:
        """Go on after an episode.

        Later ones that are already in the file were played after the checkpoint that the run goes on from. They do not
        count, so they are removed.

        Args:
            path: the file; it does not have to exist.
            episodes: the episodes of the run so far.

        """
        self._path = path
        kept = [metrics for metrics in read_metrics(path) if metrics.episodes <= episodes]
        text = "".join(map(_line, kept))
        write_atomically(path, lambda file: file.write(text.encode()))

    def add(self, report: EpisodeReport) -> None:
        """Write an episode down."""
        learned = report.learned
        metrics = EpisodeMetrics(
            time=datetime.now(tz=UTC),
            steps=report.steps,
            episodes=report.episodes,
            updates=report.updates,
            routers=report.routers,
            length=report.length,
            reward=report.reward,
            improvement=report.improvement,
            actions=report.actions,
            exploration_rate=report.exploration_rate,
            loss=learned.loss if learned else None,
            mean_score=learned.mean_score if learned else None,
            mean_target=learned.mean_target if learned else None,
            gradient_norm=learned.gradient_norm if learned else None,
            steps_per_second=report.speed.steps_per_second,
            updates_per_second=report.speed.updates_per_second,
            waiting_share=report.speed.waiting_share,
        )
        with self._path.open("a", encoding="utf-8") as file:
            file.write(_line(metrics))


def read_metrics(path: Path) -> tuple[EpisodeMetrics, ...]:
    """Read the metrics, also while they are written.

    Returns:
        The episodes, the oldest first; none if there is no file. A last line that is not complete is left out.

    """
    if not path.exists():
        return ()
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]
    return tuple(map(EpisodeMetrics.model_validate_json, lines))


def _line(metrics: EpisodeMetrics) -> str:
    return metrics.model_dump_json() + "\n"
