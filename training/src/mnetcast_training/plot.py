# Copyright (c) 2026 Jaroslav Tóth
"""The console command ``training-plot``, which draws the metrics of a run.

It only reads the file that the run writes, so it needs no simulator and can be used while the run works.
"""

from __future__ import annotations

import argparse
import sys
from statistics import fmean
from typing import TYPE_CHECKING

from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.figure import Figure

from mnetcast_training.cli.common import settings_or_exit
from mnetcast_training.graph import ACTION_TYPES
from mnetcast_training.preparation import size_groups
from mnetcast_training.run import RunError, compare, load_metrics, typical_improvement
from mnetcast_training.utils.files import write_atomically

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.axes import Axes

    from mnetcast_training.preparation import SizeGroup
    from mnetcast_training.run import EpisodeMetrics, EvaluatedNetwork, Evaluation, RunMetrics
    from mnetcast_training.settings import Settings

_FILE = "metrics.png"
_WIDTH, _ROW_HEIGHT = 14, 4.3  # Inches.
_DOTS_PER_INCH = 120
_TEXT = "#191919"
_QUIET_TEXT = "#666666"
_GRID = "#e4e4e4"
_LINE = "#257de0"
_POLICY_COLORS = {"noop": "#9c9c9c", "random": "#f47230", "greedy": "#00b894", "model": _LINE}
_BARS_WIDTH = 0.8
_SMALL_TO_LARGE = LinearSegmentedColormap.from_list("sizes", ("#8fc1f7", "#257de0", "#0a2a52"))
# Neighbors can be told apart with color blindness. The position belongs to the action type, whichever occur.
_TYPE_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def main(arguments: Sequence[str] | None = None) -> None:
    """Draw a run and print the path of the image.

    Args:
        arguments: the command line without the program's name; by default that of the process.

    """
    parser = argparse.ArgumentParser(
        prog="training-plot", description="Draw the metrics of a training run, also while it works."
    )
    parser.add_argument("run", nargs="?", help="name of the run; by default the one started last")
    name: str | None = parser.parse_args(arguments).run
    settings = settings_or_exit()
    try:
        metrics = load_metrics(settings.paths.runs, name)
    except RunError as error:
        sys.exit(str(error))
    if not metrics.episodes:
        sys.exit(f"Run {metrics.name} has no metrics yet; they are written after every episode")
    figure = _draw(metrics, settings)
    metrics.plots.mkdir(exist_ok=True)
    path = metrics.plots / _FILE
    write_atomically(path, lambda file: figure.savefig(file, dpi=_DOTS_PER_INCH))
    sys.stdout.write(f"{path}\n")


def _draw(metrics: RunMetrics, settings: Settings) -> Figure:
    """Draw everything over the steps of the run.

    Returns:
        The figure.

    """
    episodes, last = metrics.episodes, metrics.episodes[-1]
    rows = 5 if metrics.evaluations else 3
    figure = Figure(figsize=(_WIDTH, _ROW_HEIGHT * rows), layout="constrained")
    figure.suptitle(
        f"Run {metrics.name}: {last.steps} steps, {last.episodes} episodes, {last.updates} updates", color=_TEXT
    )

    def panel(position: int, title: str, explanation: str) -> Axes:
        axes = figure.add_subplot(rows, 2, position)
        axes.set_title(f"{title}\n", loc="left", color=_TEXT, fontweight="bold")
        axes.annotate(explanation, (0, 1.02), xycoords="axes fraction", color=_QUIET_TEXT, fontsize="small")
        axes.tick_params(colors=_QUIET_TEXT)
        axes.grid(color=_GRID)
        axes.set_axisbelow(True)
        axes.spines[:].set_visible(False)
        return axes

    def timeline(position: int, title: str, explanation: str) -> Axes:
        axes = panel(position, title, explanation)
        axes.set_xlim(0, last.steps)
        axes.set_xlabel("Steps", color=_QUIET_TEXT)
        return axes

    parts = _parts(episodes, settings.plot.points)
    _improvement(
        timeline(1, "Improvement per episode", "By routers. Above 0 is better than doing nothing"),
        parts,
        _groups(episodes, settings),
    )
    score = timeline(2, "Mean score", "What the network expects. Growth without improvement means that it overrates")
    score.set_yscale("symlog")  # Single overrated actions can raise the mean a thousandfold.
    _line(score, parts, lambda episode: episode.mean_score)
    loss = timeline(3, "Loss", "Distance of the scores from their learning targets")
    loss.set_yscale("log")
    _line(loss, parts, lambda episode: episode.loss)
    _action_types(timeline(4, "Action types", "Share of the actions, random ones included"), parts)
    exploration = timeline(5, "Exploration", "Share of random actions. The improvement says little while it is high")
    exploration.set_ylim(0, 1)
    _line(exploration, parts, lambda episode: episode.exploration_rate)
    _line(
        timeline(6, "Network size", "Mean routers. Larger networks are added as the run goes on"),
        parts,
        lambda episode: episode.routers,
    )
    if metrics.evaluations:
        latest = metrics.evaluations[-1]
        when = f"after {latest.steps} steps, by routers"
        groups = _groups(latest.networks, settings)
        _bars(
            panel(7, "Validation: won", f"Share of networks on which the model was better than the policy, {when}"),
            latest.networks,
            groups,
            ("noop", "random", "greedy"),
            _won,
        )
        _bars(
            panel(8, "Validation: improvement", f"Mean per episode, {when}"),
            latest.networks,
            groups,
            ("random", "greedy", "model"),
            _mean,
        )
        comparable = _comparable(metrics.evaluations)
        _validation(
            timeline(
                9,
                "Validation over time: won",
                "As above, for all sizes together",
            ),
            comparable,
            ("noop", "random", "greedy"),
            _won,
        )
        _validation(
            timeline(
                10, "Validation over time: improvement", "Median per episode. The best model is its highest point"
            ),
            comparable,
            ("random", "greedy", "model"),
            typical_improvement,
        )
    return figure


def _parts(episodes: Sequence[EpisodeMetrics], count: int) -> list[list[EpisodeMetrics]]:
    """Split the episodes into parts with the same number of steps.

    Returns:
        The parts that have any episodes.

    """
    parts: list[list[EpisodeMetrics]] = [[] for _ in range(count)]
    for episode in episodes:
        parts[(episode.steps - 1) * count // episodes[-1].steps].append(episode)
    return [part for part in parts if part]


def _line(
    axes: Axes,
    parts: Sequence[Sequence[EpisodeMetrics]],
    value: Callable[[EpisodeMetrics], float | None],
    color: str = _LINE,
    label: str | None = None,
) -> None:
    """Connect the means of the parts that have a value."""
    points: list[tuple[float, float]] = []
    for part in parts:
        known = [(episode.steps, number) for episode in part if (number := value(episode)) is not None]
        if known:
            points.append((fmean(steps for steps, _ in known), fmean(number for _, number in known)))
    if points:
        marker = "o" if len(points) == 1 else None  # A line needs two.
        steps, means = zip(*points, strict=True)
        axes.plot(steps, means, color=color, linewidth=2, marker=marker, label=label)


def _groups(networks: Sequence[EpisodeMetrics | EvaluatedNetwork], settings: Settings) -> tuple[SizeGroup, ...]:
    """Group the possible sizes, not only those so far, so that a group keeps its color while the run goes on.

    Returns:
        The groups, the smallest first.

    """
    sizes = [network.routers for network in networks]
    return size_groups(
        settings.calibration.group_boundaries,
        min(settings.scenarios.min_routers, *sizes),
        max(settings.scenarios.max_routers, *sizes),
    )


def _improvement(axes: Axes, parts: Sequence[Sequence[EpisodeMetrics]], groups: Sequence[SizeGroup]) -> None:
    axes.set_yscale("symlog")  # A few networks gain a hundred times as much as the others, and would flatten them.
    axes.axhline(0, color=_QUIET_TEXT, linewidth=1)
    for position, group in enumerate(groups):
        color = to_hex(_SMALL_TO_LARGE(position / max(1, len(groups) - 1)))
        selected = [[episode for episode in part if episode.routers in group] for part in parts]
        _line(axes, selected, lambda episode: episode.improvement, color, group.label)
    _legend(axes)


def _action_types(axes: Axes, parts: Sequence[Sequence[EpisodeMetrics]]) -> None:
    steps = [fmean(episode.steps for episode in part) for part in parts]
    totals = [sum(episode.length for episode in part) for part in parts]
    shares = [
        [
            sum(episode.actions.get(name, 0) for episode in part) / total
            for part, total in zip(parts, totals, strict=True)
        ]
        for name in ACTION_TYPES
    ]
    axes.stackplot(steps, shares, labels=ACTION_TYPES, colors=_TYPE_COLORS, edgecolor="white", linewidth=1)
    axes.set_ylim(0, 1)
    _legend(axes)


def _bars(
    axes: Axes,
    networks: Sequence[EvaluatedNetwork],
    groups: Sequence[SizeGroup],
    policies: Sequence[str],
    value: Callable[[Sequence[EvaluatedNetwork], str], float],
) -> None:
    """Draw a bar per policy for each size group that has networks, and for all of them."""
    by_group = {group.label: [network for network in networks if network.routers in group] for group in groups}
    shown = {label: selected for label, selected in (*by_group.items(), ("All", list(networks))) if selected}
    width = _BARS_WIDTH / len(policies)
    for position, name in enumerate(policies):
        places = [group + (position - (len(policies) - 1) / 2) * width for group in range(len(shown))]
        heights = [value(selected, name) for selected in shown.values()]
        axes.bar(places, heights, width=width, label=name, color=_POLICY_COLORS[name], edgecolor="white")
    axes.axhline(0, color=_QUIET_TEXT, linewidth=1)
    axes.set_xticks(range(len(shown)), [f"{label}\n{len(selected)} networks" for label, selected in shown.items()])
    _legend(axes)


def _comparable(evaluations: Sequence[Evaluation]) -> list[Evaluation]:
    """Select those on the same networks and with the same minimum advantage as the latest one.

    Returns:
        The evaluations, by the steps of the run.

    """

    def conditions(evaluation: Evaluation) -> tuple[float, list[tuple[int, int]]]:
        return evaluation.min_advantage, [(network.seed, network.routers) for network in evaluation.networks]

    latest = conditions(evaluations[-1])
    same = [evaluation for evaluation in evaluations if conditions(evaluation) == latest]
    return sorted(same, key=lambda evaluation: evaluation.steps)


def _validation(
    axes: Axes,
    evaluations: Sequence[Evaluation],
    policies: Sequence[str],
    value: Callable[[Sequence[EvaluatedNetwork], str], float],
) -> None:
    """Draw a line per policy with a point for each evaluation."""
    steps = [evaluation.steps for evaluation in evaluations]
    for name in policies:
        values = [value(evaluation.networks, name) for evaluation in evaluations]
        axes.plot(steps, values, color=_POLICY_COLORS[name], linewidth=2, marker="o", label=name)
    axes.axhline(0, color=_QUIET_TEXT, linewidth=1)
    _legend(axes)


def _won(networks: Sequence[EvaluatedNetwork], baseline: str) -> float:
    return compare(networks, baseline)[0]


def _mean(networks: Sequence[EvaluatedNetwork], policy: str) -> float:
    return fmean(network.improvements[policy] for network in networks)


def _legend(axes: Axes) -> None:
    handles, labels = axes.get_legend_handles_labels()
    axes.legend(
        handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, labelcolor=_TEXT
    )
