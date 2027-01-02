# Copyright (c) 2026 Jaroslav Tóth
"""The command ``training evaluate``."""

from __future__ import annotations

import sys
from statistics import fmean, median
from typing import TYPE_CHECKING

from rich.console import Console
from rich.table import Table

from mnetcast_training.cli.common import explain, settings_or_exit
from mnetcast_training.model import ModelFileError
from mnetcast_training.preparation import size_groups
from mnetcast_training.run import RunError, compare, evaluate_run
from mnetcast_training.simulator import ScenarioSamplingError, SimulatorError
from mnetcast_training.utils.device import DeviceError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mnetcast_training.run import EvaluatedNetwork, Evaluation
    from mnetcast_training.settings import Settings

_TABLE_WIDTH = 120


def evaluate(run: str | None, *, best: bool) -> None:
    """Compare a run with the baselines; progress goes to stderr."""
    settings = settings_or_exit()
    progress = Console(stderr=True)

    def report(network: EvaluatedNetwork) -> None:
        earned = ", ".join(f"{policy} {value:+.2f}" for policy, value in network.improvements.items())
        progress.print(f"seed {network.seed}: {network.routers} routers, {earned}")

    try:
        evaluation = evaluate_run(settings, run, best=best, report=report)
    except (SimulatorError, ScenarioSamplingError, RunError, ModelFileError, DeviceError) as error:
        sys.exit(f"Evaluation failed: {explain(error)}")
    except KeyboardInterrupt:
        sys.exit("Evaluation stopped, nothing was saved")
    console = Console()
    console.width = max(console.width, _TABLE_WIDTH)  # Numbers would be cut off in a narrower one.
    console.print(_comparison(evaluation, settings))


def _comparison(evaluation: Evaluation, settings: Settings) -> Table:
    """Compare the policies in each size group.

    Returns:
        The table.

    """
    policies = tuple(evaluation.networks[0].improvements)
    baselines = policies[:-1]
    shown = policies[1:]  # Doing nothing earns 0.
    table = Table(title=f"Run {evaluation.run} after {evaluation.steps} steps, on validation networks")
    for heading in ("Routers", "Networks", *shown, *(f"vs {name}" for name in baselines)):
        table.add_column(heading, justify="right")
    groups = size_groups(
        settings.calibration.group_boundaries, settings.scenarios.min_routers, settings.scenarios.max_routers
    )
    rows = [(group.label, [network for network in evaluation.networks if network.routers in group]) for group in groups]
    for label, networks in (*rows, ("All", list(evaluation.networks))):
        if not networks:
            continue
        table.add_row(
            label,
            str(len(networks)),
            *(_average(networks, name) for name in shown),
            *(_record(networks, name) for name in baselines),
        )
    table.caption = (
        f"Improvement per episode of {settings.evaluation.steps_per_episode} steps: mean (median). "
        "vs: networks on which the model was better / worse. "
        f"The model acted only if it expected to gain more than {evaluation.min_advantage:g}"
    )
    return table


def _average(networks: Sequence[EvaluatedNetwork], policy: str) -> str:
    values = [network.improvements[policy] for network in networks]
    return f"{fmean(values):+.2f} ({median(values):+.2f})"


def _record(networks: Sequence[EvaluatedNetwork], baseline: str) -> str:
    better, worse = compare(networks, baseline)
    return f"{better:.0%} / {worse:.0%}"
