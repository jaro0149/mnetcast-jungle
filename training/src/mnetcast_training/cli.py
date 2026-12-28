# Copyright (c) 2026 Jaroslav Tóth
"""Command-line entry point for the training package."""

from __future__ import annotations

import argparse
import sys
from statistics import fmean
from typing import TYPE_CHECKING

from rich.console import Console
from rich.table import Table

from mnetcast_training.calibration import TERMS, CalibrationError, calibrate_rewards, pooled_change, size_groups
from mnetcast_training.collection import collect_episodes, next_seed
from mnetcast_training.engine import TrainingEngine
from mnetcast_training.settings import load_settings
from mnetcast_training.simulator import ScenarioSamplingError, SimulatorError
from mnetcast_training.store import StoreError, open_store

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mnetcast_training.calibration import CalibratedRewards, Measurement
    from mnetcast_training.collection import CollectedNetwork
    from mnetcast_training.settings import CalibrationSettings, Settings

_TABLE_WIDTH = 120


def main(arguments: Sequence[str] | None = None) -> None:
    """Run a command; without one, print a placeholder message until the training loop is implemented.

    Args:
        arguments: the command line without the program's name; by default that of the process.

    """
    parser = argparse.ArgumentParser(prog="training", description="Train agents on the multicast network simulator.")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser(
        "calibrate",
        help="derive the reward weights from sampled networks",
        description="Measure sampled networks in the running simulator and print reward weights for defaults.toml.",
    )
    commands.add_parser(
        "collect",
        help="fill the data store with episodes of simple policies",
        description="Let the baseline policies act on new networks in the running simulator, and store the episodes.",
    )
    command = parser.parse_args(arguments).command
    if command == "calibrate":
        _calibrate()
    elif command == "collect":
        _collect()
    else:
        sys.stdout.write("Hello from training!\n")


def _calibrate() -> None:
    """Print the weights; progress goes to stderr, so that the output can be redirected."""
    settings = load_settings()
    progress = Console(stderr=True)

    def report(measured: Measurement) -> None:
        progress.print(f"seed {measured.seed}: {measured.routers} routers, {measured.transitions} actions")

    try:
        result = calibrate_rewards(settings, report)
    except (SimulatorError, CalibrationError) as error:
        sys.exit(f"Calibration failed: {error}")
    console = Console()
    console.width = max(console.width, _TABLE_WIDTH)  # Numbers would be cut off in a narrower one.
    console.print(_spread(result, settings.calibration))
    lines = [f"{term} = {weight}" for term, weight in result.weights.model_dump().items()]
    sys.stdout.write("\n".join(["", "[reward]", *lines, ""]))
    sys.stdout.write(f"\nNot calibrated, kept as configured: {', '.join(result.uncalibrated)}\n")


def _collect() -> None:
    """Store episodes and compare the policies; progress goes to stderr."""
    settings = load_settings()
    progress = Console(stderr=True)

    def report(network: CollectedNetwork) -> None:
        earned = ", ".join(f"{policy} {value:+.2f}" for policy, value in network.improvements.items())
        progress.print(f"seed {network.seed}: {network.routers} routers, {earned}")

    try:
        with TrainingEngine(settings) as engine:
            collected = collect_episodes(
                engine.sampler,
                open_store(settings.paths.data),
                settings,
                first_seed=next_seed(engine.catalogue.entries),
                report=report,
            )
    except (SimulatorError, ScenarioSamplingError, StoreError) as error:
        sys.exit(f"Collection failed, complete episodes are kept: {error}")
    except KeyboardInterrupt:
        sys.exit("Collection stopped, complete episodes are kept")
    Console().print(_comparison(collected, settings))


def _comparison(collected: Sequence[CollectedNetwork], settings: Settings) -> Table:
    """Compare what the policies earned in each size group.

    Returns:
        The table.

    """
    policies = tuple(collected[0].improvements)
    table = Table(title=f"Mean improvement per episode of {settings.collection.steps_per_episode} steps")
    for heading in ("Routers", "Networks", *policies):
        table.add_column(heading, justify="right")
    groups = size_groups(
        settings.calibration.group_boundaries, settings.scenarios.min_routers, settings.scenarios.max_routers
    )
    rows = [(group.label, [network for network in collected if network.routers in group]) for group in groups]
    for label, networks in (*rows, ("All", list(collected))):
        means = (
            f"{fmean(network.improvements[policy] for network in networks):+.2f}" if networks else "-"
            for policy in policies
        )
        table.add_row(label, str(len(networks)), *means)
    return table


def _spread(result: CalibratedRewards, settings: CalibrationSettings) -> Table:
    """Compare the weights that each size group alone would give.

    Returns:
        The table.

    """

    def weight(weight_term: str, measurements: Sequence[Measurement]) -> str:
        change = pooled_change(measurements, weight_term)
        share: float = getattr(settings.shares, weight_term)
        return "-" if change < settings.min_change else f"{share / change:.3g}"

    table = Table(title=f"Pooled weights by routers, {len(result.measurements)} networks")
    table.add_column("Term")
    for heading in (*(group.label for group in result.groups), "All", "Networks where it changed"):
        table.add_column(heading, justify="right")
    for term in TERMS:
        by_group = (
            weight(term, [measured for measured in result.measurements if measured.routers in group])
            for group in result.groups
        )
        changed = sum(measured.change[term] >= settings.min_change for measured in result.measurements)
        table.add_row(term, *by_group, weight(term, result.measurements), str(changed))
    table.caption = "The weight of delay is set relative to loss instead, see below."
    return table
