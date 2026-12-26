# Copyright (c) 2026 Jaroslav Tóth
"""Command-line entry point for the training package."""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

from rich.console import Console
from rich.table import Table

from mnetcast_training.calibration import TERMS, CalibrationError, calibrate_rewards, pooled_change
from mnetcast_training.settings import load_settings
from mnetcast_training.simulator.errors import SimulatorError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mnetcast_training.calibration import CalibratedRewards, Measurement
    from mnetcast_training.settings import CalibrationSettings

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
    if parser.parse_args(arguments).command == "calibrate":
        _calibrate()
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
