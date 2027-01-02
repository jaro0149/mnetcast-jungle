# Copyright (c) 2026 Jaroslav Tóth
"""The parser of the command line, which picks the command."""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

from mnetcast_training.cli.calibrate import calibrate
from mnetcast_training.cli.collect import collect
from mnetcast_training.cli.evaluate import evaluate
from mnetcast_training.cli.train import resume, train

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(arguments: Sequence[str] | None = None) -> None:
    """Run a command; without one, print the help and exit with an error.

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
    commands.add_parser(
        "train",
        help="start a training run",
        description="Train a new network in the running simulator. Ctrl+C suspends the run; `resume` continues it.",
    )
    resume_parser = commands.add_parser(
        "resume",
        help="continue a suspended training run",
        description="Continue a run from its latest checkpoint, with the settings it was started with.",
    )
    resume_parser.add_argument("run", nargs="?", help="name of the run; by default the one started last")
    evaluate_parser = commands.add_parser(
        "evaluate",
        help="compare a training run with simple policies",
        description="Let the network of a run and the baseline policies act on validation networks in the simulator.",
    )
    evaluate_parser.add_argument("run", nargs="?", help="name of the run; by default the one started last")
    evaluate_parser.add_argument(
        "--best", action="store_true", help="use the best network of the run instead of the latest one"
    )
    options = parser.parse_args(arguments)
    if options.command == "calibrate":
        calibrate()
    elif options.command == "collect":
        collect()
    elif options.command == "train":
        train()
    elif options.command == "resume":
        resume(options.run)
    elif options.command == "evaluate":
        evaluate(options.run, best=options.best)
    else:
        parser.print_help(sys.stderr)
        parser.exit(2, f"\n{parser.prog}: error: a command is required\n")
