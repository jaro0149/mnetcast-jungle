# Copyright (c) 2026 Jaroslav Tóth
"""The command ``training collect``."""

from __future__ import annotations

import sys
from statistics import fmean
from typing import TYPE_CHECKING

from rich.console import Console
from rich.table import Table

from mnetcast_training.cli.common import explain, settings_or_exit
from mnetcast_training.engine import TrainingEngine
from mnetcast_training.preparation import collect_episodes, size_groups
from mnetcast_training.simulator import ScenarioSamplingError, SimulatorError, next_seed
from mnetcast_training.store import StoreError, open_store

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mnetcast_training.preparation import CollectedNetwork
    from mnetcast_training.settings import Settings


def collect() -> None:
    """Store episodes and compare the policies; progress goes to stderr."""
    settings = settings_or_exit()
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
        sys.exit(f"Collection failed, complete episodes are kept: {explain(error)}")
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
