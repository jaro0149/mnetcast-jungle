# Copyright (c) 2026 Jaroslav Tóth
"""Reward weights for many networks at once, from what sampled actions change.

The simulator calibrates the weights for one network. Training needs one set for all of them, so this takes only the
simulator's measurements and pools them: networks where a term did not change count as such, instead of being left out.
"""

from __future__ import annotations

import math
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

from mnetcast_training.settings import RewardSettings, RewardShareSettings
from mnetcast_training.simulator import CalibrateRequest
from mnetcast_training.simulator.client import SimulatorClient
from mnetcast_training.simulator.scenarios import CATALOGUE_FILENAME, ScenarioCatalogue, ScenarioSampler
from mnetcast_training.simulator.session import SimulatorSessions

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from mnetcast_training.settings import CalibrationSettings, Settings
    from mnetcast_training.simulator import ScenarioProvider

TERMS = tuple(RewardShareSettings.model_fields)
_SIGNIFICANT_DIGITS = 3


class CalibrationError(RuntimeError):
    """The sampled networks did not fill every size group."""


@dataclass(frozen=True)
class SizeGroup:
    """Networks with ``first`` to ``last`` routers."""

    first: int
    last: int

    @property
    def label(self) -> str:
        """The range as text."""
        return f"{self.first}-{self.last}"

    def __contains__(self, routers: int) -> bool:
        """Tell whether a network of this size belongs to the group.

        Returns:
            Whether it does.

        """
        return self.first <= routers <= self.last


@dataclass(frozen=True)
class Measurement:
    """What the sampled actions of one network changed.

    Attributes:
        seed: the scenario's seed.
        routers: the network's size.
        change: the root mean square change of each term at weight 1.
        transitions: the number of actions sampled.

    """

    seed: int
    routers: int
    change: dict[str, float]
    transitions: int


@dataclass(frozen=True)
class CalibratedRewards:
    """The weights, and the measurements they come from.

    Attributes:
        weights: the weights to use, rounded.
        uncalibrated: terms that hardly changed in any network, and `switchover`; they keep the configured weight.
        groups: the size groups.
        measurements: the measured networks, in the order of their seeds.

    """

    weights: RewardSettings
    uncalibrated: tuple[str, ...]
    groups: tuple[SizeGroup, ...]
    measurements: tuple[Measurement, ...]


def size_groups(boundaries: Sequence[int], smallest: int, largest: int) -> tuple[SizeGroup, ...]:
    """Split the accepted network sizes at the boundaries that lie within them.

    Returns:
        The groups, the smallest first.

    """
    starts = [smallest]
    starts.extend(boundary for boundary in boundaries if smallest < boundary <= largest)
    starts.append(largest + 1)
    return tuple(SizeGroup(first, following - 1) for first, following in pairwise(starts))


def pooled_change(measurements: Iterable[Measurement], term: str) -> float:
    """Combine how much the actions of several networks changed a term.

    Returns:
        The root mean square over all their actions.

    """
    selected = tuple(measurements)
    squares = math.fsum(measured.transitions * measured.change[term] ** 2 for measured in selected)
    return math.sqrt(squares / sum(measured.transitions for measured in selected))


def derive_weights(
    measurements: Sequence[Measurement], settings: CalibrationSettings, current: RewardSettings
) -> tuple[RewardSettings, tuple[str, ...]]:
    """Set each weight so that a typical action changes the reward by the term's share.

    Delay is set relative to loss instead, by the ratio of their shares. Its measured change is so small that the weight
    would make it pay to lose traffic in order to cut the delay of the rest.

    Returns:
        The weights, and the terms that keep their current one.

    """
    shares = settings.shares
    weights = current.model_dump()
    uncalibrated: list[str] = []
    for term in TERMS:
        change = pooled_change(measurements, term)
        if term == "delay":
            continue
        if change < settings.min_change:
            uncalibrated.append(term)
        else:
            weights[term] = _rounded(getattr(shares, term) / change)
    weights["delay"] = _rounded(weights["loss"] * shares.delay / shares.loss)
    return RewardSettings(**weights), (*uncalibrated, "switchover")


def calibrate_rewards(settings: Settings, report: Callable[[Measurement], None] = lambda _: None) -> CalibratedRewards:
    """Measure networks of every size and derive the reward weights from them.

    The networks depend only on the settings, not on which session is ready first. They are not added to the catalogue
    of training scenarios.

         ┌─────────────────────────────────────────────┐
    ┌───►│ Create a network from the next seed         │
    │    │ (`parallel_sessions` at the same time)      │
    │    └──────────────────────┬──────────────────────┘
    │                           ▼
    │                 ┌───────────────────┐ yes
    │                 │ Size group full?  ├──────► skip it ──┐
    │                 └─────────┬─────────┘                  │
    │                           ▼ no                         │
    │    ┌─────────────────────────────────────────────┐     │
    │    │ The simulator tries random actions and      │     │
    │    │ measures the typical change of each term    │     │
    │    └──────────────────────┬──────────────────────┘     │
    │                           ▼                            │
    │ no              ┌───────────────────┐                  │
    └─────────────────┤ All groups full?  │◄─────────────────┘
                      └─────────┬─────────┘
                                ▼ yes
         ┌─────────────────────────────────────────────┐
         │ Pool the changes of all networks:           │
         │ one typical change per term                 │
         └──────┬───────────────┬───────────────┬──────┘
                ▼               ▼               ▼
         ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
         │ delay       │ │ other terms │ │ switchover, │
         │             │ │             │ │ or change   │
         │             │ │             │ │ below       │
         │             │ │             │ │ `min_change`│
         ├─────────────┤ ├─────────────┤ ├─────────────┤
         │ loss weight │ │ share /     │ │ keep the    │
         │ * its share │ │ typical     │ │ configured  │
         │ / loss share│ │ change      │ │ weight      │
         └──────┬──────┘ └──────┬──────┘ └──────┬──────┘
                └───────────────┼───────────────┘
                                ▼
                       `CalibratedRewards`

    If `max_networks` networks do not fill every group, it fails with a `CalibrationError`.

    Args:
        settings: the simulator, the scenarios and how to calibrate.
        report: called with each network that counts, as soon as it does.

    Returns:
        The weights and the measurements.

    """
    with (
        SimulatorClient(settings.simulator) as client,
        SimulatorSessions(client, settings.paths.runs) as sessions,
        tempfile.TemporaryDirectory() as directory,
    ):
        catalogue = ScenarioCatalogue(Path(directory) / CATALOGUE_FILENAME)
        sampler = ScenarioSampler(settings.scenarios, settings.reward, sessions, catalogue)
        groups = size_groups(
            settings.calibration.group_boundaries, settings.scenarios.min_routers, settings.scenarios.max_routers
        )
        measurements = _measure(sampler, groups, settings, report)
    weights, uncalibrated = derive_weights(measurements, settings.calibration, settings.reward)
    return CalibratedRewards(weights, uncalibrated, groups, measurements)


def _measure(
    sampler: ScenarioProvider,
    groups: tuple[SizeGroup, ...],
    settings: Settings,
    report: Callable[[Measurement], None],
) -> tuple[Measurement, ...]:
    """Measure the first networks of each group, by seed.

    Returns:
        The measurements, with the same number from each group.

    Raises:
        CalibrationError: if the allowed number of networks does not fill every group.

    """
    calibration = settings.calibration
    counts: Counter[SizeGroup] = Counter()

    def is_full(group: SizeGroup) -> bool:
        return counts[group] >= calibration.networks_per_group

    def measure(seed: int) -> Measurement | None:
        # A group that is full now was filled by smaller seeds, so skipping the network does not change the result.
        if all(is_full(group) for group in groups):
            return None
        with sampler.open(seed) as sampled:
            routers = sampled.session.info.routers
            if is_full(_group_of(routers, groups)):
                return None
            result = sampled.session.calibrate(
                CalibrateRequest(
                    target=1.0,
                    walks=calibration.walks,
                    walk_length=calibration.walk_length,
                    actions_per_state=calibration.actions_per_state,
                    seed=seed,
                )
            )
        change = {term: result.change[term.upper()] for term in TERMS}
        return Measurement(seed, routers, change, result.transitions)

    measurements: list[Measurement] = []
    parallel = settings.simulator.parallel_sessions
    with ThreadPoolExecutor(max_workers=parallel) as workers:
        for measured in workers.map(measure, range(calibration.max_networks), buffersize=2 * parallel):
            if measured is None or is_full(measured_group := _group_of(measured.routers, groups)):
                continue
            counts[measured_group] += 1
            measurements.append(measured)
            report(measured)
            if all(is_full(group) for group in groups):
                return tuple(measurements)
    missing = ", ".join(group.label for group in groups if not is_full(group))
    message = f"{calibration.max_networks} networks did not fill the size groups {missing}"
    raise CalibrationError(message)


def _group_of(routers: int, groups: tuple[SizeGroup, ...]) -> SizeGroup:
    return next(group for group in groups if routers in group)


def _rounded(weight: float) -> float:
    return float(f"{weight:.{_SIGNIFICANT_DIGITS}g}")
