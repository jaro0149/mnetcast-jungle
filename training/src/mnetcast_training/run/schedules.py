# Copyright (c) 2026 Jaroslav Tóth
"""What changes in the course of a run, as functions of the steps so far, so that a resumed run needs nothing else."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mnetcast_training.settings import CurriculumSettings, ExplorationSettings, ScenarioSettings


def exploration_rate(settings: ExplorationSettings, steps: int) -> float:
    """Calculate how often to act at random.

    Returns:
        The probability, which moves evenly from the first to the last rate and then stays.

    """
    progress = min(1.0, steps / settings.decay_steps)
    return settings.first_rate + progress * (settings.last_rate - settings.first_rate)


def largest_network(settings: CurriculumSettings, scenarios: ScenarioSettings, steps: int) -> int:
    """Calculate how many routers a new network may have.

    The limit grows by the same factor in equal times, because the sampler draws sizes on a logarithmic scale too.

    Returns:
        The limit, which is always within those of the scenarios.

    """
    first = min(max(settings.first_max_routers, scenarios.min_routers), scenarios.max_routers)
    progress = min(1.0, steps / settings.growth_steps)
    return round(first * (scenarios.max_routers / first) ** progress)
