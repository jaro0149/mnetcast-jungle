# Copyright (c) 2026 Jaroslav Tóth
"""What an action earns."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mnetcast_training.settings import RewardSettings
    from mnetcast_training.simulator import Reward
    from mnetcast_training.store import Table

_COST = "reconfiguration"


def improvement(before: Reward, after: Reward) -> float:
    """Compare the state that an action led to with the one before.

    The simulator's reward rates a state, and also contains what the action leading to it cost. The cost of the earlier
    action is left out here, so that ``NoOp`` always earns 0.

    Returns:
        How much better the network became, less the cost of the action.

    """
    return after.total - (before.total + before.reconfiguration)


def improvements(penalties: Table, weights: RewardSettings) -> NDArray[np.float64]:
    """Calculate the `improvement` of every action of a stored episode.

    For example, with loss weighted by 2 and reconfiguration by 3:

    =================  ========  ===================  ==============
    State              Raw loss  Raw reconfiguration  Weighted total
    =================  ========  ===================  ==============
    Initial            5         0                    10
    After action 1     3         1                    9
    After action 2     3         0                    6
    =================  ========  ===================  ==============

    Action 1 earns ``(10 - 0) - 9 = 1``. Action 2 earns ``(9 - 3) - 6 = 0``: the previous action's
    reconfiguration cost is not charged again. The result is ``[1.0, 0.0]``.

    Args:
        penalties: the penalties per state at weight 1, as an episode has them.
        weights: what a unit of each penalty costs.

    Returns:
        What each action earned.

    """
    by_term = weights.model_dump()
    costs = penalties.select(penalties.names) * np.array([by_term[name] for name in penalties.names])
    of_action = costs[:, penalties.names.index(_COST)]
    totals = costs.sum(axis=1)
    return np.asarray((totals[:-1] - of_action[:-1]) - totals[1:], dtype=np.float64)
